"""Fine-tuning (Module 9) and RL post-training of GPT-2 for question answering.

Pieces:
  * data   - Nectar -> (question, answer) pairs -> train/test DataLoaders
  * SFT    - supervised fine-tuning loop (next-token cross-entropy, answer tokens only)
  * RL     - GRPO-style policy-gradient post-training with a format reward
  * sample - generation helper shared by training, evaluation and the API
"""
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BASE_MODEL = "openai-community/gpt2"
LOCAL_BASE = Path(__file__).resolve().parent.parent / "data" / "gpt2"
PROMPT_TEMPLATE = "Question: {q}\nAnswer:"

# The format the RL stage teaches the model.
START_PHRASE = "That is a great question"
END_PHRASE = "let me know if you have any other questions"
MIN_BODY_WORDS = 8  # the actual answer must be at least this long


def get_device():
    """CUDA, else Apple MPS, else CPU. LLM_DEVICE overrides.

    Benchmarked on this Mac (GPT-2, batch 16): MPS 1.1 s per SFT step and 1.7 s to sample 32
    answers vs CPU 2.0 s and 3.5 s. The first run looked slow only because of cold imports.
    """
    import os

    if os.environ.get("LLM_DEVICE"):
        return torch.device(os.environ["LLM_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- data
def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


NECTAR_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=berkeley-nest/Nectar&config=default&split=train"
    "&offset={offset}&length=100"
)
NECTAR_CACHE = Path(__file__).resolve().parent.parent / "data" / "nectar_pairs.json"


def _fetch_page(offset):
    import json
    import urllib.request

    import time

    for attempt in range(6):  # the datasets-server rate-limits (HTTP 429): back off and retry
        try:
            with urllib.request.urlopen(NECTAR_ROWS_URL.format(offset=offset), timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception:
            time.sleep(2 ** attempt)
    return []


def load_nectar_pairs(n, max_question_words=40, max_answer_words=45, seed=0, max_pages=600):
    """Return n short, single-turn (question, best answer) pairs from Nectar.

    Nectar stores `prompt` as "\\n\\nHuman: ...\\n\\nAssistant: " and a ranked list of
    `answers`; rank 1 is the best one.  Short pairs keep GPT-2 training cheap and leave room for
    the format phrases inside the generation budget.  Rows are pulled page by page from the
    HuggingFace datasets-server (the raw parquet is 517 MB with one row group, too heavy to
    stream) and the filtered pairs are cached in data/nectar_pairs.json.
    """
    import json
    import random
    from concurrent.futures import ThreadPoolExecutor

    if NECTAR_CACHE.exists():
        cached = json.loads(NECTAR_CACHE.read_text())
        if len(cached) >= n:
            return [tuple(p) for p in cached[:n]]

    offsets = list(range(0, 182900, 100))
    random.Random(seed).shuffle(offsets)
    pairs = []
    with ThreadPoolExecutor(3) as pool:
        for i in range(0, min(max_pages, len(offsets)), 3):
            for rows in pool.map(_fetch_page, offsets[i : i + 3]):
                for row in rows:
                    prompt = row["prompt"]
                    if prompt.count("Human:") != 1:  # single turn only
                        continue
                    q = _clean(prompt.replace("Human:", "").replace("Assistant:", ""))
                    best = min(row["answers"], key=lambda a: a["rank"])
                    a = _clean(best["answer"])
                    if len(q.split()) <= max_question_words and len(a.split()) <= max_answer_words:
                        pairs.append((q, a))
            if len(pairs) >= n:
                break
    pairs = pairs[:n]
    NECTAR_CACHE.parent.mkdir(exist_ok=True)
    NECTAR_CACHE.write_text(json.dumps(pairs))
    return pairs


class QADataset(Dataset):
    """Tokenised "Question: ...\\nAnswer: ... <eos>" with the loss masked to the answer."""

    def __init__(self, pairs, tokenizer, max_len=128):
        self.items = []
        for q, a in pairs:
            p_ids = tokenizer(PROMPT_TEMPLATE.format(q=q))["input_ids"]
            a_ids = tokenizer(" " + a)["input_ids"] + [tokenizer.eos_token_id]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):
    def collate(batch):
        # round up to a multiple of 32: few distinct shapes keeps the MPS backend from recompiling
        L = -(-max(len(ids) for ids, _ in batch) // 32) * 32
        x = torch.full((len(batch), L), pad_id, dtype=torch.long)
        y = torch.full((len(batch), L), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, labels) in enumerate(batch):
            x[i, : len(ids)] = torch.tensor(ids)
            y[i, : len(labels)] = torch.tensor(labels)
            mask[i, : len(ids)] = 1
        return x, y, mask

    return collate


def make_loaders(pairs, tokenizer, batch_size=16, test_frac=0.1):
    n_test = max(1, int(len(pairs) * test_frac))
    train_ds = QADataset(pairs[n_test:], tokenizer)
    test_ds = QADataset(pairs[:n_test], tokenizer)
    collate = make_collate(tokenizer.pad_token_id)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate),
    )


# ---------------------------------------------------------------------------- SFT
def load_base(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The HF hub client can stall on the 548 MB weights download; data/gpt2/ holds a curl'd copy.
    src = str(LOCAL_BASE) if LOCAL_BASE.exists() else BASE_MODEL
    tok = AutoTokenizer.from_pretrained(src)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # needed for batched generation
    model = AutoModelForCausalLM.from_pretrained(src).to(device)
    return model, tok


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        total += model(input_ids=x, attention_mask=m, labels=y).loss.item()
        n += 1
    return total / max(n, 1)


def sft_train(model, train_loader, test_loader, device, epochs=2, lr=5e-5, log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        for step, (x, y, m) in enumerate(train_loader):
            x, y, m = x.to(device), y.to(device), m.to(device)
            loss = model(input_ids=x, attention_mask=m, labels=y).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 20 == 0:
                log(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f}")
        log(f"epoch {epoch} test loss {evaluate(model, test_loader, device):.3f}")
    return model


# --------------------------------------------------------------------- generation
@torch.no_grad()
def generate_answers(model, tok, questions, device, max_new_tokens=60, temperature=0.8, top_p=0.95, n=1):
    """Return len(questions) * n sampled answers (n per question, in order)."""
    model.eval()
    prompts = [PROMPT_TEMPLATE.format(q=q) for q in questions]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    out = model.generate(
        **enc,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        num_return_sequences=n,
        pad_token_id=tok.eos_token_id,
    )
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [t.strip() for t in texts]


def generate_text(model, tok, device, start_word, length):
    """The API's /generate_with_llm: treat start_word as the question; `length` is the word budget.

    The budget is enforced in tokens (~1.5 per word), not by cutting words afterwards, so the
    closing phrase is never sliced off.  Budgets under ~20 words are too short to finish the format.
    """
    return generate_answers(model, tok, [start_word], device, max_new_tokens=max(8, int(length * 1.5)))[0]


# ---------------------------------------------------------------------------- RL
def starts_with_format(text):
    return text.strip().lower().startswith(START_PHRASE.lower())


def ends_with_format(text):
    return text.strip().lower().rstrip(" .!?").endswith(END_PHRASE)


def _words(text):
    return re.findall(r"[a-z']+", text.lower())


def format_reward(text, finished):
    """Score how well an answer follows the target format (max 2.0, min -1.5).

    Exact format is rare at first (0% after SFT), and a reward that is 0 for every sample gives
    GRPO no gradient (advantages are all 0).  So each end gets a graded score plus a bonus:

    start: 0.6 * (leading words of START_PHRASE matched) / len(START_PHRASE) + 0.4 if fully matched
    end:   same on the trailing words, but only counted if the model stopped itself (emitted EOS),
           otherwise a truncated answer could "end" with the phrase by luck.
    """
    w = _words(text)
    start_w, end_w = _words(START_PHRASE), _words(END_PHRASE)

    k = 0
    while k < len(start_w) and k < len(w) and w[k] == start_w[k]:
        k += 1
    r = 0.6 * k / len(start_w) + (0.4 if k == len(start_w) else 0.0)
    matched = k

    if finished:
        k = 0
        while k < len(end_w) and k < len(w) and w[-1 - k] == end_w[-1 - k]:
            k += 1
        r += 0.6 * k / len(end_w) + (0.4 if k == len(end_w) else 0.0)
        matched += k

    # Anti-hacking: without this the policy collapses to "<start> <end>" with no answer at all
    # (full format reward for zero content).  Require MIN_BODY_WORDS between the two phrases.
    body = len(w) - matched
    if body < MIN_BODY_WORDS:
        r -= 1.5 * (MIN_BODY_WORDS - max(body, 0)) / MIN_BODY_WORDS
    return r


def _sequence_logprobs(model, seqs, attn, prompt_len):
    """Per-token log-probs of the generated part of each sequence."""
    # left-padded prompts: derive position ids from the mask exactly as generate() does
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=seqs, attention_mask=attn, position_ids=pos).logits[:, prompt_len - 1 : -1]
    return torch.gather(F.log_softmax(logits.float(), -1), 2, seqs[:, prompt_len:].unsqueeze(-1)).squeeze(-1)


def rl_train(
    policy,
    ref,
    tok,
    questions,
    device,
    steps=60,
    q_per_step=4,
    group=8,
    lr=1e-5,
    beta=0.02,
    max_new_tokens=60,
    log=print,
    seed=0,
    chunk=8,
    on_step=None,
):
    """GRPO-style policy gradient.

    For each question sample `group` answers, score each with `format_reward`, and use the
    group-normalised reward as the advantage (no value network needed).  The loss is
        -A * log pi(answer) + beta * KL(pi || pi_ref)
    where the KL term (estimated per token) keeps the policy close to the SFT model so it
    still answers the question rather than reward-hacking with the phrases alone.
    """
    import random

    rng = random.Random(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    history = []
    for step in range(steps):
        qs = rng.sample(questions, q_per_step)
        prompts = [PROMPT_TEMPLATE.format(q=q) for q in qs]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        P = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            seqs = policy.generate(
                **enc,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                max_new_tokens=max_new_tokens,
                num_return_sequences=group,
                pad_token_id=tok.eos_token_id,
            )
        gen = seqs[:, P:]
        is_eos = gen == tok.eos_token_id
        finished = is_eos.any(1)
        # keep tokens up to and including the first EOS; mask everything after it
        eos_seen = is_eos.cumsum(1)
        gen_mask = ((eos_seen == 0) | ((eos_seen == 1) & is_eos)).float()
        prompt_attn = enc["attention_mask"].repeat_interleave(group, 0)
        attn = torch.cat([prompt_attn, gen_mask.long()], 1)

        texts = tok.batch_decode(gen, skip_special_tokens=True)
        rewards = torch.tensor([format_reward(t, bool(f)) for t, f in zip(texts, finished)], device=device)
        r = rewards.view(q_per_step, group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)

        # Dropout stays off: the policy must be scored in the same mode it sampled in, or the
        # policy/ref ratio (and KL) is dominated by dropout noise rather than learning.
        # Score in small chunks and backprop each one (gradient accumulation): the full batch of
        # logits (32 x ~100 tokens x 50k vocab) otherwise exhausts memory on a laptop.
        policy.eval()
        opt.zero_grad()
        n_tok = gen_mask.sum()
        kl_sum = 0.0
        for i in range(0, len(seqs), chunk):
            sl = slice(i, i + chunk)
            lp = _sequence_logprobs(policy, seqs[sl], attn[sl], P)
            with torch.no_grad():
                ref_lp = _sequence_logprobs(ref, seqs[sl], attn[sl], P)
            d = ref_lp - lp
            kl = torch.exp(d.clamp(max=10)) - d - 1  # k3 estimator of KL(pi||ref), >= 0
            loss = ((-adv[sl, None] * lp + beta * kl) * gen_mask[sl]).sum() / n_tok
            loss.backward()
            kl_sum += (kl.detach() * gen_mask[sl]).sum().item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        stats = {
            "step": step,
            "reward": rewards.mean().item(),
            "starts": sum(map(starts_with_format, texts)) / len(texts),
            "ends": sum(ends_with_format(t) and bool(f) for t, f in zip(texts, finished)) / len(texts),
            "kl": kl_sum / n_tok.item(),
        }
        history.append(stats)
        if on_step:
            on_step(step, policy)
        log(
            f"rl step {step:3d} reward {stats['reward']:.3f} starts {stats['starts']:.2f} "
            f"ends {stats['ends']:.2f} kl {stats['kl']:.4f}"
        )
    return history


def format_compliance(model, tok, questions, device, batch=8, **gen_kw):
    """Fraction of sampled answers that start / end / fully follow the format."""
    starts = ends = both = total = 0
    sample = []
    for i in range(0, len(questions), batch):
        for t in generate_answers(model, tok, questions[i : i + batch], device, **gen_kw):
            s, e = starts_with_format(t), ends_with_format(t)
            starts += s
            ends += e
            both += s and e
            total += 1
            if len(sample) < 5:
                sample.append(t)
    return {"starts": starts / total, "ends": ends / total, "both": both / total, "n": total}, sample


def save(model, tok, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
