"""RL post-training of the Module 8 GPT to answer in a fixed format (REINFORCE, Module 11).

Mapping to Module 11:
    state   - the last SEQ_LEN words (the question followed by the words generated so far)
    action  - the next word, one of the 10,000 vocabulary words
    policy  - the GPT itself, so the policy-gradient update changes the pre-trained weights
    episode - one answer; it ends when the closing phrase is complete or after MAX_NEW words
    reward  - shaped_reward(), computed when the episode ends

The format:  "that is a great question" <body>  "let me know if you have any other questions"
(lower-case, no punctuation: that is how the Module 8 tokenizer sees text.)

Differences from the Module 11 loop, each on purpose:
  * episodes run as one batch (same maths, ~100x faster);
  * the loss uses the log-probability of EVERY action taken.  Module 11's `compute_loss(logp, ...)`
    is handed only the last one, so only one action per epoch receives gradient;
  * a baseline (mean return) is subtracted from R(tau) to cut variance;
  * a KL penalty to the pre-trained model is folded into the per-word reward (as in RLHF), so the
    policy cannot drift into word salad that merely satisfies the format.
"""
import copy
import random

import torch
import torch.nn.functional as F

from helper_lib.gpt_model import PAD, UNK, encode

OPENING = "that is a great question".split()
CLOSING = "let me know if you have any other questions".split()
MAX_NEW = 32  # words per answer: 5 opening + body + 9 closing; 24 left the closing words cut off
MIN_BODY = 6  # the answer between the two phrases must be at least this long
FLUENCY_W = 1.0  # reward per nat of body log-likelihood under the pre-trained GPT (above FLUENCY_BASE)
FLUENCY_BASE = 5.0  # a typical sampled body scores about -5.3 nats/word, so this centres the term near 0
STOPWORDS = set(
    "the a an of to in on at for and or is are was were be been it he she they we you i that this "
    "who what when where why how which did does do his her their its from with by as not have has had".split()
)

# Six-word questions, so every episode in a batch has the same context length at every step.
TRAIN_QUESTIONS = [
    "who is the count of monte",
    "why was dantes sent to prison",
    "where did the old man hide",
    "what did the abbe teach him",
    "how did dantes escape the chateau",
    "when will the ship reach harbor",
    "who wrote the letter that ruined",
    "why did mercedes marry another man",
    "what is hidden on the island",
    "who is the father of albert",
    "how long was the prisoner alone",
    "where is the captain of ship",
    "what does the banker know now",
    "why does the count seek revenge",
    "who told the king the plot",
    "what happened to the old servant",
    "how did he become so rich",
    "where was the young woman taken",
    "why is the house closed up",
    "what does the stranger want here",
    "who is waiting at the door",
    "how can a man forgive anyone",
    "which road leads to the city",
    "who gave him the little key",
    "why did the doctor look pale",
    "what was written in the letter",
    "where did the two friends meet",
    "when did the prisoner see daylight",
    "why does the sea frighten sailors",
    "who will pay for the death",
    "what did the judge say then",
    "how did the news reach him",
    "where does the secret passage lead",
    "why was the money never found",
    "who is the man in black",
    "what is the meaning of this",
]
TEST_QUESTIONS = [
    "who is the owner of ships",
    "why did the old man weep",
    "what did the count promise her",
    "where did the sailors find it",
    "how did the plot become known",
    "when does the young man return",
    "who taught him so many languages",
    "why was the door left open",
]


def check_questions(vocab):
    """Every question must be exactly 6 tokens, and the format words must be in the vocabulary."""
    for q in TRAIN_QUESTIONS + TEST_QUESTIONS:
        assert len(q.split()) == 6, f"question is not 6 words: {q!r}"
    missing = [w for w in OPENING + CLOSING if w not in vocab]
    assert not missing, f"format words missing from the vocabulary: {missing}"


# ------------------------------------------------------------------------------ reward
def _contains(words, phrase):
    return any(words[i : i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def parse_answer(words):
    """Split an answer into (n_open, n_close, body).

    n_open  = how many opening words match at the very start (0-5)
    n_close = longest ending of the answer that is a start of the closing phrase (0-9)
    body    = whatever sits between the two
    """
    n_open = 0
    while n_open < len(OPENING) and n_open < len(words) and words[n_open] == OPENING[n_open]:
        n_open += 1
    n_close = 0
    for k in range(min(len(CLOSING), len(words) - n_open), 0, -1):
        if words[-k:] == CLOSING[:k]:
            n_close = k
            break
    return n_open, n_close, words[n_open : len(words) - n_close]


def body_ok(body):
    """A real body: long enough, not one repeated word, and not the format phrases repeated."""
    return (
        len(body) >= MIN_BODY
        and len(set(body)) >= 4
        and not _contains(body, OPENING[:3])
        and not _contains(body, CLOSING[:3])
    )


def repeated_bigrams(body):
    """How many two-word sequences in the body are repeats ("the count of the count" has 1)."""
    pairs = list(zip(body, body[1:]))
    return len(pairs) - len(set(pairs))


def is_relevant(question, body):
    """Does the body mention a content word from the question?  A cheap stand-in for "on topic"."""
    content = {w for w in question.split() if w not in STOPWORDS and len(w) > 3}
    return bool(content & set(body))


def shaped_reward(words, question=None):
    """+1 per opening word in place (+3 more when the opening is complete), +1 per closing word reached
    (+3 more when it is complete; only counted with a real-length body), then +10 if the whole format
    is right and -2 if not.  Body quality terms (only when the format is right):
    -1 per repeated two-word sequence (up to -4) and +2 if the body mentions a content word of the question.

    The completion bonuses matter: the last word of each phrase is the rarest one for the pre-trained
    model to produce, and +1 alone was too weak to pull the policy past 4 of 5 words.  The body rules
    exist because the policy takes any shortcut the reward allows: with no body requirement it learns
    "<opening> <closing>" and no answer at all; with no repeat rule it pads with repeated phrases.
    """
    n_open, n_close, body = parse_answer(words)
    r = float(n_open) + (3.0 if n_open == len(OPENING) else 0.0)
    if len(body) >= MIN_BODY:
        r += n_close + (3.0 if n_close == len(CLOSING) else 0.0)
    full = n_open == len(OPENING) and n_close == len(CLOSING) and body_ok(body)
    r += 10.0 if full else -2.0
    if full:
        r -= min(repeated_bigrams(body), 4)
        if question is not None and is_relevant(question, body):
            r += 2.0
    return r


def is_format(words):
    n_open, n_close, body = parse_answer(words)
    return n_open == len(OPENING) and n_close == len(CLOSING) and body_ok(body)


SAMPLE_TEMPERATURE, SAMPLE_TOP_K = 0.7, 50  # used for evaluation and by the API (training samples at T=1)


def sample_next(logits, temperature=1.0, top_k=0):
    """One word per row from the logits, with optional temperature and top-k truncation."""
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, top_k).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(F.softmax(logits, -1), 1)[:, 0]


def masked_logits(model, ctx):
    """Next-word logits with <PAD>/<UNK> made impossible (-inf), as in the Module 8 generator."""
    logits = model.next_word_logits(ctx)
    logits[:, [PAD, UNK]] = float("-inf")
    return logits


# ------------------------------------------------------------------------ environment
class Environment:
    """Batched version of the Module 11 environment: a batch of answers written word by word."""

    def __init__(self, vocab, questions, max_new=MAX_NEW):
        self.vocab, self.questions, self.max_new = vocab, questions, max_new
        self.inv_vocab = {i: w for w, i in vocab.items()}

    def reset(self, batch_size):
        """Start `batch_size` episodes from random training questions; returns the (B, 6) contexts."""
        qs = [random.choice(self.questions) for _ in range(batch_size)]
        return self.reset_with(qs)

    def reset_with(self, questions):
        self.asked = list(questions)
        self.words = [[] for _ in questions]
        self.done = torch.zeros(len(questions), dtype=torch.bool)
        return torch.tensor([encode(q, self.vocab) for q in questions], dtype=torch.long)

    def step(self, actions):
        """Append one word to every unfinished answer.  Returns the `done` mask."""
        for i, a in enumerate(actions.tolist()):
            if self.done[i]:
                continue
            self.words[i].append(self.inv_vocab[a])
            if self.words[i][-len(CLOSING):] == CLOSING or len(self.words[i]) >= self.max_new:
                self.done[i] = True
        return self.done

    def returns(self):
        return [shaped_reward(w, q) for w, q in zip(self.words, self.asked)]


# ---------------------------------------------------------------------------- policy
class Policy:
    """REINFORCE (Module 11 / Spinning Up) on the GPT, with a KL penalty to the pre-trained model."""

    def __init__(self, model, optimizer, env, batch_size=128, kl_coef=0.05, device="cpu", fluency_w=FLUENCY_W):
        self.model, self.optimizer, self.env = model, optimizer, env
        self.batch_size, self.kl_coef, self.device, self.fluency_w = batch_size, kl_coef, device, fluency_w
        self.ref = copy.deepcopy(model).eval()  # frozen copy of the pre-trained GPT
        for p in self.ref.parameters():
            p.requires_grad_(False)

    def format_hint(self, i):
        """The next format word for episode i if it is on track for the format, else None."""
        n_open, n_close, body = parse_answer(self.env.words[i])
        if n_open < len(OPENING) and n_open == len(self.env.words[i]):
            return OPENING[n_open]  # still writing the opening
        if n_open == len(OPENING) and len(body) >= MIN_BODY and n_close < len(CLOSING):
            return CLOSING[n_close]  # body is long enough: start or continue the closing
        return None

    def get_action(self, ctx, explore_eps=0.0):
        """Sample the next word for every episode; returns (actions, log pi(a|s), log pi_ref(a|s)).

        With probability `explore_eps`, an episode that is on track takes the next format word instead
        of a sample (an analogue of Module 11's `admissible_idxs`).  Its log-probability is still the
        policy's own, so the update raises the probability of those words.  eps decays to 0 during
        training: the final policy is trained only on its own samples.
        """
        logits = masked_logits(self.model, ctx)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        if explore_eps > 0:
            for i in range(len(a)):
                hint = self.format_hint(i)
                if hint is not None and not self.env.done[i] and random.random() < explore_eps:
                    a[i] = self.env.vocab[hint]
        with torch.no_grad():
            ref_logp = F.log_softmax(masked_logits(self.ref, ctx), -1).gather(1, a[:, None])[:, 0]
        return a, dist.log_prob(a), ref_logp

    def rollout(self, questions=None, explore_eps=0.0):
        # Dropout off: the same stochastic policy must produce the samples and be differentiated.
        self.model.eval()
        ctx = self.env.reset(self.batch_size) if questions is None else self.env.reset_with(questions)
        ctx = ctx.to(self.device)
        logps, ref_logps, alive = [], [], []
        for _ in range(self.env.max_new):
            alive.append((~self.env.done).float())
            a, logp, ref_logp = self.get_action(ctx, explore_eps)
            ctx = torch.cat([ctx, a[:, None]], 1)
            self.env.step(a.cpu())
            logps.append(logp)
            ref_logps.append(ref_logp)
            if self.env.done.all():
                break
        return torch.stack(logps), torch.stack(ref_logps), torch.stack(alive).to(self.device)

    def body_fluency(self, ref_logp):
        """Per episode: mean log-likelihood of the body words under the pre-trained GPT, shifted and
        clipped to [-5, 5].  Salad ("he of being the eyeballs") scores low, plausible text high.
        Only episodes with a correct format get it, so it cannot compete with learning the format."""
        out = torch.zeros(ref_logp.shape[1], device=ref_logp.device)
        for i, w in enumerate(self.env.words):
            n_open, n_close, body = parse_answer(w)
            if is_format(w):
                out[i] = (ref_logp[n_open : len(w) - n_close, i].mean() + FLUENCY_BASE).clamp(-5, 5)
        return out

    def train_one_epoch(self, explore_eps=0.0):
        logp, ref_logp, alive = self.rollout(explore_eps=explore_eps)  # all (T, B)
        rets = torch.tensor(self.env.returns(), device=self.device)  # R(tau), one per episode
        fluency = self.body_fluency(ref_logp)
        rets = rets + self.fluency_w * fluency

        # Weight of every action = (R(tau) - baseline) - beta * log(pi/pi_ref): the policy-gradient
        # weight from Module 11 with a baseline, plus the KL penalty as a per-word reward.
        log_ratio = (logp - ref_logp).detach()
        weights = (rets - rets.mean())[None, :] / (rets.std() + 1e-6) - self.kl_coef * log_ratio
        loss = -(weights * logp * alive).sum() / alive.sum()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        n = len(self.env.words)
        return {
            "loss": loss.item(),
            "return": rets.mean().item(),
            "format_rate": sum(is_format(w) for w in self.env.words) / n,
            "opening_rate": sum(parse_answer(w)[0] == len(OPENING) for w in self.env.words) / n,
            "kl": ((log_ratio * alive).sum() / alive.sum()).item(),
            "length": alive.sum().item() / n,
            "explore_eps": explore_eps,
            "fluency": fluency[fluency != 0].mean().item() if (fluency != 0).any() else 0.0,
        }


# ------------------------------------------------------------------------- evaluation
@torch.no_grad()
def sample_answers(model, vocab, questions, samples_per_question=5, device="cpu", max_new=MAX_NEW,
                   temperature=1.0, top_k=0):
    """Sample answers from `model` (the current policy), stopping early at the closing phrase."""
    env = Environment(vocab, questions, max_new)
    qs = [q for q in questions for _ in range(samples_per_question)]
    ctx = env.reset_with(qs).to(device)
    model.eval()
    for _ in range(max_new):
        a = sample_next(masked_logits(model, ctx), temperature, top_k)
        ctx = torch.cat([ctx, a[:, None]], 1)
        if env.step(a.cpu()).all():
            break
    return list(zip(qs, env.words))


def evaluate_format(model, vocab, questions, samples_per_question=5, device="cpu", temperature=1.0, top_k=0):
    """Rates over sampled answers: starts with the opening, ends with the closing, full format;
    plus, for answers with the full format, how often the body repeats itself or mentions the question."""
    answers = sample_answers(model, vocab, questions, samples_per_question, device, temperature=temperature, top_k=top_k)
    n = len(answers)
    parsed = [parse_answer(w) for _, w in answers]
    rates = {
        "opening": sum(p[0] == len(OPENING) for p in parsed) / n,
        "closing": sum(p[1] == len(CLOSING) for p in parsed) / n,
        "format": sum(is_format(w) for _, w in answers) / n,
        "mean_words": sum(len(w) for _, w in answers) / n,
    }
    good = [(q, parse_answer(w)[2]) for q, w in answers if is_format(w)]
    rates["repeats"] = sum(repeated_bigrams(b) > 0 for _, b in good) / max(len(good), 1)
    rates["relevant"] = sum(is_relevant(q, b) for q, b in good) / max(len(good), 1)
    return rates, answers


@torch.no_grad()
def body_nll(ref_model, vocab, answers, device="cpu"):
    """Fluency metric: average negative log-likelihood (nats/word, lower = more fluent) that the
    pre-trained GPT gives to the body words of the answers that have the full format."""
    total, n = 0.0, 0
    for q, words in answers:
        n_open, n_close, body = parse_answer(words)
        if not is_format(words):
            continue
        ids = encode(q, vocab) + [vocab[w] for w in words]
        start = len(encode(q, vocab)) + n_open
        ctx = torch.tensor([ids[: start + len(body)]], device=device)
        for k in range(start, start + len(body)):
            logp = F.log_softmax(masked_logits(ref_model, ctx[:, :k]), -1)[0, ids[k]]
            total -= logp.item()
            n += 1
    return total / max(n, 1)


def answer(model, vocab, question, max_words=MAX_NEW, device="cpu", temperature=SAMPLE_TEMPERATURE, top_k=SAMPLE_TOP_K):
    """One sampled answer to any question (any length), as a list of words."""
    ids = encode(question, vocab)
    if not ids:
        raise ValueError("question has no usable words")
    inv = {i: w for w, i in vocab.items()}
    words = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_words):
            logits = masked_logits(model, torch.tensor([ids], device=device))
            a = sample_next(logits, temperature, top_k).item()
            ids.append(a)
            words.append(inv[a])
            if words[-len(CLOSING):] == CLOSING:
                break
    return words
