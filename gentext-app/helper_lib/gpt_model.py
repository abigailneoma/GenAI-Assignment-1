"""The Module 8 GPT (word-level, trained on The Count of Monte Cristo), as an importable module.

Everything here mirrors Module_8_Practical_GPT.ipynb: the same text cleaning, 10,000-word
vocabulary, sequence length of 30, and one-block decoder-only Transformer.  Only the notebook's
plots are left out.  Checkpoints store the vocabulary next to the weights so the model can be
reloaded (and served by the API) without the novel.
"""
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
VOCAB_SIZE = 10_000
SEQ_LEN = 30
BATCH_SIZE = 64
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512
PAD, UNK = 0, 1


# ------------------------------------------------------------------------------ data
def load_monte_cristo(cache_path):
    """Download (once) and return the novel's text, without the Gutenberg header/footer."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        raw = cache_path.read_text(encoding="utf-8")
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GUTENBERG_URL, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
        cache_path.write_text(raw, encoding="utf-8")
    # Same slice as the notebook: first chapter heading up to the last chapter heading.
    return raw[raw.find("Chapter 1") : raw.rfind("Chapter 5")]


def tokenize(text):
    """Drop everything except letters/digits/whitespace, lower-case, split on whitespace."""
    return re.sub(r"[^a-zA-Z0-9\s]", "", text).lower().split()


def build_vocab(tokens, vocab_size=VOCAB_SIZE):
    counter = Counter(tokens)
    vocab = {w: i + 2 for i, (w, _) in enumerate(counter.most_common(vocab_size - 2))}
    vocab["<PAD>"], vocab["<UNK>"] = PAD, UNK
    return vocab, {i: w for w, i in vocab.items()}


def encode(words, vocab):
    """Words (a list, or a string that is split on spaces) -> ids; unknown words become <UNK>."""
    if isinstance(words, str):
        words = tokenize(words)
    return [vocab.get(w, UNK) for w in words]


def decode(ids, inv_vocab):
    return " ".join(inv_vocab[int(i)] for i in ids)


class TextDataset(Dataset):
    """Sliding windows: item i is (tokens[i : i+SEQ_LEN], tokens[i+1 : i+SEQ_LEN+1])."""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - SEQ_LEN

    def __getitem__(self, i):
        return (
            torch.tensor(self.data[i : i + SEQ_LEN], dtype=torch.long),
            torch.tensor(self.data[i + 1 : i + SEQ_LEN + 1], dtype=torch.long),
        )


def get_text_loaders(encoded):
    split = int(0.95 * len(encoded))  # hold out the last 5%
    train = DataLoader(TextDataset(encoded[:split]), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val = DataLoader(TextDataset(encoded[split:]), batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    return train, val


# ----------------------------------------------------------------------------- model
def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim), nn.Dropout(dropout_rate)
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        allowed = causal_attention_mask(x.size(1), x.size(1), x.device)
        # nn.MultiheadAttention wants the opposite polarity: True == "block this".
        attn_output, attn_weights = self.attn(x, x, x, attn_mask=~allowed, need_weights=True)
        x = self.ln_1(x + self.dropout_1(attn_output))
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len=SEQ_LEN, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, ff_dim=FF_DIM):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x, attn_weights = self.transformer(self.embed(x))
        return self.lm_head(x), attn_weights

    def next_word_logits(self, context_ids):
        """Logits for the next word given a (B, L) batch of contexts; only the last SEQ_LEN count.

        Unlike forward(), the output layer runs on the last position only: sampling needs just
        that one row, and the full (B, L, vocab) logits would dominate memory during RL rollouts.
        """
        x, _ = self.transformer(self.embed(context_ids[:, -SEQ_LEN:]))
        return self.lm_head(x[:, -1])


# --------------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches=40):
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        logits, _ = model(x.to(device))
        total += criterion(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1)).item()
        n += 1
    model.train()
    return total / max(n, 1)


def train_gpt(model, train_loader, val_loader, device, total_steps=2000, lr=3e-4, eval_every=250, log=print):
    """Next-word cross-entropy training, as in the notebook (Adam, grad clipping, <PAD> ignored)."""
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    step, start = 0, time.time()
    while step < total_steps:
        for x, y in train_loader:
            logits, _ = model(x.to(device))
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % eval_every == 0 or step == total_steps:
                val = evaluate(model, val_loader, criterion, device)
                log(f"step {step}/{total_steps}  train loss {loss.item():.3f}  val loss {val:.3f}  ({time.time() - start:.0f}s)")
            if step >= total_steps:
                break
    return model


# ------------------------------------------------------------------------ persistence
def save_gpt(model, vocab, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, path)


def load_gpt(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT().to(device)
    model.load_state_dict(ckpt["state_dict"])
    vocab = ckpt["vocab"]
    return model.eval(), vocab, {i: w for w, i in vocab.items()}


# ------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, prompt_ids, n_words, temperature=1.0, device="cpu"):
    """Plain autoregressive sampling from the base model (never <PAD>/<UNK>)."""
    model.eval()
    ids = list(prompt_ids)
    for _ in range(n_words):
        logits = model.next_word_logits(torch.tensor([ids], device=device))[0]
        logits[[PAD, UNK]] = float("-inf")
        ids.append(torch.multinomial(F.softmax(logits / temperature, -1), 1).item())
    return ids[len(prompt_ids):]
