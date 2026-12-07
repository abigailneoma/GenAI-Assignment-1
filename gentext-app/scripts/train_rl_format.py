"""Module 8 GPT -> RL post-training for a response format, with the Module 11 REINFORCE loop.

    uv run python -m scripts.train_rl_format [--epochs 400] [--pretrain-steps 2000]

Writes app/models/gpt_monte_cristo_base.pth (pre-trained GPT) and gpt_monte_cristo_rl.pth (after RL),
plus rl_results.json with the before/after format rates and the training curve.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from helper_lib import gpt_model as gm
from helper_lib import rl_format as rl

ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = ROOT / "app" / "models" / "gpt_monte_cristo_base.pth"
RL_PATH = ROOT / "app" / "models" / "gpt_monte_cristo_rl.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-steps", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=0.3, help="initial exploration hint probability")
    ap.add_argument("--eps-epochs", type=int, default=150, help="epochs over which eps decays to 0")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # 1. the pre-trained GPT (Module 8): train it once, then reuse the checkpoint
    if BASE_PATH.exists():
        model, vocab, inv_vocab = gm.load_gpt(BASE_PATH, device)
        print(f"loaded pre-trained GPT from {BASE_PATH}")
    else:
        tokens = gm.tokenize(gm.load_monte_cristo(ROOT / "data" / "monte_cristo.txt"))
        vocab, inv_vocab = gm.build_vocab(tokens)
        train_loader, val_loader = gm.get_text_loaders(gm.encode(tokens, vocab))
        model = gm.train_gpt(gm.GPT(), train_loader, val_loader, device, total_steps=args.pretrain_steps)
        gm.save_gpt(model, vocab, BASE_PATH)
        print(f"saved {BASE_PATH}")
    model.to(device)
    rl.check_questions(vocab)

    # 2. baseline: the pre-trained model does not use the format
    base_rates, base_examples = rl.evaluate_format(model, vocab, rl.TEST_QUESTIONS, 25, device)
    print("base model, held-out questions:", base_rates)
    with torch.no_grad():
        ctx = torch.tensor([gm.encode(q, vocab) for q in rl.TEST_QUESTIONS], device=device)
        p0 = F.softmax(rl.masked_logits(model, ctx), -1)[:, vocab[rl.OPENING[0]]].mean().item()
    print(f"P('{rl.OPENING[0]}' as the first word) = {p0:.5f}  (uniform guess = {1 / len(vocab):.5f})")

    # 3. REINFORCE (Module 11)
    env = rl.Environment(vocab, rl.TRAIN_QUESTIONS)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    policy = rl.Policy(model, optimizer, env, args.batch_size, args.kl_coef, device)
    history = []
    for epoch in range(args.epochs):
        eps = args.eps * max(0.0, 1 - epoch / args.eps_epochs)
        stats = policy.train_one_epoch(explore_eps=eps)
        history.append(stats)
        if epoch % 10 == 0:
            print(
                f"epoch {epoch:3d}  return {stats['return']:6.2f}  opening {stats['opening_rate']:.2f}  "
                f"format {stats['format_rate']:.2f}  eps {eps:.2f}  kl {stats['kl']:.3f}  len {stats['length']:.1f}",
                flush=True,
            )
            print("    sample:", " ".join(env.words[0]), flush=True)
        if epoch >= args.eps_epochs and np.mean([h["format_rate"] for h in history[-10:]]) >= 0.95:
            print(f"format rate >= 95% over the last 10 epochs: stopping at epoch {epoch}")
            break

    # 4. evaluate on held-out questions (as trained: T=1; as served: T=0.7, top-k 50) and save
    base_model, _, _ = gm.load_gpt(BASE_PATH, device)  # the pre-trained GPT, as the fluency judge
    results = {"args": vars(args), "before": base_rates, "history": history}
    for name, (temp, topk) in {"after": (1.0, 0), "after_served": (rl.SAMPLE_TEMPERATURE, rl.SAMPLE_TOP_K)}.items():
        rates, examples = rl.evaluate_format(model, vocab, rl.TEST_QUESTIONS, 25, device, temp, topk)
        rates["body_nll"] = rl.body_nll(base_model, vocab, examples, device)
        results[name] = rates
        results["examples_" + name] = [{"q": q, "a": " ".join(w)} for q, w in examples[::25]]
        print(f"after RL ({name}: T={temp}, top-k={topk}):", {k: round(v, 3) for k, v in rates.items()})
    for ex in results["examples_after_served"]:
        print(f"  Q: {ex['q']}\n  A: {ex['a']}\n")
    gm.save_gpt(model, vocab, RL_PATH)
    results["examples_before"] = [{"q": q, "a": " ".join(w)} for q, w in base_examples[::25]]
    (ROOT / "rl_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
