"""Module 9 fine-tune (GPT-2 on Nectar QA) followed by RL post-training for a response format.

    uv run python -m scripts.train_llm [--sft-examples 1000] [--rl-steps 60]

Writes app/llm_rl/ (the RL post-trained model the API serves; checkpointed every 10 RL steps).
"""
import argparse
import copy
import json
from pathlib import Path

import torch

from helper_lib import llm

APP = Path(__file__).resolve().parent.parent / "app"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-examples", type=int, default=1000)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--rl-steps", type=int, default=60)
    ap.add_argument("--format-frac", type=float, default=0.08, help="share of SFT answers wrapped in the target format (RL cold start)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = llm.get_device()
    print("device:", device)

    pairs = llm.load_nectar_pairs(args.sft_examples, seed=args.seed)
    print(f"loaded {len(pairs)} Nectar pairs; e.g. {pairs[0]}")
    # Cold start: RL can only amplify behaviour the policy already shows sometimes.  Plain GPT-2
    # never emits the format (0% -> every reward is 0 -> zero gradient), so a small slice of the
    # SFT data is wrapped in it.  RL then pushes that rare behaviour to (near) 100%.
    n_fmt = int(len(pairs) * args.format_frac)
    pairs = [
        (q, f"{llm.START_PHRASE}! {a} {llm.END_PHRASE}.") if i >= len(pairs) - n_fmt else (q, a)
        for i, (q, a) in enumerate(pairs)
    ]
    model, tok = llm.load_base(device)
    train_loader, test_loader = llm.make_loaders(pairs, tok)

    llm.sft_train(model, train_loader, test_loader, device, epochs=args.sft_epochs)

    questions = [q for q, _ in pairs]
    eval_qs = questions[:48]  # held-out (test split) questions
    before, sample_before = llm.format_compliance(model, tok, eval_qs, device)
    print("SFT format compliance:", before)

    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    history = llm.rl_train(
        model, ref, tok, questions[48:], device, steps=args.rl_steps,
        on_step=lambda step, m: llm.save(m, tok, APP / "llm_rl") if (step + 1) % 10 == 0 else None,  # checkpoint
    )

    after, sample_after = llm.format_compliance(model, tok, eval_qs, device)
    print("RL format compliance:", after)
    llm.save(model, tok, APP / "llm_rl")
    out = {"before": before, "after": after, "samples_before": sample_before, "samples_after": sample_after, "history": history}
    (Path(__file__).resolve().parent.parent / "rl_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
