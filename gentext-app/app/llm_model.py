"""Loads the RL post-trained Module 8 GPT for /generate_with_llm."""
from pathlib import Path

from helper_lib.gpt_model import load_gpt

LLM_PATH = Path(__file__).parent / "models" / "gpt_monte_cristo_rl.pth"


def load_llm():
    """Returns (model, vocab) or (None, None) when the checkpoint is missing."""
    if not LLM_PATH.exists():
        return None, None
    model, vocab, _ = load_gpt(LLM_PATH)
    return model, vocab
