"""Loads the fine-tuned + RL post-trained GPT-2 (Module 9 / RL practice) for /generate_with_llm."""
from pathlib import Path

from helper_lib import llm

APP_DIR = Path(__file__).parent
LLM_PATH = APP_DIR / "llm_rl"


def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not LLM_PATH.exists():
        return None, None, None
    device = llm.get_device()
    tok = AutoTokenizer.from_pretrained(LLM_PATH)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return AutoModelForCausalLM.from_pretrained(LLM_PATH).to(device).eval(), tok, device
