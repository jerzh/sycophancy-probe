import json
from pathlib import Path


def load_model(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=getattr(torch, cfg.dtype), device_map="auto"
    )
    model.eval()
    return tok, model


def render_prompt(tok, user_message: str, enable_thinking: bool) -> str:
    # enable_thinking is a Qwen3 template variable; other templates ignore it.
    return tok.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]
