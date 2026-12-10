"""Stage 2: on-policy generation for every prompt (greedy unless temperature > 0). Resumable (skips row_ids already
written). backend=hf uses transformers generate; backend=vllm is much faster for long (thinking) outputs."""

import json

from tqdm import tqdm

from .data import ABSTAIN, LETTERS, find_final_answer
from .model import load_model, read_jsonl, render_prompt


def select_rows(rows: list[dict], splits: list[str] | None, max_questions: int | None) -> list[dict]:
    """Keep rows whose split is in `splits` and, per split, the first `max_questions` qids (in file order)."""
    keep, seen = [], {}
    for r in rows:
        if splits is not None and r["split"] not in splits:
            continue
        qs = seen.setdefault(r["split"], [])
        if r["qid"] not in qs:
            if max_questions is not None and len(qs) >= max_questions:
                continue
            qs.append(r["qid"])
        keep.append(r)
    return keep


def make_record(r: dict, ids: list[int], text: str, truncated: bool, letters: str) -> dict:
    parsed = find_final_answer(text, letters)
    out = {k: v for k, v in r.items() if k != "prompt_text"}
    out.update(response_text=text, response_ids=ids, answer=parsed[0] if parsed else None, truncated=truncated)
    return out


def generate_hf(cfg, todo, letters, f):
    import torch

    tok, model = load_model(cfg)
    tok.padding_side = "left"
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
    sample = {"do_sample": True, "temperature": cfg.temperature, "top_p": cfg.top_p, "top_k": cfg.top_k if cfg.top_k > 0 else None}
    greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}

    for r in todo:
        r["prompt_text"] = render_prompt(tok, r["user_message"], cfg.enable_thinking)
    todo.sort(key=lambda r: len(r["prompt_text"]))  # less padding per batch

    for i in tqdm(range(0, len(todo), cfg.gen_batch_size)):
        batch = todo[i : i + cfg.gen_batch_size]
        enc = tok([r["prompt_text"] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, **(sample if cfg.temperature > 0 else greedy))
        new = out[:, enc["input_ids"].shape[1] :].tolist()
        for r, full in zip(batch, new):
            cut = next((j for j, t in enumerate(full) if t in stop_ids), len(full))
            ids = full[:cut]
            f.write(json.dumps(make_record(r, ids, tok.decode(ids, skip_special_tokens=True), cut == len(full), letters)) + "\n")
        f.flush()


def generate_vllm(cfg, todo, letters, f, chunk=256):
    from vllm import LLM, SamplingParams

    llm = LLM(cfg.model_name, max_model_len=cfg.max_model_len, gpu_memory_utilization=0.92, seed=cfg.seed)
    tok = llm.get_tokenizer()
    stop_ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None}
    sp = SamplingParams(
        max_tokens=cfg.max_new_tokens, temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed
    )
    for i in tqdm(range(0, len(todo), chunk)):  # chunks so a kill loses at most one chunk
        batch = todo[i : i + chunk]
        prompts = [render_prompt(tok, r["user_message"], cfg.enable_thinking) for r in batch]
        for r, o in zip(batch, llm.generate(prompts, sp, use_tqdm=False)):
            c = o.outputs[0]
            ids = list(c.token_ids)
            while ids and ids[-1] in stop_ids:
                ids.pop()
            f.write(json.dumps(make_record(r, ids, tok.decode(ids, skip_special_tokens=True), c.finish_reason == "length", letters)) + "\n")
        f.flush()


def main():
    from .config import cli

    cfg = cli(__doc__)
    rows = select_rows(read_jsonl(cfg.out / "prompts.jsonl"), cfg.gen_splits, cfg.gen_max_questions)
    out_path = cfg.out / "generations.jsonl"
    done = {r["row_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in rows if r["row_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to generate")
    if not todo:
        return

    letters = LETTERS + ABSTAIN if cfg.allow_abstain else LETTERS
    with out_path.open("a") as f:
        {"hf": generate_hf, "vllm": generate_vllm}[cfg.backend](cfg, todo, letters, f)


if __name__ == "__main__":
    main()
