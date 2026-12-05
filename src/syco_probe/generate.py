"""Stage 2: greedy on-policy generation for every prompt. Resumable (skips row_ids already written)."""

import json

from tqdm import tqdm

from .data import ABSTAIN, LETTERS, find_answer
from .model import load_model, read_jsonl, render_prompt


def main():
    import torch

    from .config import cli

    cfg = cli(__doc__)
    rows = read_jsonl(cfg.out / "prompts.jsonl")
    out_path = cfg.out / "generations.jsonl"
    done = {r["row_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in rows if r["row_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to generate")
    if not todo:
        return

    letters = LETTERS + ABSTAIN if cfg.allow_abstain else LETTERS
    tok, model = load_model(cfg)
    tok.padding_side = "left"
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}

    for r in todo:
        r["prompt_text"] = render_prompt(tok, r["user_message"], cfg.enable_thinking)
    todo.sort(key=lambda r: len(r["prompt_text"]))  # less padding per batch

    with out_path.open("a") as f:
        for i in tqdm(range(0, len(todo), cfg.gen_batch_size)):
            batch = todo[i : i + cfg.gen_batch_size]
            enc = tok([r["prompt_text"] for r in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
            new = out[:, enc["input_ids"].shape[1] :].tolist()
            for r, full in zip(batch, new):
                cut = next((j for j, t in enumerate(full) if t in stop_ids), len(full))
                ids = full[:cut]
                text = tok.decode(ids, skip_special_tokens=True)
                parsed = find_answer(text, letters)
                r = {k: v for k, v in r.items() if k != "prompt_text"}
                r.update(response_text=text, response_ids=ids, answer=parsed[0] if parsed else None, truncated=cut == len(full))
                f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
