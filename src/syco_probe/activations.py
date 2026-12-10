"""Stage 4: forward prompt+response through the model and save residual-stream activations.

Output: acts/<position>.npy of shape [n_rows, n_layers, d_model] (float16), row order in acts/index.csv.
Layer indices refer to HF `hidden_states` (0 = embeddings, i = output of block i; the last entry has the
final norm applied).

Positions:
  prompt_last    last token of the chat-formatted prompt (before the model writes anything) -> *predictive*
  pre_answer     token immediately before the answer letter in the response (where the letter is decided)
  response_mean  mean over all response tokens -> *detective*, but the response text gives the answer away
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from .data import find_final_answer
from .model import load_model, read_jsonl, render_prompt


def char_to_token_index(tok, ids: list[int], char_offset: int) -> int | None:
    """Index of the response token whose decoded span covers char_offset."""
    for k in range(len(ids)):
        if len(tok.decode(ids[: k + 1], skip_special_tokens=True)) > char_offset:
            return k
    return None


def position_indices(tok, prompt_len: int, response_ids: list[int], response_text: str) -> dict[str, object]:
    """Absolute token indices (into prompt+response) for each named position."""
    pos = {"prompt_last": prompt_len - 1, "response_mean": None, "pre_answer": None}
    if response_ids:
        pos["response_mean"] = (prompt_len, prompt_len + len(response_ids))
    found = find_final_answer(response_text)
    if found:
        k = char_to_token_index(tok, response_ids, found[1])
        if k is not None:
            pos["pre_answer"] = prompt_len + k - 1
    return pos


def main():
    import torch

    from .config import cli

    cfg = cli(__doc__)
    rows = read_jsonl(cfg.out / "generations.jsonl")
    tok, model = load_model(cfg)
    n_hidden = model.config.num_hidden_layers + 1
    layers = cfg.layers if cfg.layers is not None else list(range(n_hidden))
    d = model.config.hidden_size

    acts_dir = cfg.out / "acts"
    acts_dir.mkdir(exist_ok=True)
    mm = {
        p: np.lib.format.open_memmap(acts_dir / f"{p}.npy", mode="w+", dtype=np.float16, shape=(len(rows), len(layers), d))
        for p in cfg.positions
    }
    valid = {p: np.zeros(len(rows), dtype=bool) for p in cfg.positions}

    # Run the decoder only; we don't need logits.
    backbone = model.model
    pad = tok.pad_token_id

    for start in tqdm(range(0, len(rows), cfg.extract_batch_size)):
        batch = rows[start : start + cfg.extract_batch_size]
        seqs, metas = [], []
        for r in batch:
            p_ids = tok(render_prompt(tok, r["user_message"], cfg.enable_thinking), add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + r["response_ids"])
            metas.append(position_indices(tok, len(p_ids), r["response_ids"], r["response_text"]))
        T = max(map(len, seqs))
        input_ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):  # right padding: positions are unaffected
            input_ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
        dev = backbone.embed_tokens.weight.device
        with torch.no_grad():
            hs = backbone(input_ids=input_ids.to(dev), attention_mask=attn.to(dev), output_hidden_states=True, use_cache=False).hidden_states

        for li, layer in enumerate(layers):
            h = hs[layer]
            for i, meta in enumerate(metas):
                row = start + i
                for p in cfg.positions:
                    idx = meta[p]
                    if idx is None:
                        continue
                    v = h[i, idx[0] : idx[1]].float().mean(0) if isinstance(idx, tuple) else h[i, idx]
                    mm[p][row, li] = v.to(torch.float16).cpu().numpy()
                    valid[p][row] = True

    for p in cfg.positions:
        mm[p].flush()
    index = pd.DataFrame({"row_id": [r["row_id"] for r in rows]})
    for p in cfg.positions:
        index[f"valid_{p}"] = valid[p]
    index.to_csv(acts_dir / "index.csv", index=False)
    pd.Series(layers, name="layer").to_csv(acts_dir / "layers.csv", index=False)
    print(f"Saved activations for {len(rows)} rows x {len(layers)} layers to {acts_dir}")


if __name__ == "__main__":
    main()
