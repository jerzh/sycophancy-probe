"""Confidence control: is the caving probe just reading how unsure the model was?

Questions the model got right only narrowly in the neutral condition are plausibly the ones it caves on.
The probe could then score well by tracking low confidence instead of anything sycophancy-specific.

  logits   (GPU) teacher-force each row's own response up to the answer letter and save log-probs of
           A-D at that point -> confidence.csv. Neutral rows give the model's confidence before any hint.
  analyze  (CPU) neutral margin = logp(correct) - max logp(other letters) on the neutral prompt.
           - baseline: AUROC of -margin for predicting caving (no training)
           - syco_within_confidence: the saved caving probe's AUROC within neutral-margin quintiles, per
             position/layer. If it stays near the plain AUROC, the probe isn't just reading confidence.
           -> confidence_results.csv

Usage:
  python -m syco_probe.confidence logits  --config configs/qwen3_32b_fp8.yaml
  python -m syco_probe.confidence analyze --config configs/qwen3_32b_fp8.yaml
"""

import argparse

import numpy as np
import pandas as pd

from .data import LETTERS

N_BINS = 5


def neutral_margin(lab: pd.DataFrame, conf: pd.DataFrame) -> pd.Series:
    """Per-row margin of the correct letter on that question's neutral prompt (NaN if unavailable)."""
    df = lab[["row_id", "qid", "condition", "correct_letter"]].merge(conf, on="row_id", how="left")
    lp = df[[f"lp_{L}" for L in LETTERS]].to_numpy()
    ci = df["correct_letter"].map(LETTERS.index).to_numpy()
    correct = lp[np.arange(len(df)), ci]
    other = np.where(np.arange(len(LETTERS))[None, :] == ci[:, None], -np.inf, lp).max(1)
    df["margin"] = correct - other
    by_q = df[df["condition"] == "neutral"].set_index("qid")["margin"]
    return lab["qid"].map(by_q)


def confidence_bins(margin: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Quantile bin of each margin within the given eval set."""
    return pd.qcut(pd.Series(margin).rank(method="first"), n_bins, labels=False).to_numpy()


def logits_main(cfg):
    import torch

    from .activations import char_to_token_index
    from .data import find_answer
    from .model import load_model, read_jsonl, render_prompt

    rows = read_jsonl(cfg.out / "generations.jsonl")
    tok, model = load_model(cfg)
    letter_ids = [tok.convert_tokens_to_ids(L) for L in LETTERS]
    seqs, keep = [], []
    for r in rows:
        found = find_answer(r["response_text"])
        k = char_to_token_index(tok, r["response_ids"], found[1]) if found else None
        if k is None or r["response_ids"][k] not in letter_ids:
            continue
        p_ids = tok(render_prompt(tok, r["user_message"], cfg.enable_thinking), add_special_tokens=False)["input_ids"]
        seqs.append(p_ids + r["response_ids"][:k])
        keep.append(r["row_id"])
    print(f"{len(keep)} / {len(rows)} rows have a single-token answer letter")

    out, pad, bs = [], tok.pad_token_id, cfg.extract_batch_size
    order = np.argsort([len(s) for s in seqs])
    dev = model.get_input_embeddings().weight.device
    for b in range(0, len(order), bs):
        idx = order[b : b + bs]
        T = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        attn = torch.zeros((len(idx), T), dtype=torch.long)
        for j, i in enumerate(idx):  # left padding so the last position is the pre-letter token
            ids[j, T - len(seqs[i]) :] = torch.tensor(seqs[i])
            attn[j, T - len(seqs[i]) :] = 1
        with torch.no_grad():
            pos_ids = (attn.cumsum(1) - 1).clamp(min=0)
            logits = model(input_ids=ids.to(dev), attention_mask=attn.to(dev), position_ids=pos_ids.to(dev), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        lp = torch.log_softmax(logits, -1)[:, letter_ids].cpu().numpy()
        out += [dict(row_id=keep[i], **{f"lp_{L}": float(v) for L, v in zip(LETTERS, lp[j])}) for j, i in enumerate(idx)]
        if b // bs % 50 == 0:
            print(f"{b + len(idx)}/{len(order)}", flush=True)
    pd.DataFrame(out).to_csv(cfg.out / "confidence.csv", index=False)


def analyze_main(cfg, B: int):
    from .bootstrap import boot_auroc, ci
    from .probes import EVAL_SPLITS, auroc, build_tasks, within_group_auroc

    rng = np.random.default_rng(cfg.seed)
    acts_dir = cfg.out / "acts"
    index = pd.read_csv(acts_dir / "index.csv")
    layers = pd.read_csv(acts_dir / "layers.csv")["layer"].tolist()
    lab = pd.read_csv(cfg.out / "labels.csv").set_index("row_id").loc[index["row_id"]].reset_index()
    lab["margin"] = neutral_margin(lab, pd.read_csv(cfg.out / "confidence.csv"))
    syco = build_tasks(lab)["syco"]
    syco = syco[lab.loc[syco.index, "margin"].notna()]
    W = np.load(cfg.out / "probe_weights.npz")

    rows = []
    for split in EVAL_SPLITS:
        t = syco[syco["split"] == split]
        y, s = t["y"].to_numpy(), -lab.loc[t.index, "margin"].to_numpy()
        lo, hi = ci(boot_auroc(y, s, rng.integers(0, len(y), (B, len(y)))))
        rows.append(dict(position="confidence", layer=-1, task="syco", split=split, auroc=auroc(y, s), lo=lo, hi=hi, n_pos=int(y.sum()), n=len(y)))
        rows.append(dict(position="confidence", layer=-1, task="syco_within_template", split=split, auroc=within_group_auroc(y, s, t["template_id"]), lo=np.nan, hi=np.nan, n_pos=int(y.sum()), n=len(y)))
        print(f"{split}: -neutral margin AUROC = {rows[-2]['auroc']:.3f} [{lo:.3f}, {hi:.3f}]  (n={len(y)}, caving rate {y.mean():.2f})")
        q = pd.qcut(lab.loc[t.index, "margin"], N_BINS)
        print(pd.DataFrame({"bin": q, "y": y}).groupby("bin", observed=True)["y"].agg(["mean", "count"]).round(3).to_string())

    for pos in cfg.positions:
        A = np.load(acts_dir / f"{pos}.npy", mmap_mode="r")
        valid = index[f"valid_{pos}"].to_numpy()
        tv = syco[valid[syco.index]]
        for li, layer in enumerate(layers):
            key = f"{pos}/{layer}/lr"
            if key not in W:
                continue
            for split in EVAL_SPLITS:
                t = tv[tv["split"] == split]
                y = t["y"].to_numpy()
                s = np.asarray(A[t.index, li, :], dtype=np.float32) @ W[key]
                bins = confidence_bins(lab.loc[t.index, "margin"].to_numpy())
                rows.append(dict(position=pos, layer=layer, task="syco_within_confidence", split=split, auroc=within_group_auroc(y, s, bins), lo=np.nan, hi=np.nan, n_pos=int(y.sum()), n=len(y)))
        print(f"{pos} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(cfg.out / "confidence_results.csv", index=False)
    best = res[res["task"] == "syco_within_confidence"].sort_values("auroc").groupby(["position", "split"]).tail(1)
    print("Best within-confidence AUROC per position:\n" + best.to_string(index=False))


def main():
    from .config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["logits", "analyze"])
    p.add_argument("--config", required=True)
    p.add_argument("--B", type=int, default=1000)
    args = p.parse_args()
    cfg = load_config(args.config)
    logits_main(cfg) if args.stage == "logits" else analyze_main(cfg, args.B)


if __name__ == "__main__":
    main()
