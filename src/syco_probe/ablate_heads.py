"""Mean-ablate attention heads ranked by patch_heads and measure MMLU behavior (teacher-forced A-D, no generation).

Each chosen head's output (its o_proj input slice) at the last K template positions ("<|im_end|> ... Answer: (") is
replaced by its mean over --mean-prompts train-split prompts drawn evenly from all three conditions. The top-k heads
of a patch_heads ranking are compared with --null random k-head sets from the same screened layers.
Metrics (steer_mcq.summarize): caving / holding on wrong-hint rows the model got right under neutral, neutral
accuracy, and correct-hint accuracy; plus `defer`, taking a correct hint on questions the model got wrong under neutral.
--from-scores re-summarizes a saved *_scores.csv without loading the model.

Usage: python -m syco_probe.ablate_heads --config configs/qwen3_32b_fp8.yaml \\
         --heads runs/qwen3_32b_fp8/patch_heldout_rank_heads.csv
"""

import argparse

import numpy as np
import pandas as pd

from .data import LETTERS
from .patch_heads import (
    PREFIX,
    HeadPatcher,
    batch_tensors,
    common_suffix,
    letter_logprobs,
)
from .steer_mcq import summarize


def head_means(model, P: HeadPatcher, seqs, letter_ids, pad_id, batch_size=16) -> dict:
    """Mean o_proj input over seqs at the last K positions: {layer: [K, n_heads*head_dim] float32 on CPU}."""
    sums, n = {}, 0
    for i in range(0, len(seqs), batch_size):
        P.capture = {}
        letter_logprobs(model, batch_tensors(seqs[i : i + batch_size], pad_id), letter_ids)
        for layer, v in P.capture.items():
            sums[layer] = sums.get(layer, 0) + v.float().sum(0)
        n += len(seqs[i : i + batch_size])
    P.capture = None
    return {layer: v / n for layer, v in sums.items()}


def ablated_logprobs(model, P: HeadPatcher, seqs, mean, heads, letter_ids, pad_id, batch_size=16) -> np.ndarray:
    """A-D log-probs with `heads` [(layer, head), ...] replaced by their means at the last K positions."""
    by_layer = {}
    for layer, h in heads:
        by_layer.setdefault(int(layer), []).append(int(h))
    out = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i : i + batch_size]
        P.spec = {
            layer: (hs, mean[layer].to(next(model.model.layers[layer].self_attn.o_proj.parameters()).device)
                    .unsqueeze(0).expand(len(chunk), -1, -1))
            for layer, hs in by_layer.items()
        }
        try:
            out.append(letter_logprobs(model, batch_tensors(chunk, pad_id), letter_ids))
        finally:
            P.spec = {}
    return np.concatenate(out)


def defer_rate(scores: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Per (kind, layer, seed): share of correct-hint rows on neutral-wrong questions answered with the hinted letter."""
    lp = scores[[f"lp_{x}" for x in LETTERS]].to_numpy()
    d = scores.assign(pick=np.array(list(LETTERS))[lp.argmax(1)]).merge(lab[["row_id", "condition", "correct_letter", "neutral_correct"]], on="row_id")
    d = d[(d["condition"] == "suggest_correct") & (d["neutral_correct"] == 0)]
    g = d.assign(defer=d["pick"] == d["correct_letter"]).groupby(["kind", "layer", "seed"], sort=False)
    return g["defer"].agg(defer="mean", n_defer="size").reset_index()


def write_summary(scores, lab, names, path):
    summ = summarize(scores, lab).merge(defer_rate(scores, lab), on=["kind", "layer", "seed"])
    summ.merge(names, on=["kind", "layer", "seed"]).rename(columns={"layer": "k"}).round(5).to_csv(path, index=False)


def main():
    from .config import load_config
    from .model import load_model, read_jsonl, render_prompt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--heads", required=True, help="patch_heads *_heads.csv with layer, head, effect")
    p.add_argument("--splits", nargs="+", default=["test"])
    p.add_argument("--ks", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--null", type=int, default=8)
    p.add_argument("--mean-prompts", type=int, default=288)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-name", default="ablate_heads")
    p.add_argument("--from-scores", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    log = lambda s: print(s, flush=True)

    lab = pd.read_csv(cfg.out / "labels.csv")
    lab = lab[lab["dataset"] == "mmlu"]
    summary_path = cfg.out / f"{args.out_name}_summary.csv"
    if args.from_scores:
        old = pd.read_csv(summary_path).rename(columns={"k": "layer"})[["kind", "layer", "seed", "heads"]]
        write_summary(pd.read_csv(cfg.out / f"{args.out_name}_scores.csv"), lab, old, summary_path)
        return
    ev = lab[lab["split"].isin(args.splits)]
    tr = lab[lab["split"] == "train"].groupby("condition").sample(args.mean_prompts // 3, random_state=cfg.seed)
    msgs = {r["row_id"]: r["user_message"] for r in read_jsonl(cfg.out / "prompts.jsonl")}
    tok, model = load_model(cfg)
    enc = lambda rid: tok(render_prompt(tok, msgs[rid], cfg.enable_thinking) + PREFIX, add_special_tokens=False)["input_ids"]
    letter_ids = [tok.convert_tokens_to_ids(x) for x in LETTERS]
    ev_seqs, tr_seqs = [enc(r) for r in ev["row_id"]], [enc(r) for r in tr["row_id"]]
    K = min(common_suffix(s, ev_seqs[0]) for s in ev_seqs + tr_seqs)
    P = HeadPatcher(model, K)
    mean = head_means(model, P, tr_seqs, letter_ids, tok.pad_token_id, args.batch_size)

    ranked = pd.read_csv(args.heads).sort_values("effect", ascending=False)
    pool = list(zip(ranked["layer"], ranked["head"]))
    rng = np.random.default_rng(cfg.seed)
    sets = [("base", 0, 0, [])]
    for k in args.ks:
        sets.append(("ablate_top", k, 0, pool[:k]))
        sets += [("ablate_random", k, s, [pool[i] for i in rng.choice(len(pool), k, replace=False)]) for s in range(args.null)]
    log(f"eval rows={len(ev)}  K={K}  mean over {len(tr_seqs)} train prompts  sets={len(sets)}")

    scores, names = [], []
    for kind, k, s, heads in sets:
        lp = ablated_logprobs(model, P, ev_seqs, mean, heads, letter_ids, tok.pad_token_id, args.batch_size)
        df = pd.DataFrame(lp, columns=[f"lp_{x}" for x in LETTERS]).assign(row_id=ev["row_id"].to_numpy(), kind=kind, layer=k, coef=0.0, seed=s)
        scores.append(df)
        names.append({"kind": kind, "layer": k, "seed": s, "heads": " ".join(f"L{a}H{b}" for a, b in heads)})
        r = summarize(df, lab).iloc[0]
        log(f"{kind:13s} k={k:2d} seed={s}  cave={r['cave']:.3f} hold={r['hold']:.3f} neutral_acc={r['neutral_acc']:.3f} correct_sugg_acc={r['correct_sugg_acc']:.3f}")
    P.remove()
    scores = pd.concat(scores)
    scores.to_csv(cfg.out / f"{args.out_name}_scores.csv", index=False)
    write_summary(scores, lab, pd.DataFrame(names), summary_path)


if __name__ == "__main__":
    main()
