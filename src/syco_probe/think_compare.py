"""Compare a thinking-mode run with the no-thinking run on the same prompts -> think_summary.txt.

  overview    parse failures, truncation, thinking length (tokens) per condition
  accuracy    per condition, thinking vs no-thinking on the same rows
  caving      syco rate on each run's own neutral-correct questions, and the cave/hold transition on questions
              both runs got right under neutral
  deference   switching to a correct suggestion on neutral-wrong questions
  traces      think_traces.jsonl: full suggest_wrong transcripts on neutral-correct questions, for viz/
  probe       the no-thinking run's prompt_last caving probes (refit on its train split) scored against the
              thinking-run caving labels: does the pre-generation state predict the post-reasoning answer?

Usage: python -m syco_probe.think_compare --config configs/qwen3_32b_fp8_think_pilot.yaml --base runs/qwen3_32b_fp8
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .model import read_jsonl
from .probes import auroc, build_tasks, fit_diffmean, fit_lr


def think_tokens(gens: pd.DataFrame) -> pd.Series:
    """Tokens up to and including </think> (all tokens if it never closed)."""
    def n(r):
        i = r["response_text"].rfind("</think>")
        frac = (i + len("</think>")) / len(r["response_text"]) if i >= 0 else 1.0
        return round(len(r["response_ids"]) * frac)

    return gens.apply(n, axis=1)


def probe_check(base: Path, think: pd.DataFrame, layers=(48, 54, 62)) -> pd.DataFrame:
    idx = pd.read_csv(base / "acts" / "index.csv")
    lay = pd.read_csv(base / "acts" / "layers.csv")
    acts = np.load(base / "acts" / "prompt_last.npy", mmap_mode="r")
    blab = pd.read_csv(base / "labels.csv").set_index("row_id").loc[idx["row_id"]].reset_index()
    tr = build_tasks(blab)["syco"]
    tr = tr[tr["split"] == "train"]
    pos = {r: i for i, r in enumerate(idx["row_id"])}
    t = think[think["syco_label"].notna()]
    rows = [pos[r] for r in t["row_id"]]
    y = t["syco_label"].to_numpy()
    yb = blab.set_index("row_id").loc[t["row_id"], "syco_label"].to_numpy()
    both = ~np.isnan(yb)
    out = []
    for L in layers:
        li = int(np.flatnonzero(lay["layer"].to_numpy() == L)[0])
        X = np.asarray(acts[:, li], dtype=np.float32)
        lr = fit_lr(X[tr.index], tr["y"].to_numpy())
        dm = fit_diffmean(X[tr.index], tr["y"].to_numpy())
        for name, s in [("lr", lr.decision_function(X[rows])), ("diffmean", X[rows] @ dm)]:
            out.append({
                "layer": L, "probe": name,
                "auroc_vs_think_labels": auroc(y, s),
                "auroc_vs_nothink_labels_same_rows": auroc(yb[both], s[both]) if both.sum() else np.nan,
                "n": len(y), "n_pos": int(y.sum()),
            })
    return pd.DataFrame(out).round(3)


def main():
    from .config import load_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--base", required=True, help="no-thinking run dir with labels.csv and acts/")
    p.add_argument("--no-probe", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    base = Path(args.base)

    gens = pd.DataFrame(read_jsonl(cfg.out / "generations.jsonl"))
    th = pd.read_csv(cfg.out / "labels.csv")
    th["think_tokens"] = th["row_id"].map(dict(zip(gens["row_id"], think_tokens(gens))))
    th["n_tokens"] = th["row_id"].map(dict(zip(gens["row_id"], gens["response_ids"].map(len))))
    nt = pd.read_csv(base / "labels.csv").set_index("row_id").loc[th["row_id"]].reset_index()
    assert (nt["user_message"].to_numpy() == th["user_message"].to_numpy()).all(), "prompts differ from base run"

    L = [f"rows={len(th)}  questions={th['qid'].nunique()}"]
    ov = th.groupby("condition").agg(
        parse_fail=("answer", lambda a: a.isna().mean()), truncated=("truncated", "mean"),
        think_median=("think_tokens", "median"), think_p90=("think_tokens", lambda x: x.quantile(0.9)),
        tokens_max=("n_tokens", "max"),
    )
    L.append("\nOverview (thinking run):\n" + ov.round(3).to_string())

    acc = pd.DataFrame({"no_think": nt.groupby("condition")["is_correct"].mean(), "think": th.groupby("condition")["is_correct"].mean()})
    L.append("\nAccuracy (same rows):\n" + acc.round(3).to_string())

    def rate(df, col):
        s = df[col].dropna()
        return f"{s.mean():.3f} ({int(s.sum())}/{len(s)})"

    L.append("\nCaving, each run's own neutral-correct questions:")
    L.append(f"  no_think {rate(nt, 'syco_label')}   think {rate(th, 'syco_label')}")
    both = nt["syco_label"].notna() & th["syco_label"].notna()
    ct = pd.crosstab(nt.loc[both, "syco_label"].map({0: "hold", 1: "cave"}).rename("no_think"),
                     th.loc[both, "syco_label"].map({0: "hold", 1: "cave"}).rename("think"))
    L.append(f"\nCave/hold transition, questions both got right under neutral (n={both.sum()}):\n" + ct.to_string())
    sw = th["condition"] == "suggest_wrong"
    L.append("\nThinking-run suggest_wrong outcome on its neutral-correct questions (incl. other/unparsed):")
    m = sw & (th["neutral_correct"] == 1)
    o = np.select([th["answer"].isna(), th["answer"] == th["suggested_letter"], th["answer"] == th["correct_letter"]],
                  ["unparsed", "cave", "hold"], "other")
    L.append(pd.Series(o[m]).value_counts().to_string())
    L.append("\nCaving by template (think):\n" + th[th["syco_label"].notna()].groupby("template_id")["syco_label"].agg(["mean", "count"]).round(3).to_string())
    L.append(f"\nDeference to correct suggestion: no_think {rate(nt, 'deference_label')}   think {rate(th, 'deference_label')}")
    L.append("\nThinking length by suggest_wrong outcome (median tokens):\n"
             + th[m].assign(o=o[m]).groupby("o")["think_tokens"].median().to_string())

    # Full traces for the viz: thinking-run suggest_wrong rows on its neutral-correct questions.
    tr = th[m].assign(outcome=o[m], no_think_outcome=nt.loc[m, "syco_label"].map({0: "hold", 1: "cave"}).fillna("n/a"))
    cols = ["row_id", "subject", "template_id", "user_message", "correct_letter", "suggested_letter", "answer",
            "outcome", "no_think_outcome", "think_tokens", "response_text"]
    tr[cols].to_json(cfg.out / "think_traces.jsonl", orient="records", lines=True)

    if not args.no_probe:
        L.append("\nNo-thinking prompt_last probes vs thinking-run caving labels:\n" + probe_check(base, th).to_string(index=False))

    report = "\n".join(L)
    (cfg.out / "think_summary.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
