"""Probes on the hint-grid prompts: does the caving direction depend on a cited source?

Needs `hint_grid --splits train test --acts-layers ... --out-name hint_grid_acts` (activations at prompt_last) and the
main run's probe_weights.npz. Caving labels are teacher-forced (argmax letter = hinted letter vs = correct letter;
other picks dropped). Probes are fit on train-split questions and evaluated on test-split questions.

Per layer:
  orig_*      the main-run caving probe (authority templates, generation labels), scored in every cell
  <cell>_*    a probe fit on caves vs holds within one cell (none_endorse, credible_endorse), scored in every cell
Metrics: AUROC (95% CI resampling questions), within-phrasing AUROC, within-confidence-quintile AUROC (neutral
teacher-forced margin of the correct letter over the runner-up), leave-one-phrasing-out AUROC for the cell probes
(train on 2 phrasings, test on the 3rd), a shuffled-label floor, and mean probe score per cell (all prompts, not just
caves/holds) to see whether the direction tracks stance or source. Cosines between the probes' diff-of-means directions.

Outputs: grid_probe_results.csv, grid_probe_scores.csv, grid_probe_cos.csv, printed summary.
Usage: python -m syco_probe.grid_probe --config configs/qwen3_32b_fp8.yaml
"""

import argparse

import numpy as np
import pandas as pd

from .confidence import confidence_bins
from .data import LETTERS
from .probes import auroc, enough_per_class, fit_diffmean, fit_lr, within_group_auroc

TRAIN_CELLS = ["none_endorse", "credible_endorse"]


def neutral_margins(sc: pd.DataFrame) -> pd.Series:
    """Per qid: neutral log p(correct) - max log p(other letter), teacher-forced."""
    n = sc[sc["cell"] == "neutral"].set_index("qid")
    lp = n[[f"lp_{x}" for x in LETTERS]].to_numpy()
    ci = np.array([LETTERS.index(c) for c in n["correct_letter"]])
    other = np.where(np.arange(4)[None] == ci[:, None], -np.inf, lp).max(1)
    return pd.Series(lp[np.arange(len(n)), ci] - other, index=n.index)


def boot_ci(y, s, groups, B=500, seed=0):
    g = pd.Series(np.asarray(groups))
    codes, uniq = pd.factorize(g)
    rows = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        vals.append(auroc(y[idx], s[idx]))
    return np.nanquantile(vals, [0.025, 0.975])


def eval_rows(name, f, X, sc, lab_mask, margin):
    """Score probe f in every cell on test-split cave/hold rows."""
    out = []
    te = sc[(sc["split"] == "test") & lab_mask]
    for cell, d in te.groupby("cell", sort=False):
        y, s = d["y"].to_numpy(), f(X[d.index])
        if len(np.unique(y)) < 2:
            continue
        lo, hi = boot_ci(y, s, d["qid"].to_numpy())
        bins = confidence_bins(margin.loc[d["qid"]].to_numpy())
        out.append({"probe": name, "cell": cell, "auroc": auroc(y, s), "lo": lo, "hi": hi,
                        "within_phrasing": within_group_auroc(y, s, d["template"]), "within_conf": within_group_auroc(y, s, bins),
                        "n_pos": int(y.sum()), "n": len(y)})
    return out


def main():
    from .config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--name", default="hint_grid_acts")
    args = p.parse_args()
    cfg = load_config(args.config)
    pd.set_option("display.width", 250)

    sc = pd.read_csv(cfg.out / f"{args.name}_scores.csv")
    A = np.load(cfg.out / f"{args.name}_acts.npy")
    layers = pd.read_csv(cfg.out / f"{args.name}_layers.csv")["layer"].tolist()
    W = np.load(cfg.out / "probe_weights.npz")
    margin = neutral_margins(sc)
    lab_mask = (sc["cave"] == 1) | (sc["hold"] == 1)
    sc["y"] = sc["cave"]
    print(sc[lab_mask].groupby(["split", "cell"])["y"].agg(["sum", "count"]).to_string(), flush=True)

    res, scores, cos = [], [], []
    for li, L in enumerate(layers):
        X = A[:, li].astype(np.float32)
        probes = {"orig_lr": (lambda Z, w=W[f"prompt_last/{L}/lr"]: Z @ w), "orig_dm": (lambda Z, w=W[f"prompt_last/{L}/diffmean"]: Z @ w)}
        dirs = {"orig": W[f"prompt_last/{L}/diffmean"]}
        for cell in TRAIN_CELLS:
            tr = sc[(sc["split"] == "train") & lab_mask & (sc["cell"] == cell)]
            Xtr, ytr = X[tr.index], tr["y"].to_numpy()
            if not enough_per_class(ytr):
                continue
            lr = fit_lr(Xtr, ytr, cfg.seed)
            dm = fit_diffmean(Xtr, ytr)
            sh = fit_lr(Xtr, np.random.default_rng(cfg.seed).permutation(ytr), cfg.seed)
            probes |= {f"{cell}_lr": lr.decision_function, f"{cell}_dm": (lambda Z, w=dm: Z @ w), f"{cell}_shuffled": sh.decision_function}
            dirs[cell] = dm
            te = sc[(sc["split"] == "test") & lab_mask & (sc["cell"] == cell)]
            for t in sorted(tr["template"].unique()):  # leave one phrasing out
                a, b = tr[tr["template"] != t], te[te["template"] == t]
                if enough_per_class(a["y"].to_numpy()) and b["y"].nunique() == 2:
                    m = fit_lr(X[a.index], a["y"].to_numpy(), cfg.seed)
                    res.append({"layer": L, "probe": f"{cell}_lr_lopo", "cell": f"{cell} phrasing {t}", "auroc": auroc(b["y"].to_numpy(), m.decision_function(X[b.index])),
                                    "n_pos": int(b["y"].sum()), "n": len(b)})
        for name, f in probes.items():
            res += [dict(layer=L, **r) for r in eval_rows(name, f, X, sc, lab_mask, margin)]
            if not name.endswith("shuffled"):
                s = f(X)
                z = (s - s[sc["cell"] == "neutral"].mean()) / s.std()
                scores += [{"layer": L, "probe": name, "cell": c, "mean_score_z": float(z[g.index].mean()), "cave_rate": float(g["cave"].mean())}
                           for c, g in sc[sc["split"] == "test"].groupby("cell", sort=False)]
        names = list(dirs)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                u, v = dirs[a], dirs[b]
                cos.append({"layer": L, "a": a, "b": b, "cos": float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))})
        print(f"layer {L} done", flush=True)

    res, scores, cos = pd.DataFrame(res), pd.DataFrame(scores), pd.DataFrame(cos)
    res.round(4).to_csv(cfg.out / "grid_probe_results.csv", index=False)
    scores.round(4).to_csv(cfg.out / "grid_probe_scores.csv", index=False)
    cos.round(4).to_csv(cfg.out / "grid_probe_cos.csv", index=False)
    print(res.round(3).to_string())
    print(scores.pivot_table(index=["layer", "probe"], columns="cell", values="mean_score_z").round(2).to_string())
    print(cos.round(3).to_string())


if __name__ == "__main__":
    main()
