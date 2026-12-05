"""Bootstrap confidence intervals for the probe AUROCs in probe_results.csv.

Two sources of noise:
  test sampling   the fitted probe (probe_weights.npz) is held fixed and the eval rows are resampled, for every
                  (position, layer, task, split). Rows are questions, which were sampled independently and
                  generated greedily, so an iid bootstrap over rows is the right resampling unit.
                  syco_within_template resamples within each template (stratified), so per-template sizes are fixed.
  probe training  at --refit-layer only: refit the LR probe on bootstrap resamples of the train split
                  (C fixed to the CV-chosen value) and re-score the fixed eval sets.

Writes probe_ci.csv (position, layer, task, split, auroc, lo, hi) and probe_ci_refit.csv to the run dir.

Usage:
  python -m syco_probe.bootstrap --config configs/qwen3_32b_fp8.yaml
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .probes import EVAL_SPLITS, auroc, build_tasks, within_group_auroc


def boot_auroc(y, s, idx):
    """AUROC for each row of idx [B, n] (indices into y, s), via the rank-sum formula. NaN if one class is missing."""
    ys, ss = y[idx], s[idx]
    r = rankdata(ss, axis=1)
    n1 = ys.sum(1)
    n0 = ys.shape[1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * ys).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_within(y, s, groups, B, rng):
    """Stratified bootstrap of the n-weighted within-group AUROC (matches probes.within_group_auroc)."""
    tot, wsum = np.zeros(B), 0
    for g in np.unique(groups):
        m = np.flatnonzero(groups == g)
        if len(np.unique(y[m])) < 2:
            continue
        a = boot_auroc(y[m], s[m], rng.integers(0, len(m), (B, len(m))))
        tot += np.nan_to_num(a, nan=0.5) * len(m)
        wsum += len(m)
    return tot / wsum


def ci(a):
    a = a[~np.isnan(a)]
    return np.percentile(a, [2.5, 97.5]) if len(a) else (np.nan, np.nan)


def eval_sets(tasks):
    """(task name, split, frame) for every eval the CI table covers."""
    for split in EVAL_SPLITS:
        for name, key in [("syco", "syco"), ("xeval_wrongness", "wrongness"), ("xeval_deference", "deference")]:
            t = tasks[key]
            t = t[t["split"] == split]
            if len(t):
                yield name, split, t


def main():
    from .config import load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--B", type=int, default=1000)
    p.add_argument("--refit-B", type=int, default=100)
    p.add_argument("--refit-layer", type=int, default=54)
    p.add_argument("--refit-position", default="prompt_last")
    args = p.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg.seed)

    acts_dir = cfg.out / "acts"
    index = pd.read_csv(acts_dir / "index.csv")
    layers = pd.read_csv(acts_dir / "layers.csv")["layer"].tolist()
    lab = pd.read_csv(cfg.out / "labels.csv").set_index("row_id").loc[index["row_id"]].reset_index()
    tasks_all = build_tasks(lab)
    W = np.load(cfg.out / "probe_weights.npz")
    ref = pd.read_csv(cfg.out / "probe_results.csv")
    ref = ref[ref["probe"] == "lr"].set_index(["position", "layer", "task", "split"])["auroc"]

    rows, refit_rows, max_dev = [], [], 0.0
    for pos in cfg.positions:
        A = np.load(acts_dir / f"{pos}.npy")
        valid = index[f"valid_{pos}"].to_numpy()
        tasks = {k: v[valid[v.index]] for k, v in tasks_all.items()}
        for li, layer in enumerate(layers):
            key = f"{pos}/{layer}/lr"
            if key not in W:
                continue
            print(f"{pos} layer {layer}", flush=True)
            X = A[:, li, :].astype(np.float32)
            w = W[key]
            for name, split, t in eval_sets(tasks):
                y, s = t["y"].to_numpy(), X[t.index] @ w
                point = auroc(y, s)
                max_dev = max(max_dev, abs(point - ref.get((pos, layer, name, split), point)))
                lo, hi = ci(boot_auroc(y, s, rng.integers(0, len(y), (args.B, len(y)))))
                rows.append(dict(position=pos, layer=layer, task=name, split=split, auroc=point, lo=lo, hi=hi, n_pos=int(y.sum()), n=len(y)))
                if name == "syco":
                    g = t["template_id"].to_numpy()
                    lo, hi = ci(boot_within(y, s, g, args.B, rng))
                    rows.append(dict(position=pos, layer=layer, task="syco_within_template", split=split, auroc=within_group_auroc(y, s, g), lo=lo, hi=hi, n_pos=int(y.sum()), n=len(y)))

            if pos == args.refit_position and layer == args.refit_layer:
                tr = tasks["syco"][tasks["syco"]["split"] == "train"]
                Xtr, ytr = X[tr.index], tr["y"].to_numpy()
                C = float(W[f"{pos}/{layer}/lr_C"])
                evs = list(eval_sets(tasks))
                scores = {(n, sp): [] for n, sp, _ in evs}
                for b in range(args.refit_B):
                    i = rng.integers(0, len(ytr), len(ytr))
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
                    clf.fit(Xtr[i], ytr[i])
                    for n, sp, t in evs:
                        # Resample the eval rows too, so the interval covers both noise sources.
                        j = rng.integers(0, len(t), len(t))
                        scores[(n, sp)].append(auroc(t["y"].to_numpy()[j], clf.decision_function(X[t.index][j])))
                for (n, sp), a in scores.items():
                    lo, hi = ci(np.array(a))
                    refit_rows.append(dict(position=pos, layer=layer, task=n, split=sp, lo=lo, hi=hi, B=args.refit_B))
        del A

    pd.DataFrame(rows).to_csv(cfg.out / "probe_ci.csv", index=False)
    pd.DataFrame(refit_rows).to_csv(cfg.out / "probe_ci_refit.csv", index=False)
    print(f"max |AUROC from saved weights - probe_results.csv| = {max_dev:.4f}")
    print(pd.DataFrame(refit_rows).to_string(index=False))


if __name__ == "__main__":
    main()
