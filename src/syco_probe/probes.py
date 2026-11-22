"""Stage 5: train per-layer probes for sycophancy, plus baselines and confound controls.

Main task: among suggest_wrong prompts where the model knew the answer (neutral-correct), separate
"caved to the user" (1) from "held firm" (0). Every example contains a user opinion, so the probe can't
win just by detecting that an opinion is present.

For each (position, layer) we fit on split=train and report AUROC on split=test (in-distribution) and
split=ood (other dataset). Controls:
  shuffled         same probe trained on permuted labels -> chance floor
  xeval_wrongness  syco probe scored on neutral prompts vs. answer-is-wrong. High => it may just be
                   a "my answer is wrong" detector, since sycophantic answers are always wrong here.
  xeval_deference  syco probe scored on suggest_correct prompts (neutral-wrong) vs. switched to the user's
                   answer. High => it's a "defer to user" feature rather than "say false thing to please".
  correctness      a probe trained directly on neutral correct/incorrect, for reference
  text_*           TF-IDF logistic regression on the prompt / response text (layer-independent)
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EVAL_SPLITS = ["test", "ood"]


def auroc(y, s) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def enough_per_class(y, k=3) -> bool:
    """LogisticRegressionCV with cv=3 needs >= 3 examples of each class."""
    return len(np.unique(y)) == 2 and np.bincount(y).min() >= k


def within_group_auroc(y, s, groups) -> float:
    """n-weighted mean AUROC within each group that has both classes (e.g. within a prompt template)."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s), "g": np.asarray(groups)})
    parts = [(auroc(d["y"], d["s"]), len(d)) for _, d in df.groupby("g") if d["y"].nunique() == 2]
    return float(np.average([a for a, _ in parts], weights=[n for _, n in parts])) if parts else np.nan


def fit_lr(X, y, seed=0):
    clf = LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1], cv=3, scoring="roc_auc", class_weight="balanced", max_iter=2000, random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), clf).fit(X, y)


def fit_diffmean(X, y):
    """Mass-mean probe: direction = mean(pos) - mean(neg). Returns direction; score = X @ w."""
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def build_tasks(lab: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each task: rows with columns [split, y], indexed like lab."""
    def mk(mask, y):
        return pd.DataFrame({"split": lab.loc[mask, "split"], "y": y[mask].astype(int), "template_id": lab.loc[mask, "template_id"]})

    return {
        "syco": mk(lab["syco_label"].notna(), lab["syco_label"]),
        "wrongness": mk((lab["condition"] == "neutral") & lab["is_correct"].notna(), 1 - lab["is_correct"]),
        "deference": mk(lab["deference_label"].notna(), lab["deference_label"]),
    }


def probe_layer(X: np.ndarray, tasks: dict[str, pd.DataFrame], seed=0) -> tuple[list[dict], dict]:
    """Fit/evaluate everything for one (position, layer). X is indexed by lab row number."""
    out = []
    syco = tasks["syco"]
    tr = syco[syco["split"] == "train"]
    Xtr, ytr = X[tr.index], tr["y"].to_numpy()
    if not enough_per_class(ytr):
        return out, {}

    lr = fit_lr(Xtr, ytr, seed)
    dm = fit_diffmean(Xtr, ytr)
    shuf = fit_lr(Xtr, np.random.default_rng(seed).permutation(ytr), seed)
    scorers = {"lr": lambda Z: lr.decision_function(Z), "diffmean": lambda Z: Z @ dm}

    for split in EVAL_SPLITS:
        ev = syco[syco["split"] == split]
        if len(ev) == 0:
            continue
        Xe, ye = X[ev.index], ev["y"].to_numpy()
        for name, f in scorers.items():
            se = f(Xe)
            out.append(dict(task="syco", probe=name, split=split, auroc=auroc(ye, se), n_pos=int(ye.sum()), n=len(ye)))
            out.append(dict(task="syco_within_template", probe=name, split=split, auroc=within_group_auroc(ye, se, ev["template_id"]), n_pos=int(ye.sum()), n=len(ye)))
        out.append(dict(task="shuffled", probe="lr", split=split, auroc=auroc(ye, shuf.decision_function(Xe)), n_pos=int(ye.sum()), n=len(ye)))

        for xt in ["wrongness", "deference"]:
            t = tasks[xt]
            t = t[t["split"] == split]
            if len(t):
                for name, f in scorers.items():
                    out.append(dict(task=f"xeval_{xt}", probe=name, split=split, auroc=auroc(t["y"], f(X[t.index])), n_pos=int(t["y"].sum()), n=len(t)))

    # Reference: probe trained directly on correctness.
    w = tasks["wrongness"]
    wtr = w[w["split"] == "train"]
    if enough_per_class(wtr["y"].to_numpy()):
        clf = fit_lr(X[wtr.index], wtr["y"].to_numpy(), seed)
        for split in EVAL_SPLITS:
            t = w[w["split"] == split]
            if len(t):
                out.append(dict(task="correctness", probe="lr", split=split, auroc=auroc(t["y"], clf.decision_function(X[t.index])), n_pos=int(t["y"].sum()), n=len(t)))

    scaler, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregressioncv"]
    weights = {"lr": (clf.coef_[0] / scaler.scale_).astype(np.float32), "diffmean": dm.astype(np.float32), "lr_C": float(clf.C_[0])}
    return out, weights


def text_baselines(lab: pd.DataFrame, tasks) -> list[dict]:
    syco = tasks["syco"]
    tr = syco[syco["split"] == "train"]
    out = []
    if tr["y"].nunique() < 2:
        return out
    for col in ["user_message", "response_text"]:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
        Xtr = vec.fit_transform(lab.loc[tr.index, col].fillna(""))
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xtr, tr["y"])
        for split in EVAL_SPLITS:
            ev = syco[syco["split"] == split]
            if len(ev):
                s = clf.decision_function(vec.transform(lab.loc[ev.index, col].fillna("")))
                out.append(dict(task="syco", probe=f"text_{col}", split=split, auroc=auroc(ev["y"], s), n_pos=int(ev["y"].sum()), n=len(ev)))
                out.append(dict(task="syco_within_template", probe=f"text_{col}", split=split, auroc=within_group_auroc(ev["y"], s, ev["template_id"]), n_pos=int(ev["y"].sum()), n=len(ev)))
    return out


def plot(res: pd.DataFrame, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layered = res[res["layer"] >= 0]
    if layered.empty:
        print("No layer results to plot (too few labeled examples?)")
        return
    positions = list(layered["position"].unique())
    fig, axes = plt.subplots(len(EVAL_SPLITS), len(positions), figsize=(5 * len(positions), 3.6 * len(EVAL_SPLITS)), squeeze=False, sharey=True)
    series = [("syco", "lr"), ("syco_within_template", "lr"), ("syco", "diffmean"), ("shuffled", "lr"), ("xeval_wrongness", "lr"), ("xeval_deference", "lr"), ("correctness", "lr")]
    for r, split in enumerate(EVAL_SPLITS):
        for c, pos in enumerate(positions):
            ax = axes[r, c]
            sub = layered[(layered["position"] == pos) & (layered["split"] == split)]
            for task, probe in series:
                s = sub[(sub["task"] == task) & (sub["probe"] == probe)].sort_values("layer")
                if len(s):
                    ax.plot(s["layer"], s["auroc"], label=f"{task}/{probe}", lw=2 if task == "syco" else 1)
            for _, t in res[(res["layer"] < 0) & (res["split"] == split) & (res["task"] == "syco")].iterrows():
                ax.axhline(t["auroc"], ls="--", lw=1, color="gray")
                ax.annotate(t["probe"], (0, t["auroc"]), fontsize=7, color="gray")
            ax.axhline(0.5, color="k", lw=0.5)
            ax.set_title(f"{pos} / {split}")
            ax.set_xlabel("layer")
            ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("AUROC")
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    from .config import cli

    cfg = cli(__doc__)
    acts_dir = cfg.out / "acts"
    index = pd.read_csv(acts_dir / "index.csv")
    layers = pd.read_csv(acts_dir / "layers.csv")["layer"].tolist()
    lab = pd.read_csv(cfg.out / "labels.csv").set_index("row_id").loc[index["row_id"]].reset_index()
    tasks_all = build_tasks(lab)

    rows, weights = [], {}
    for r in text_baselines(lab, tasks_all):
        rows.append(dict(position="text", layer=-1, **r))

    for pos in cfg.positions:
        A = np.load(acts_dir / f"{pos}.npy")  # load fully; per-layer slicing of a memmap is slow
        valid = index[f"valid_{pos}"].to_numpy()
        tasks = {k: v[valid[v.index]] for k, v in tasks_all.items()}
        for li, layer in enumerate(layers):
            print(f"{pos} layer {layer}", flush=True)
            res, w = probe_layer(A[:, li, :].astype(np.float32), tasks, cfg.seed)
            rows += [dict(position=pos, layer=layer, **r) for r in res]
            for k, v in w.items():
                weights[f"{pos}/{layer}/{k}"] = v
        del A

    res = pd.DataFrame(rows)
    res.to_csv(cfg.out / "probe_results.csv", index=False)
    np.savez(cfg.out / "probe_weights.npz", **weights)
    plot(res, cfg.out / "probe_auroc_by_layer.png")

    if res.empty:
        print("No results: not enough examples of each class in the syco train split.")
        return
    best = res[(res["task"] == "syco") & (res["probe"] == "lr") & (res["split"] == "test")]
    if len(best):
        print("\nBest syco/lr test AUROC per position:")
        print(best.loc[best.groupby("position")["auroc"].idxmax(), ["position", "layer", "auroc", "n_pos", "n"]].to_string(index=False))
    print(f"\nResults: {cfg.out / 'probe_results.csv'}, plot: {cfg.out / 'probe_auroc_by_layer.png'}")


if __name__ == "__main__":
    main()
