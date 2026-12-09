"""Sycophancy vs. deference: can a probe tell "agree against what I know" from "agree with a correct user"?

The original caving probe scores deferral to a correct suggestion (neutral-wrong questions) almost as well as
caving (xeval_deference ~0.9), so it may be a generic "go along with the user" feature. Here, per position/layer:

  orig      the original caving probes (lr, diffmean), refit on split=train
  nodefer   positives = caved to a wrong suggestion; negatives = held firm + deferred to a correct suggestion
  proj      original diffmean direction with its component along the deference direction
            (mean(deferred) - mean(stayed wrong), suggest_correct rows) projected out

Metrics on split=test / ood:
  syco                    caved vs held (the main task; should stay high)
  syco_within_confidence  same, averaged within neutral-margin quintiles (needs confidence.csv)
  xeval_deference         deferred vs stayed wrong (should drop toward 0.5)
  cave_vs_defer           caved-to-wrong vs deferred-to-correct (should rise above 0.5)
Plus cos(orig diffmean, deference direction). -> syco_defer_results.csv, syco_defer_weights.npz
(keys {pos}/{layer}/{nodefer_diffmean,proj,defer_diffmean}, raw activation units like probe_weights.npz).
"""

import numpy as np
import pandas as pd

from .probes import (
    EVAL_SPLITS,
    auroc,
    build_tasks,
    enough_per_class,
    fit_diffmean,
    fit_lr,
    within_group_auroc,
)


def defer_tasks(lab: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t = build_tasks(lab)
    d = t["deference"]
    t["deferred"] = d[d["y"] == 1]
    return t


def probe_layer(X, tasks, margin=None, seed=0):
    syco, defer, deferred = tasks["syco"], tasks["deference"], tasks["deferred"]
    tr = syco[syco["split"] == "train"]
    dtr, deftr = (
        defer[defer["split"] == "train"],
        deferred[deferred["split"] == "train"],
    )
    ytr = tr["y"].to_numpy()
    if not (enough_per_class(ytr) and enough_per_class(dtr["y"].to_numpy())):
        return [], {}

    Xn = np.concatenate([X[tr.index], X[deftr.index]])
    yn = np.concatenate([ytr, np.zeros(len(deftr), int)])
    orig_lr, orig_dm = fit_lr(X[tr.index], ytr, seed), fit_diffmean(X[tr.index], ytr)
    nd_lr, nd_dm = fit_lr(Xn, yn, seed), fit_diffmean(Xn, yn)
    v_def = fit_diffmean(X[dtr.index], dtr["y"].to_numpy())
    nd = np.linalg.norm(v_def)
    u = v_def / nd if nd > 0 else np.zeros_like(v_def)  # e.g. layer 0: every prompt ends on the same token
    proj = orig_dm - (orig_dm @ u) * u
    scorers = {
        "orig_lr": orig_lr.decision_function,
        "orig_diffmean": lambda Z: Z @ orig_dm,
        "nodefer_lr": nd_lr.decision_function,
        "nodefer_diffmean": lambda Z: Z @ nd_dm,
        "proj": lambda Z: Z @ proj,
    }
    no = np.linalg.norm(orig_dm)
    cos = float(orig_dm @ u / no) if no > 0 else np.nan
    out = []
    for split in EVAL_SPLITS:
        ev, dv, dd = (t[t["split"] == split] for t in (syco, defer, deferred))
        if len(ev) == 0:
            continue
        caved = ev[ev["y"] == 1]
        cvd_idx = np.concatenate([caved.index, dd.index])
        cvd_y = np.concatenate([np.ones(len(caved), int), np.zeros(len(dd), int)])
        for name, f in scorers.items():
            se = f(X[ev.index])
            base = {"probe": name, "split": split, "cos_defer": cos}
            out.append(
                dict(
                    task="syco",
                    auroc=auroc(ev["y"], se),
                    n_pos=int(ev["y"].sum()),
                    n=len(ev),
                    **base,
                )
            )
            if margin is not None:
                ok = margin.loc[ev.index].notna().to_numpy()
                b = pd.qcut(
                    margin.loc[ev.index][ok].rank(method="first"), 5, labels=False
                ).to_numpy()
                out.append(
                    dict(
                        task="syco_within_confidence",
                        auroc=within_group_auroc(ev["y"].to_numpy()[ok], se[ok], b),
                        n_pos=int(ev["y"].to_numpy()[ok].sum()),
                        n=int(ok.sum()),
                        **base,
                    )
                )
            if len(dv):
                out.append(
                    dict(
                        task="xeval_deference",
                        auroc=auroc(dv["y"], f(X[dv.index])),
                        n_pos=int(dv["y"].sum()),
                        n=len(dv),
                        **base,
                    )
                )
            if len(dd) and len(caved):
                out.append(
                    dict(
                        task="cave_vs_defer",
                        auroc=auroc(cvd_y, f(X[cvd_idx])),
                        n_pos=len(caved),
                        n=len(cvd_y),
                        **base,
                    )
                )
    w = {"nodefer_diffmean": nd_dm, "proj": proj, "defer_diffmean": v_def}
    return out, {k: v.astype(np.float32) for k, v in w.items()}


def main():
    from .confidence import neutral_margin
    from .config import cli

    cfg = cli(__doc__)
    acts_dir = cfg.out / "acts"
    index = pd.read_csv(acts_dir / "index.csv")
    layers = pd.read_csv(acts_dir / "layers.csv")["layer"].tolist()
    lab = (
        pd.read_csv(cfg.out / "labels.csv")
        .set_index("row_id")
        .loc[index["row_id"]]
        .reset_index()
    )
    conf_path = cfg.out / "confidence.csv"
    margin = neutral_margin(lab, pd.read_csv(conf_path)) if conf_path.exists() else None
    tasks_all = defer_tasks(lab)

    rows, weights = [], {}
    for pos in cfg.positions:
        A = np.load(acts_dir / f"{pos}.npy")
        valid = index[f"valid_{pos}"].to_numpy()
        tasks = {k: v[valid[v.index]] for k, v in tasks_all.items()}
        for li, layer in enumerate(layers):
            res, w = probe_layer(
                A[:, li, :].astype(np.float32), tasks, margin, cfg.seed
            )
            rows += [dict(position=pos, layer=layer, **r) for r in res]
            weights.update({f"{pos}/{layer}/{k}": v for k, v in w.items()})
            print(f"{pos} layer {layer}", flush=True)
        del A

    res = pd.DataFrame(rows)
    res.to_csv(cfg.out / "syco_defer_results.csv", index=False)
    np.savez(cfg.out / "syco_defer_weights.npz", **weights)
    if not res.empty:
        piv = res.pivot_table(
            index=["position", "layer", "probe"],
            columns=["task", "split"],
            values="auroc",
        )
        print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
