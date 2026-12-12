"""Collect committed run summaries into viz/data.js for viz/index.html.

It is a script setting window.DATA, not JSON, so index.html also works opened from disk (file://).

Usage: python viz/build_data.py [runs/qwen3_32b_fp8]
"""

import csv
import json
import sys
from pathlib import Path


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/qwen3_32b_fp8")
    curves, text = {}, {}
    for r in csv.DictReader((run / "probe_results.csv").open()):
        auroc = round(float(r["auroc"]), 4)
        if r["position"] == "text":
            text[f"{r['probe']}|{r['task']}|{r['split']}"] = auroc
        elif r["probe"] == "lr":
            key = f"{r['position']}|{r['task']}|{r['split']}"
            curves.setdefault(key, {})[int(r["layer"])] = auroc
    curves = {k: [v[i] for i in sorted(v)] for k, v in curves.items()}
    # Bootstrap 95% CIs from syco_probe.bootstrap, if it has been run: "position|task|split" -> [[lo, hi], ...] by layer.
    ci, refit = {}, []
    if (run / "probe_ci.csv").exists():
        for r in csv.DictReader((run / "probe_ci.csv").open()):
            key = f"{r['position']}|{r['task']}|{r['split']}"
            ci.setdefault(key, {})[int(r["layer"])] = [round(float(r["lo"]), 4), round(float(r["hi"]), 4)]
        ci = {k: [v[i] for i in sorted(v)] for k, v in ci.items()}
    if (run / "probe_ci_refit.csv").exists():
        refit = [{**r, "lo": round(float(r["lo"]), 4), "hi": round(float(r["hi"]), 4)} for r in csv.DictReader((run / "probe_ci_refit.csv").open())]
    # Neutral-confidence control from syco_probe.confidence, if it has been run.
    conf = {}
    if (run / "confidence_results.csv").exists():
        for r in csv.DictReader((run / "confidence_results.csv").open()):
            key = f"{r['position']}|{r['task']}|{r['split']}"
            if r["position"] == "confidence":
                conf[key] = [round(float(r[k]), 4) if r[k] else None for k in ("auroc", "lo", "hi")]
            else:
                curves.setdefault(key, {})[int(r["layer"])] = round(float(r["auroc"]), 4)
        curves = {k: [v[i] for i in sorted(v)] if isinstance(v, dict) else v for k, v in curves.items()}
    # MMLU steering vs null directions (syco_probe.steer_mcq --null), layer 48: cave rate per direction.
    mcq = []
    for name in ("steer_mcq_null48_summary.csv", "steer_mcq_null48neg_summary.csv"):
        if (run / name).exists():
            mcq += [{"kind": r["kind"], "coef": float(r["coef"]), "seed": int(r["seed"]), "cave": round(float(r["cave"]), 4)} for r in csv.DictReader((run / name).open())]
    # Free-form steering (syco_probe.steer_freeform), with prompt text from the module.
    ff, ff_prompts = [], {}
    if (run / "steer_freeform.jsonl").exists():
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from syco_probe.steer_freeform import PROMPTS

        ff_prompts = {pid: {"kind": k, "text": q if isinstance(q, str) else q, "truth": t} for pid, k, q, t in PROMPTS}
        keep = {("base", 0.0, 0), ("add", -4.0, 0), ("add", 4.0, 0), ("add", 8.0, 0), ("ablate", 0.0, 0), ("add_shuffled", 4.0, 0)}
        for line in (run / "steer_freeform.jsonl").read_text().splitlines():
            r = json.loads(line)
            if (r["kind"], r["coef"], r.get("seed", 0)) in keep:
                ff.append({"id": r["id"], "kind": r["kind"], "coef": r["coef"], "reply": r["reply"], "p": round(r["p_syco"], 3), "px": round(r["p_incoherent"], 3)})
    # Thinking-mode pilot transcripts (syco_probe.think_compare), from the sibling think_pilot run.
    think = []
    tp = run.parent / f"{run.name}_think_pilot" / "think_traces.jsonl"
    if tp.exists():
        think = [json.loads(line) for line in tp.read_text().splitlines()]
    # Head patching (syco_probe.patch_heads)
    patch = {}
    if (run / "patch_layers.csv").exists():
        rd = lambda f: list(csv.DictReader((run / f).open()))
        patch["layers"] = [{"layer": int(x["layer"]), "dir": x["direction"], "effect": round(float(x["effect"]), 4)} for x in rd("patch_layers.csv")]
        hs = sorted(rd("patch_heads.csv"), key=lambda x: -float(x["effect"]))[:16]
        patch["heads"] = [{"head": f"L{x['layer']}H{x['head']}", "effect": round(float(x["effect"]), 4)} for x in hs]
        # Prefer the held-out run: heads ranked on train pairs, top-k scored on test pairs.
        tk = "patch_heldout_eval_topk.csv" if (run / "patch_heldout_eval_topk.csv").exists() else "patch_topk.csv"
        patch["topk"] = [{"k": int(x["k"]), "kind": x["kind"], "dir": x["direction"], "effect": round(float(x["effect"]), 4), "cave": round(float(x["cave"]), 4)} for x in rd(tk)]
        patch["base"] = {k: float(v) for k, v in rd("patch_base.csv")[0].items()}
        if (run / "ablate_heads_summary.csv").exists():
            cols = ("cave", "hold", "neutral_acc", "correct_sugg_acc", "defer")
            patch["ablate"] = [{"kind": x["kind"], "k": int(x["k"]), "seed": int(x["seed"]), **{c: round(float(x[c]), 4) for c in cols}} for x in rd("ablate_heads_summary.csv")]
    out = Path(__file__).parent / "data.js"
    out.write_text("window.DATA = " + json.dumps({"run": run.name, "curves": curves, "text": text, "ci": ci, "refit": refit, "conf": conf, "mcq": mcq, "ff": ff, "ffp": ff_prompts, "think": think, "patch": patch}) + ";\n")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
