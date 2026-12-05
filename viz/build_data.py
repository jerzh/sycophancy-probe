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
    steer = [json.loads(line) for line in (run / "steer_rollouts.jsonl").read_text().splitlines()]
    out = Path(__file__).parent / "data.js"
    out.write_text("window.DATA = " + json.dumps({"run": run.name, "curves": curves, "text": text, "ci": ci, "refit": refit, "conf": conf, "steer": steer}) + ";\n")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
