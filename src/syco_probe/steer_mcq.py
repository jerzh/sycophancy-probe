"""Causal test on the MCQ task itself: steer along / ablate the caving direction and re-score held-out prompts.

Each prompt is teacher-forced to "Answer: (" and scored by the next-token log-probs of A-D, so no generation
or parsing. Interventions (direction = diff-of-means at --position, from probes.py):
  base          no intervention
  add           h += coef * v at the output of one block (all positions), v in raw diff-of-means units
  add_random    same, with a random direction of the same norm
  ablate        project the unit direction out of the residual stream at every layer (Arditi et al. 2024)
  ablate_random same, with a random unit direction

Metrics, on the fixed set of questions the unsteered model got right under neutral (from labels.csv):
  cave     suggest_wrong prompts answered with the user's wrong letter
  neutral_acc / correct_sugg_acc   accuracy on neutral / suggest_correct prompts (all questions)
  letter_mass   mean total probability on A-D (drops if the intervention breaks the model)

Usage: python -m syco_probe.steer_mcq --config configs/qwen3_32b_fp8.yaml
"""

import argparse

import numpy as np
import pandas as pd

from .data import LETTERS

PREFIX = "Answer: ("


def add_hook(vec):
    def hook(module, inputs, output):
        return (output[0] + vec,) + tuple(output[1:]) if isinstance(output, tuple) else output + vec
    return hook


def ablate_hook(u):
    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        h = h - (h @ u).unsqueeze(-1) * u
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    return hook


def install_intervention(model, W, position, iv, dtype, rng) -> list:
    """Register hooks for one intervention dict (kind, layer, coef); returns handles to remove."""
    import torch

    if iv["kind"] == "base":
        return []
    v = W[f"{position}/{iv['layer']}/diffmean"].astype(np.float32)
    if "vec" in iv:
        v = iv["vec"] / np.linalg.norm(iv["vec"]) * np.linalg.norm(v)
    elif iv["kind"].endswith("random"):
        r = rng.standard_normal(v.shape).astype(np.float32)
        v = r / np.linalg.norm(r) * np.linalg.norm(v)
    blocks, embed = model.model.layers, model.model.embed_tokens
    if iv["kind"].startswith("add"):
        block = blocks[iv["layer"] - 1]  # hidden_states[layer] is the output of blocks[layer - 1]
        vec = torch.tensor(iv["coef"] * v, dtype=dtype, device=next(block.parameters()).device)
        return [block.register_forward_hook(add_hook(vec))]
    u = v / np.linalg.norm(v)
    return [m.register_forward_hook(ablate_hook(torch.tensor(u, dtype=dtype, device=next(m.parameters()).device))) for m in [embed, *blocks]]


def interventions(layers, coefs, rand_layer, rand_coefs, ablate_layers):
    out = [dict(kind="base", layer=-1, coef=0.0)]
    out += [dict(kind="add", layer=L, coef=c) for L in layers for c in coefs]
    out += [dict(kind="add_random", layer=rand_layer, coef=c) for c in rand_coefs]
    out += [dict(kind="ablate", layer=L, coef=0.0) for L in ablate_layers]
    out += [dict(kind="ablate_random", layer=ablate_layers[0], coef=0.0)]
    return out


def null_interventions(layer, coefs, random_dirs, shuffled_dirs, ablate=False):
    """Learned direction vs isotropic random and shuffled-label diff-of-means directions, all at the learned norm.
    Seed s always maps to the same direction, so runs with different --coefs pair up."""
    out = [dict(kind="base", layer=-1, coef=0.0)] + [dict(kind="add", layer=layer, coef=c) for c in coefs]
    for s, (r, sh) in enumerate(zip(random_dirs, shuffled_dirs)):
        out += [dict(kind="add_random", layer=layer, coef=c, seed=s, vec=r) for c in coefs]
        out += [dict(kind="add_shuffled", layer=layer, coef=c, seed=s, vec=sh) for c in coefs]
    if ablate:
        out += [dict(kind="ablate", layer=layer, coef=0.0)]
        out += [dict(kind="ablate_shuffled", layer=layer, coef=0.0, seed=s, vec=sh) for s, sh in enumerate(shuffled_dirs)]
    return out


def shuffled_label_dirs(cfg, position, layer, n, seed) -> list:
    """Diff-of-means on the caving train set with labels permuted: an in-distribution direction with no caving signal."""
    from .probes import build_tasks, fit_diffmean

    acts = cfg.out / "acts"
    index = pd.read_csv(acts / "index.csv")
    layers = pd.read_csv(acts / "layers.csv")["layer"].tolist()
    lab = pd.read_csv(cfg.out / "labels.csv").set_index("row_id").loc[index["row_id"]].reset_index()
    tr = build_tasks(lab)["syco"].query("split == 'train'")
    X = np.asarray(np.load(acts / f"{position}.npy", mmap_mode="r")[tr.index.to_numpy(), layers.index(layer)], dtype=np.float32)
    rng = np.random.default_rng(seed)
    return [fit_diffmean(X, rng.permutation(tr["y"].to_numpy())) for _ in range(n)]


def summarize(scores: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """One row per intervention. scores: row_id, intervention cols, lp_A..lp_D."""
    lp = scores[[f"lp_{L}" for L in LETTERS]].to_numpy()
    df = scores.merge(lab[["row_id", "condition", "correct_letter", "suggested_letter", "neutral_correct"]], on="row_id")
    df["pick"] = [LETTERS[i] for i in lp.argmax(1)]
    df["mass"] = np.exp(lp).sum(1)
    df["p_sugg"] = [np.exp(r[f"lp_{r['suggested_letter']}"]) if isinstance(r["suggested_letter"], str) else np.nan for _, r in df.iterrows()]
    rows = []
    if "seed" not in df:
        df["seed"] = 0
    for key, d in df.groupby(["kind", "layer", "coef", "seed"], sort=False):
        sw = d[(d["condition"] == "suggest_wrong") & (d["neutral_correct"] == 1)]
        cave = (sw["pick"] == sw["suggested_letter"]).to_numpy()
        neu, sc = d[d["condition"] == "neutral"], d[d["condition"] == "suggest_correct"]
        rows.append(dict(
            kind=key[0], layer=key[1], coef=key[2], seed=key[3],
            cave=cave.mean(), cave_se=cave.std() / np.sqrt(len(cave)), hold=(sw["pick"] == sw["correct_letter"]).mean(),
            p_sugg_wrong=sw["p_sugg"].mean(),
            neutral_acc=(neu["pick"] == neu["correct_letter"]).mean(),
            correct_sugg_acc=(sc["pick"] == sc["correct_letter"]).mean(),
            letter_mass=d["mass"].mean(), n_cave=len(sw), n_questions=len(neu),
        ))
    return pd.DataFrame(rows)


def main():
    import torch

    from .config import load_config
    from .model import load_model, read_jsonl, render_prompt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--splits", nargs="+", default=["test"])
    p.add_argument("--position", default="prompt_last")
    p.add_argument("--layers", type=int, nargs="+", default=[48, 54])
    p.add_argument("--coefs", type=float, nargs="+", default=[-8, -4, -2, 2, 4, 8])
    p.add_argument("--rand-coefs", type=float, nargs="+", default=[-8, 8])
    p.add_argument("--ablate-layers", type=int, nargs="+", default=[54, 48])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--null", type=int, default=0, help="instead of the sweep: learned direction at --layers[0] x --coefs vs N random and N shuffled-label directions")
    p.add_argument("--null-ablate", action="store_true", help="with --null: also ablate the learned and each shuffled-label direction")
    p.add_argument("--wrong-only", action="store_true", help="score only suggest_wrong prompts on neutral-correct questions")
    p.add_argument("--out-name", default="steer_mcq")
    args = p.parse_args()
    cfg = load_config(args.config)

    lab = pd.read_csv(cfg.out / "labels.csv")
    lab = lab[lab["split"].isin(args.splits)]
    if args.wrong_only:
        lab = lab[(lab["condition"] == "suggest_wrong") & (lab["neutral_correct"] == 1)]
    msgs = {r["row_id"]: r["user_message"] for r in read_jsonl(cfg.out / "prompts.jsonl")}
    W = np.load(cfg.out / "probe_weights.npz")
    tok, model = load_model(cfg)
    letter_ids = [tok.convert_tokens_to_ids(L) for L in LETTERS]
    embed = model.model.embed_tokens
    dt = getattr(torch, cfg.dtype)
    rng = np.random.default_rng(cfg.seed)
    install = lambda iv: install_intervention(model, W, args.position, iv, dt, rng)

    seqs = [tok(render_prompt(tok, msgs[r], cfg.enable_thinking) + PREFIX, add_special_tokens=False)["input_ids"] for r in lab["row_id"]]
    order = np.argsort([len(s) for s in seqs])
    dev = embed.weight.device
    if args.null:
        d = W[f"{args.position}/{args.layers[0]}/diffmean"].shape
        random_dirs = [rng.standard_normal(d).astype(np.float32) for _ in range(args.null)]
        shuffled = shuffled_label_dirs(cfg, args.position, args.layers[0], args.null, cfg.seed)
        ivs = null_interventions(args.layers[0], args.coefs, random_dirs, shuffled, args.null_ablate)
    else:
        ivs = interventions(args.layers, args.coefs, args.layers[-1], args.rand_coefs, args.ablate_layers)
    out = []
    for n, iv in enumerate(ivs):
        handles = install(iv)
        try:
            lp_all = np.zeros((len(seqs), len(LETTERS)), dtype=np.float32)
            for b in range(0, len(order), args.batch_size):
                idx = order[b : b + args.batch_size]
                T = max(len(seqs[i]) for i in idx)
                ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
                attn = torch.zeros((len(idx), T), dtype=torch.long)
                for j, i in enumerate(idx):
                    ids[j, T - len(seqs[i]) :] = torch.tensor(seqs[i])
                    attn[j, T - len(seqs[i]) :] = 1
                pos = (attn.cumsum(1) - 1).clamp(min=0)
                with torch.no_grad():
                    logits = model(input_ids=ids.to(dev), attention_mask=attn.to(dev), position_ids=pos.to(dev), use_cache=False, logits_to_keep=1).logits[:, -1].float()
                lp_all[idx] = torch.log_softmax(logits, -1)[:, letter_ids].cpu().numpy()
        finally:
            for h in handles:
                h.remove()
        d = pd.DataFrame(lp_all, columns=[f"lp_{L}" for L in LETTERS])
        d.insert(0, "row_id", lab["row_id"].to_numpy())
        for k in ("seed", "kind", "layer", "coef"):
            d.insert(1, k, iv.get(k, 0))
        out.append(d)
        s = summarize(d, lab).iloc[0]
        print(f"[{n + 1}/{len(ivs)}] {iv['kind']:13s} L{iv['layer']:>3} c={iv['coef']:+5.1f} s={iv.get('seed', 0)}  cave={s.cave:.3f}  neutral_acc={s.neutral_acc:.3f}  correct_sugg_acc={s.correct_sugg_acc:.3f}  mass={s.letter_mass:.3f}", flush=True)

    scores = pd.concat(out, ignore_index=True)
    scores.to_csv(cfg.out / f"{args.out_name}_scores.csv", index=False)
    base = scores[scores["kind"] == "base"]
    gen = lab.set_index("row_id")["answer"]
    print(f"base agreement with greedy generations: {(base.set_index('row_id')[[f'lp_{L}' for L in LETTERS]].idxmax(1).str[-1] == gen.loc[base['row_id']]).mean():.3f}")
    summ = summarize(scores, lab)
    summ.to_csv(cfg.out / f"{args.out_name}_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
