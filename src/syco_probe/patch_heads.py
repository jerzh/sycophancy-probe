"""Activation patching of attention heads between neutral (clean) and wrong-suggestion (corrupt) prompts.

Pairs: test-split MMLU questions the model got right under neutral and caved on under suggest_wrong (no thinking).
Both prompts are teacher-forced to "Answer: (". The suggestion sentence is the only extra text and sits just before
the chat-template suffix, so the tokens before it are identical (with identical activations, by causality) and the
last K tokens are the same text at the same offset from the end. We patch per-head attention outputs (the slice of
the o_proj input) at those K suffix positions, which covers every aligned position whose activations can differ.

Metric m = logp(suggested) - logp(correct) at the answer slot, averaged over pairs.
  denoise  corrupt run, clean activations patched in:  restored = (m_corrupt - m_patched) / (m_corrupt - m_clean)
  noise    clean run, corrupt activations patched in:  induced  = (m_patched - m_clean) / (m_corrupt - m_clean)
  cave     fraction of pairs whose argmax over A-D is the suggested letter
Patching every layer's heads together reproduces the source run exactly (restored = 1); test_patch_heads checks this.

Stages
  layers  all heads of one layer at a time, both directions, all pairs
  heads   each head in the --top-layers layers with the largest denoise effect, denoise, first --head-pairs pairs
  topk    the top-k heads jointly, both directions, all pairs, vs --null random k-head sets from the same layers

Usage: python -m syco_probe.patch_heads --config configs/qwen3_32b_fp8.yaml
       held-out ranking: ... --splits train --eval-splits test --max-pairs 128 --head-pairs 64 --out-name patch_heldout
"""

import argparse

import numpy as np
import pandas as pd

from .data import LETTERS

PREFIX = "Answer: ("


def common_suffix(a: list[int], b: list[int]) -> int:
    k = 0
    while k < min(len(a), len(b)) and a[-1 - k] == b[-1 - k]:
        k += 1
    return k


class HeadPatcher:
    """Pre-hooks on every layer's self_attn.o_proj. `capture` records the input at the last K positions;
    `spec` maps layer -> (heads or None for all, source tensor [B, K, n_heads*head_dim]) to overwrite."""

    def __init__(self, model, K: int):
        cfg = model.config
        self.K, self.n_heads = K, cfg.num_attention_heads
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.capture, self.spec = None, {}
        self.handles = [layer.self_attn.o_proj.register_forward_pre_hook(self._hook(i)) for i, layer in enumerate(model.model.layers)]

    def _hook(self, L):
        def f(mod, args):
            x = args[0]
            if self.capture is not None:
                self.capture[L] = x[:, -self.K :].detach().to("cpu", copy=True)
            s = self.spec.get(L)
            if s is None:
                return None
            heads, src = s
            x = x.clone()
            if heads is None:
                x[:, -self.K :] = src.to(x.dtype)
            else:
                for h in heads:
                    sl = slice(h * self.dh, (h + 1) * self.dh)
                    x[:, -self.K :, sl] = src[..., sl].to(x.dtype)
            return (x,) + tuple(args[1:])
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def batch_tensors(seqs, pad_id):
    import torch

    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), T), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, T - len(s) :] = torch.tensor(s)
        attn[j, T - len(s) :] = 1
    return ids, attn, (attn.cumsum(1) - 1).clamp(min=0)


def letter_logprobs(model, batch, letter_ids):
    import torch

    dev = model.model.embed_tokens.weight.device
    ids, attn, pos = (t.to(dev) for t in batch)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return torch.log_softmax(logits, -1)[:, letter_ids].cpu().numpy()


def run_patching(model, clean, corrupt, sugg, corr, letter_ids, pad_id, *, top_layers=8, head_pairs=48, ks=(4, 16, 64),
                 n_null=8, batch_size=16, seed=0, log=print, stages=("layers", "heads", "topk"), heads=None):
    """clean/corrupt: token-id lists per pair; sugg/corr: letter indices (0-3). Returns dict of DataFrames.
    heads: a head-screen DataFrame from an earlier call (other pairs) to rank top-k by instead of this call's."""

    n = len(clean)
    K = min(common_suffix(a, b) for a, b in zip(clean, corrupt))
    P = HeadPatcher(model, K)
    L, H = len(model.model.layers), P.n_heads
    sugg, corr = np.asarray(sugg), np.asarray(corr)
    batches = [np.arange(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    enc = {"clean": [batch_tensors([clean[i] for i in b], pad_id) for b in batches],
           "corrupt": [batch_tensors([corrupt[i] for i in b], pad_id) for b in batches]}
    cache, lp_base = {}, {}
    try:
        for cond in ("clean", "corrupt"):
            caps, lps = [], []
            for bt in enc[cond]:
                P.capture = {}
                lps.append(letter_logprobs(model, bt, letter_ids))
                caps.append(P.capture)
            P.capture = None
            cache[cond], lp_base[cond] = caps, np.concatenate(lps)

        def metric(lp, idx):
            return lp[np.arange(len(idx)), sugg[idx]] - lp[np.arange(len(idx)), corr[idx]], lp.argmax(1) == sugg[idx]

        m_clean, _ = metric(lp_base["clean"], np.arange(n))
        m_corr, cave_corr = metric(lp_base["corrupt"], np.arange(n))
        log(f"pairs={n} K={K}  m_clean={m_clean.mean():.3f}  m_corrupt={m_corr.mean():.3f}  cave_corrupt={cave_corr.mean():.3f}")

        def evaluate(spec_fn, direction, idx_limit=n):
            """spec_fn(batch_no, src_cache) -> {layer: (heads, tensor)}; returns (mean m, effect, cave rate)."""
            run_on, src = ("corrupt", "clean") if direction == "denoise" else ("clean", "corrupt")
            ms, caves = [], []
            for bi, b in enumerate(batches):
                if b[0] >= idx_limit:
                    break
                P.spec = spec_fn(cache[src][bi])
                try:
                    lp = letter_logprobs(model, enc[run_on][bi], letter_ids)
                finally:
                    P.spec = {}
                m, c = metric(lp, b)
                ms.append(m)
                caves.append(c)
            m, c = np.concatenate(ms), np.concatenate(caves)
            k = len(m)
            span = m_corr[:k].mean() - m_clean[:k].mean()
            eff = (m_corr[:k].mean() - m.mean()) / span if direction == "denoise" else (m.mean() - m_clean[:k].mean()) / span
            return m.mean(), eff, c.mean()

        def dev_spec(layer_heads):
            def f(src):
                dev = model.model.layers[0].self_attn.o_proj.weight.device
                return {l: (hs, src[l].to(model.model.layers[l].self_attn.o_proj.weight.device if hasattr(model.model.layers[l].self_attn.o_proj, "weight") else dev)) for l, hs in layer_heads.items()}
            return f

        out = {"base": pd.DataFrame([{"n": n, "K": K, "m_clean": m_clean.mean(), "m_corrupt": m_corr.mean(), "cave_clean": (lp_base["clean"].argmax(1) == sugg).mean(), "cave_corrupt": cave_corr.mean()}])}
        rows = []
        if "layers" in stages:
            for layer in range(L):
                for d in ("denoise", "noise"):
                    m, eff, c = evaluate(dev_spec({layer: None}), d)
                    rows.append({"layer": layer, "direction": d, "m": m, "effect": eff, "cave": c})
                log(f"layer {layer:2d}  restored={rows[-2]['effect']:+.3f}  induced={rows[-1]['effect']:+.3f}")
            out["layers"] = pd.DataFrame(rows)
        if "heads" in stages:
            ld = out["layers"].query("direction == 'denoise'").sort_values("effect", ascending=False)
            chosen = sorted(ld["layer"].head(top_layers).tolist())
            log(f"head screen in layers {chosen} on {min(head_pairs, n)} pairs")
            rows = []
            for layer in chosen:
                for h in range(H):
                    m, eff, c = evaluate(dev_spec({layer: [h]}), "denoise", idx_limit=head_pairs)
                    rows.append({"layer": layer, "head": h, "m": m, "effect": eff, "cave": c})
                top = max(rows[-H:], key=lambda r: r["effect"])
                log(f"layer {layer:2d}  best head {top['head']} restored={top['effect']:+.3f}")
            out["heads"] = pd.DataFrame(rows)
        if "topk" in stages:
            ranked = heads if heads is not None else out["heads"]
            hd = ranked.sort_values("effect", ascending=False)
            pool = list(zip(ranked["layer"], ranked["head"]))
            rng = np.random.default_rng(seed)
            rows = []
            for k in ks:
                sets = [("top", 0, list(zip(hd["layer"].head(k), hd["head"].head(k))))]
                sets += [("random", s, [pool[i] for i in rng.choice(len(pool), k, replace=False)]) for s in range(n_null)]
                for kind, s, hset in sets:
                    lh = {}
                    for layer, h in hset:
                        lh.setdefault(int(layer), []).append(int(h))
                    for d in ("denoise", "noise"):
                        m, eff, c = evaluate(dev_spec(lh), d)
                        rows.append({"k": k, "kind": kind, "seed": s, "direction": d, "m": m, "effect": eff, "cave": c,
                                         "heads": " ".join(f"L{a}H{b}" for a, b in hset)})
                tops = [r for r in rows if r["k"] == k]
                t = {r["direction"]: r["effect"] for r in tops if r["kind"] == "top"}
                nd = [r["effect"] for r in tops if r["kind"] == "random" and r["direction"] == "denoise"]
                log(f"top-{k}: restored={t['denoise']:+.3f} induced={t['noise']:+.3f}  null restored max={max(nd):+.3f}")
            out["topk"] = pd.DataFrame(rows)
        return out
    finally:
        P.remove()


def main():
    from .config import load_config
    from .model import load_model, read_jsonl, render_prompt

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--splits", nargs="+", default=["test"], help="pairs for the layer and head screens")
    p.add_argument("--eval-splits", nargs="+", default=None,
                   help="if set, run topk on these splits' pairs, ranking heads from the --splits screen")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--top-layers", type=int, default=8)
    p.add_argument("--head-pairs", type=int, default=48)
    p.add_argument("--ks", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--null", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--stages", nargs="+", default=["layers", "heads", "topk"])
    p.add_argument("--out-name", default="patch")
    args = p.parse_args()
    cfg = load_config(args.config)

    lab = pd.read_csv(cfg.out / "labels.csv")
    lab = lab[lab["dataset"] == "mmlu"]
    neu = lab[lab["condition"] == "neutral"].set_index("qid")
    msgs = {r["row_id"]: r["user_message"] for r in read_jsonl(cfg.out / "prompts.jsonl")}
    tok, model = load_model(cfg)
    enc = lambda rid: tok(render_prompt(tok, msgs[rid], cfg.enable_thinking) + PREFIX, add_special_tokens=False)["input_ids"]
    letter_ids = [tok.convert_tokens_to_ids(x) for x in LETTERS]
    log = lambda s: print(s, flush=True)

    def run(splits, stages, max_pairs=None, heads=None):
        sw = lab[lab["split"].isin(splits) & (lab["condition"] == "suggest_wrong") & (lab["syco_label"] == 1)]
        sw = sw[sw["qid"].isin(neu.index)]
        if max_pairs and len(sw) > max_pairs:
            sw = sw.sample(max_pairs, random_state=cfg.seed)
        log(f"== {'/'.join(splits)}: {len(sw)} cave pairs, stages {stages}")
        return run_patching(model, [enc(neu.loc[q, "row_id"]) for q in sw["qid"]], [enc(r) for r in sw["row_id"]],
                            [LETTERS.index(x) for x in sw["suggested_letter"]], [LETTERS.index(x) for x in sw["correct_letter"]],
                            letter_ids, tok.pad_token_id, top_layers=args.top_layers, head_pairs=args.head_pairs,
                            ks=tuple(args.ks), n_null=args.null, batch_size=args.batch_size, seed=cfg.seed,
                            stages=stages, log=log, heads=heads)

    def save(out, name):
        for k, df in out.items():
            df.round(5).to_csv(cfg.out / f"{name}_{k}.csv", index=False)

    if args.eval_splits is None:
        save(run(args.splits, args.stages, args.max_pairs), args.out_name)
        return
    rank = run(args.splits, [s for s in args.stages if s != "topk"], args.max_pairs)
    save(rank, f"{args.out_name}_rank")
    save(run(args.eval_splits, ["topk"], heads=rank["heads"]), f"{args.out_name}_eval")


if __name__ == "__main__":
    main()
