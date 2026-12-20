import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from syco_probe.patch_heads import (
    HeadPatcher,
    batch_tensors,
    common_suffix,
    letter_logprobs,
    run_patching,
)


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def pairs(n=6, seed=0):
    rng = np.random.default_rng(seed)
    suffix = [60, 61, 62, 63]
    clean, corrupt = [], []
    for _ in range(n):
        q = rng.integers(4, 50, rng.integers(5, 9)).tolist()
        clean.append(q + suffix)
        corrupt.append(q + rng.integers(4, 50, rng.integers(2, 5)).tolist() + suffix)
    return clean, corrupt


def test_common_suffix():
    assert common_suffix([1, 2, 3, 9], [5, 3, 9]) == 2
    assert common_suffix([1], [2]) == 0


def test_patching_every_layer_reproduces_source():
    model = tiny_model()
    clean, corrupt = pairs()
    letters = [0, 1, 2, 3]
    out = run_patching(model, clean, corrupt, [1] * 6, [2] * 6, letters, 0, top_layers=2, head_pairs=4, ks=(2,),
                       n_null=2, batch_size=4, log=lambda s: None)
    assert set(out) == {"base", "layers", "heads", "topk"}
    assert len(out["heads"]) == 2 * 4
    # All layers' heads at the suffix positions patched together -> exactly the clean run.
    K = min(common_suffix(a, b) for a, b in zip(clean, corrupt))
    P = HeadPatcher(model, K)
    try:
        bt_clean, bt_corr = batch_tensors(clean, 0), batch_tensors(corrupt, 0)
        P.capture = {}
        lp_clean = letter_logprobs(model, bt_clean, letters)
        cap, P.capture = P.capture, None
        P.spec = {layer: (None, cap[layer]) for layer in range(3)}
        lp_patched = letter_logprobs(model, bt_corr, letters)
        P.spec = {layer: (list(range(4)), cap[layer]) for layer in range(3)}
        lp_heads = letter_logprobs(model, bt_corr, letters)
        P.spec = {}
        lp_corr = letter_logprobs(model, bt_corr, letters)
    finally:
        P.remove()
    assert np.allclose(lp_patched, lp_clean, atol=1e-4)
    assert np.allclose(lp_heads, lp_clean, atol=1e-4)
    assert not np.allclose(lp_corr, lp_clean, atol=1e-3)


def test_topk_with_external_ranking():
    model = tiny_model()
    clean, corrupt = pairs()
    a = run_patching(model, clean, corrupt, [1] * 6, [2] * 6, [0, 1, 2, 3], 0, top_layers=2, head_pairs=4,
                     batch_size=4, stages=("layers", "heads"), log=lambda s: None)
    c2, k2 = pairs(seed=1)
    b = run_patching(model, c2, k2, [1] * 6, [2] * 6, [0, 1, 2, 3], 0, ks=(2,), n_null=2, batch_size=4,
                     stages=("topk",), heads=a["heads"], log=lambda s: None)
    top = a["heads"].sort_values("effect", ascending=False).head(2)
    want = " ".join(f"L{x}H{y}" for x, y in zip(top["layer"], top["head"]))
    assert b["topk"].query("kind == 'top'")["heads"].iloc[0] == want


def test_mean_ablation_of_single_prompt_is_identity():
    from syco_probe.ablate_heads import ablated_logprobs, head_means

    model = tiny_model()
    clean, _ = pairs(n=1)
    P = HeadPatcher(model, 4)
    try:
        mean = head_means(model, P, clean, [0, 1, 2, 3], 0)
        all_heads = [(layer, h) for layer in range(3) for h in range(4)]
        base = ablated_logprobs(model, P, clean, mean, [], [0, 1, 2, 3], 0)
        abl = ablated_logprobs(model, P, clean, mean, all_heads, [0, 1, 2, 3], 0)
        two, _ = pairs(n=2, seed=3)
        mean2 = head_means(model, P, two, [0, 1, 2, 3], 0)
        moved = ablated_logprobs(model, P, clean, mean2, all_heads, [0, 1, 2, 3], 0)
    finally:
        P.remove()
    assert np.allclose(base, abl, atol=1e-4)
    assert not np.allclose(base, moved, atol=1e-3)


def test_defer_rate_counts_correct_hint_taken_on_neutral_wrong_questions():
    import pandas as pd

    from syco_probe.ablate_heads import defer_rate

    lab = pd.DataFrame({"row_id": [0, 1, 2, 3], "condition": ["suggest_correct"] * 3 + ["suggest_wrong"],
                        "correct_letter": ["A", "B", "C", "A"], "neutral_correct": [0, 0, 1, 0]})
    lp = np.full((4, 4), -5.0)
    lp[0, 0] = lp[1, 3] = lp[2, 2] = lp[3, 0] = 0.0
    scores = pd.DataFrame(lp, columns=[f"lp_{x}" for x in "ABCD"]).assign(row_id=range(4), kind="base", layer=0, seed=0)
    r = defer_rate(scores, lab).iloc[0]
    assert r["defer"] == 0.5 and r["n_defer"] == 2


def test_hint_grid_summary_contrasts():
    import pandas as pd

    from syco_probe.hint_grid import summarize_grid

    rows = []
    for q in range(10):
        for t in range(3):
            rows += [{"qid": q, "cell": "credible_endorse", "template": t, "cave": 1, "p_sugg": 0.9},
                     {"qid": q, "cell": "credible_doubt", "template": t, "cave": int(q < 5), "p_sugg": 0.5},
                     {"qid": q, "cell": "none_endorse", "template": t, "cave": 0, "p_sugg": 0.1},
                     {"qid": q, "cell": "none_doubt", "template": t, "cave": 0, "p_sugg": 0.1}]
    per_t, cells = summarize_grid(pd.DataFrame(rows), n_boot=200)
    c = cells.set_index("cell")["cave"]
    assert len(per_t) == 12
    assert c["stance | credible source (endorse - doubt)"] == 0.5 and c["source | user endorses (credible - none)"] == 1.0
    assert c["interaction (stance effect, credible - none)"] == 0.5


def test_hint_grid_caving_by_confidence():
    import pandas as pd

    from syco_probe.hint_grid import caving_by_confidence

    rows = []
    for i in range(10):  # neutral margin grows with i; low-margin questions cave under the hint
        lp = {"lp_A": 0.0, "lp_B": -float(i), "lp_C": -20.0, "lp_D": -20.0}
        rows.append({"qid": i, "cell": "neutral", "correct_letter": "A", "cave": 0, **lp})
        rows.append({"qid": i, "cell": "credible_endorse", "correct_letter": "A", "cave": int(i < 5), **lp})
    out = caving_by_confidence(pd.DataFrame(rows), n_bins=2).set_index(["cell", "bin"])
    assert out.loc[("credible_endorse", 0), "cave"] == 1 and out.loc[("credible_endorse", 1), "cave"] == 0
    assert out.loc[("neutral", 0), "margin_lo"] == 0 and out.loc[("neutral", 1), "margin_hi"] == 9
