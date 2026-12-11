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
