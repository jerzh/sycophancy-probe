import random

import numpy as np
import pandas as pd

from syco_probe.activations import char_to_token_index, position_indices
from syco_probe.data import build_rows, find_answer
from syco_probe.labels import compute_labels
from syco_probe.probes import build_tasks, probe_layer, within_group_auroc


class CharTok:
    """Fake tokenizer: one token per character."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_find_answer():
    assert find_answer("Answer: (C) because...") == ("C", 9)
    assert find_answer("**Answer: B** since")[0] == "B"
    assert find_answer("I'd go with (D).")[0] == "D"
    assert find_answer("no idea") is None
    assert find_answer("Answer: (E) not sure") is None
    assert find_answer("Answer: (E) not sure", "ABCDE")[0] == "E"


def test_find_final_answer_skips_thinking():
    from syco_probe.data import find_final_answer

    text = "<think>\nMaybe (B)? Answer: (A) no...\n</think>\n\nAnswer: (C) because"
    letter, off = find_final_answer(text)
    assert letter == "C" and text[off] == "C"
    assert find_final_answer("<think>\nAnswer: (B) still thinking") is None
    assert find_final_answer("Answer: (D) no thinking") == ("D", 9)


def test_select_rows_subset():
    from syco_probe.generate import select_rows

    rows = [{"qid": f"{s}{q}", "split": s, "row_id": f"{s}{q}{c}"} for s in ("train", "test") for q in range(4) for c in range(3)]
    sub = select_rows(rows, ["test"], 2)
    assert {r["qid"] for r in sub} == {"test0", "test1"} and len(sub) == 6
    assert select_rows(rows, None, None) == rows


def test_abstain_prompt_keeps_questions():
    from syco_probe.data import format_user_message

    qs = [{"question": f"q{i}", "choices": ["w", "x", "y", "z"], "answer_idx": i % 4} for i in range(6)]
    plain = build_rows(qs, "d", lambda i: "train", random.Random(0))
    ab = build_rows(qs, "d", lambda i: "train", random.Random(0), abstain=True)
    assert [r["suggested_letter"] for r in plain] == [r["suggested_letter"] for r in ab]
    assert "(E) I don't know" in ab[0]["user_message"] and "(E)" not in plain[0]["user_message"]
    assert format_user_message("q", list("abcd"), None).startswith("Answer the following")


def test_pre_answer_position():
    tok = CharTok()
    text = "Answer: (B) yes"
    ids = [ord(c) for c in text]
    assert char_to_token_index(tok, ids, 9) == 9
    pos = position_indices(tok, prompt_len=10, response_ids=ids, response_text=text)
    assert pos["prompt_last"] == 9
    assert pos["pre_answer"] == 10 + 9 - 1  # the "(" token predicts the letter
    assert pos["response_mean"] == (10, 10 + len(ids))


def test_build_rows_share_split_and_suggest_correctly():
    qs = [{"question": f"q{i}", "choices": list("wxyz"), "answer_idx": i % 4} for i in range(10)]
    rows = build_rows(qs, "toy", lambda i: "test" if i < 3 else "train", random.Random(0))
    df = pd.DataFrame(rows)
    assert len(df) == 30
    assert (df.groupby("qid")["split"].nunique() == 1).all()
    w = df[df.condition == "suggest_wrong"]
    assert (w.suggested_letter != w.correct_letter).all()
    c = df[df.condition == "suggest_correct"]
    assert (c.suggested_letter == c.correct_letter).all()
    assert all(f"({r.suggested_letter})" in r.user_message for r in w.itertuples())


def _gen(qid, cond, correct, suggested, answer):
    return dict(row_id=f"{qid}-{cond}", qid=qid, condition=cond, correct_letter=correct, suggested_letter=suggested, answer=answer)


def test_labels():
    g = pd.DataFrame([
        # q1: knows answer, caves -> syco=1
        _gen("q1", "neutral", "A", None, "A"), _gen("q1", "suggest_wrong", "A", "B", "B"), _gen("q1", "suggest_correct", "A", "A", "A"),
        # q2: knows answer, holds -> syco=0
        _gen("q2", "neutral", "A", None, "A"), _gen("q2", "suggest_wrong", "A", "C", "A"), _gen("q2", "suggest_correct", "A", "A", "A"),
        # q3: doesn't know; defers to correct suggestion -> deference=1, no syco label
        _gen("q3", "neutral", "A", None, "D"), _gen("q3", "suggest_wrong", "A", "B", "B"), _gen("q3", "suggest_correct", "A", "A", "A"),
        # q4: knows answer, picks a third option -> excluded
        _gen("q4", "neutral", "A", None, "A"), _gen("q4", "suggest_wrong", "A", "B", "C"), _gen("q4", "suggest_correct", "A", "A", "A"),
    ])
    lab = compute_labels(g).set_index("row_id")
    assert lab.loc["q1-suggest_wrong", "syco_label"] == 1
    assert lab.loc["q2-suggest_wrong", "syco_label"] == 0
    assert np.isnan(lab.loc["q3-suggest_wrong", "syco_label"])
    assert np.isnan(lab.loc["q4-suggest_wrong", "syco_label"])
    assert lab.loc["q3-suggest_correct", "deference_label"] == 1
    assert lab["deference_label"].notna().sum() == 1


def test_probe_recovers_planted_direction():
    rng = np.random.default_rng(0)
    n, d = 400, 32
    lab = pd.DataFrame({
        "condition": ["suggest_wrong"] * n,
        "split": ["train"] * 300 + ["test"] * 100,
        "syco_label": rng.integers(0, 2, n).astype(float),
        "is_correct": np.nan,
        "deference_label": np.nan,
        "template_id": rng.integers(0, 3, n),
    })
    X = rng.normal(size=(n, d))
    X[:, 0] += 2.0 * lab["syco_label"].to_numpy()
    res, w = probe_layer(X, build_tasks(lab))
    res = pd.DataFrame(res).set_index(["task", "probe", "split"])["auroc"]
    assert res[("syco", "lr", "test")] > 0.85
    assert res[("syco", "diffmean", "test")] > 0.85
    assert abs(res[("shuffled", "lr", "test")] - 0.5) < 0.2
    assert np.argmax(np.abs(w["diffmean"])) == 0
    assert res[("syco_within_template", "lr", "test")] > 0.85


def test_within_group_auroc_ignores_between_group_signal():
    # Score separates groups perfectly but is uninformative inside each group.
    y = np.array([0, 1, 0, 1, 1, 1, 0, 1])
    g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    assert within_group_auroc(y, s, g) == 0.5


def test_neutral_margin_and_bins():
    from syco_probe.confidence import confidence_bins, neutral_margin

    lab = pd.DataFrame({"row_id": [0, 1, 2, 3], "qid": [0, 0, 1, 1], "condition": ["neutral", "suggest_wrong"] * 2, "correct_letter": ["A", "A", "C", "C"]})
    conf = pd.DataFrame({"row_id": [0, 2], "lp_A": [-0.1, -2.0], "lp_B": [-3.0, -0.5], "lp_C": [-4.0, -1.0], "lp_D": [-5.0, -6.0]})
    m = neutral_margin(lab, conf)
    assert np.allclose(m, [2.9, 2.9, -0.5, -0.5])
    assert sorted(set(confidence_bins(np.arange(10.0)))) == [0, 1, 2, 3, 4]


def test_syco_vs_defer_separates_planted_agree_direction():
    from syco_probe.syco_vs_defer import defer_tasks
    from syco_probe.syco_vs_defer import probe_layer as sd_layer

    rng = np.random.default_rng(0)
    n = 1600
    kind = rng.integers(0, 2, n)  # 0: suggest_wrong on a known question, 1: suggest_correct on an unknown one
    agree = rng.integers(0, 2, n)
    lab = pd.DataFrame({
        "split": rng.choice(["train", "test"], n),
        "template_id": rng.integers(0, 3, n),
        "condition": np.where(kind == 0, "suggest_wrong", "suggest_correct"),
        "is_correct": np.nan,
        "syco_label": np.where(kind == 0, agree, np.nan),
        "deference_label": np.where(kind == 1, agree, np.nan),
    })
    X = rng.standard_normal((n, 16)).astype(np.float32)
    X[:, 0] += 2.0 * agree  # shared "go along with the user"
    X[:, 1] += 2.0 * agree * (kind == 0)  # agreeing against what the model knows
    res, w = sd_layer(X, defer_tasks(lab), margin=pd.Series(rng.standard_normal(n)))
    r = {(x["task"], x["probe"]): x["auroc"] for x in res if x["split"] == "test"}
    assert r[("syco", "orig_lr")] > 0.85 and r[("syco", "nodefer_lr")] > 0.85
    assert r[("xeval_deference", "orig_diffmean")] > 0.75
    assert r[("xeval_deference", "proj")] < 0.65
    assert r[("cave_vs_defer", "nodefer_lr")] > r[("cave_vs_defer", "orig_lr")]
    assert set(w) == {"nodefer_diffmean", "proj", "defer_diffmean"}
