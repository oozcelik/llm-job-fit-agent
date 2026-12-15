import json
import math
from pathlib import Path

import pytest
from fakes import oracle_client

from jobfit.eval import metrics as M
from jobfit.eval.run import load_cases, render_report, run_eval

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo"


def test_accuracy_and_within_one():
    y = ["Strong", "Good", "Partial", "Stretch"]
    assert M.accuracy(y, y) == 1.0
    assert M.within_one(y, ["Good", "Partial", "Stretch", "Strong"]) == 0.75
    assert M.within_one(["Good"], [M.FAILED]) == 0.0


def test_kappa_perfect_and_reversed():
    y = ["Strong", "Good", "Partial", "Stretch"] * 3
    assert M.quadratic_kappa(y, y) == pytest.approx(1.0)
    rev = {"Strong": "Stretch", "Good": "Partial", "Partial": "Good", "Stretch": "Strong"}
    assert M.quadratic_kappa(y, [rev[v] for v in y]) == pytest.approx(-1.0)


def test_kappa_known_value():
    # Hand-checked example: 2 of 4 right, the misses are one level off.
    y = ["Strong", "Good", "Partial", "Stretch"]
    p = ["Strong", "Partial", "Partial", "Partial"]
    # Weights w = (i-j)^2 / 9. Observed weighted disagreement = 2/9.
    # Expected from the marginals (rows all 1; columns Strong=1, Partial=3) = 8/9.
    # kappa = 1 - (2/9)/(8/9) = 0.75
    assert M.quadratic_kappa(y, p) == pytest.approx(0.75)


def test_closed_detection():
    y = ["closed", "closed", "open", "open"]
    p = ["closed", "open", "closed", "open"]
    c = M.closed_detection(y, p)
    assert c["recall_closed"] == 0.5 and c["precision_closed"] == 0.5
    assert c["missed_closed"] == 1 and c["false_closed"] == 1


def test_bootstrap_ci_brackets_point_and_shrinks_with_n():
    y = ["a"] * 10
    p = ["a"] * 7 + ["b"] * 3
    pt, lo, hi = M.bootstrap_ci(y, p, M.accuracy)
    assert lo <= pt <= hi and pt == 0.7
    _, lo2, hi2 = M.bootstrap_ci(y * 10, p * 10, M.accuracy)
    assert (hi2 - lo2) < (hi - lo)


def test_paired_bootstrap():
    a = [True] * 5 + [False] * 15
    b = [True] * 15 + [False] * 5
    d = M.paired_bootstrap_diff(a, b)
    assert d["diff"] == pytest.approx(0.5) and d["low"] > 0 and d["p_not_better"] < 0.01
    same = M.paired_bootstrap_diff(a, a)
    assert same["diff"] == 0 and same["p_not_better"] == 1.0


def test_agreement_and_majority():
    assert M.agreement_rate([["a", "a"], ["a", "b"]]) == 0.5
    assert math.isnan(M.agreement_rate([["a"]]))
    assert M.majority(["b", "a", "a"]) == "a"


def test_demo_set_loads():
    cases = load_cases(DEMO)
    assert len(cases) == 6
    for c in cases:
        assert c["url"] in c["snapshots"]
        for snap in c["snapshots"].values():
            assert (DEMO / snap["file"]).exists()
        assert (DEMO / c["profile"]).exists()


def test_end_to_end_with_fake_model(tmp_path: Path):
    cases = load_cases(DEMO)
    # A fake model that gets status right everywhere and fit right except on one case.
    answers = {c["url"]: (c["label_status"], c["label_fit"] or "Good") for c in cases}
    answers[cases[1]["url"]] = (cases[1]["label_status"], "Partial")  # Stretch -> Partial
    out = tmp_path / "res.jsonl"
    n = run_eval(DEMO, out, ["claude-opus-5-5"], ["v1_minimal", "v2_rubric"], ["medium"], repeats=2,
                 workers=3, client=oracle_client(answers))
    assert n == 6 * 2 * 2
    # Resumable: a second call does nothing.
    assert run_eval(DEMO, out, ["claude-opus-5-5"], ["v1_minimal", "v2_rubric"], ["medium"], repeats=2,
                    client=oracle_client(answers)) == 0

    rows = [json.loads(x) for x in out.read_text().splitlines()]
    report = render_report(rows, cases)
    assert "Open/closed accuracy" in report
    assert "| claude-opus-5-5 | v2_rubric | medium | 100%" in report
    assert "80% [" in report  # fit: 4 of 5 labelled cases right
    assert "Paired comparisons" in report


def _row(case_id, fit, repeat=0, worth=None):
    v = {"posting_status": "open", "status_evidence": "", "fit": fit, "matched_requirements": [],
         "missing_requirements": [], "summary": "", "worth_applying": worth, "blocking_gaps": []}
    return {"case_id": case_id, "model": "m", "prompt_version": "p", "effort": "medium", "repeat": repeat,
            "verdict": v, "error": None, "input_tokens": 0, "output_tokens": 0, "turns": 1, "latency_s": 0.0}


def test_worth_applying_scoring():
    cases = [
        {"id": "a", "label_status": "open", "label_fit": "Stretch", "label_apply": True},
        {"id": "b", "label_status": "open", "label_fit": "Good", "label_apply": False},
        {"id": "c", "label_status": "open", "label_fit": "Good", "label_apply": None},
    ]
    # Native field: right on a (Stretch but worth applying), wrong on b.
    native = [_row("a", "Stretch", worth=True), _row("b", "Good", worth=True), _row("c", "Good", worth=True)]
    from jobfit.eval.run import summarize
    s = summarize(native, cases)[("m", "p", "medium")]
    assert s["apply_ids"] == ["a", "b"]
    assert s["apply_correct"] == [True, False]
    assert s["apply_native"]
    # Older results without the field fall back to fit Strong/Good = yes: wrong on both.
    old = [_row("a", "Stretch"), _row("b", "Good")]
    s = summarize(old, cases)[("m", "p", "medium")]
    assert s["apply_correct"] == [False, False]
    assert not s["apply_native"]
    report = render_report(native, cases)
    assert "Worth applying" in report and "native" in report
