"""Fast tests: grading, segmentation, Tier-2 arithmetic, metrics, data splits."""
import numpy as np

from adaptive_fover.config import SegmentConfig
from adaptive_fover.grading import extract_boxed, grade_response, is_equiv
from adaptive_fover.metrics import (bootstrap_ci, ece, error_detection, first_error_from_scores, holm,
                                    paired_bootstrap, processbench_f1)
from adaptive_fover.segment import StreamingSegmenter, segment_text
from adaptive_fover.tier2 import ArithmeticChecker, run_sandboxed


# ---------------------------------------------------------------- grading
def test_extract_boxed_nested():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract_boxed(r"\boxed{1} then \boxed{2}") == "2"
    assert extract_boxed("no box") is None


def test_equivalence_cases_the_old_grader_failed():
    assert is_equiv("0.5", r"\frac{1}{2}")
    assert is_equiv("033", "33")
    assert is_equiv(r"(3,\frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)")
    assert not is_equiv("5", "6")
    assert not is_equiv(None, "6")


def test_grade_uses_text_after_think():
    resp = r"<think> maybe \boxed{4} </think> The answer is \boxed{5}."
    pred, ok = grade_response(resp, "5")
    assert pred == "5" and ok


# ---------------------------------------------------------------- segmentation
def test_streaming_rules():
    seg = StreamingSegmenter(SegmentConfig(min_tokens=5, max_tokens=50))
    seg.push("short\n\n", 2)
    assert not seg.should_cut()                    # paragraph break but < m tokens
    seg.push("a longer sentence here.\n\n", 5)
    assert seg.should_cut()                        # >= m tokens at a paragraph break
    seg.reset(); seg.push(r"so \boxed{3}" + "\n\n", 3)
    assert seg.should_cut()                        # closed boxed answer
    seg.reset(); seg.push("x" * 10, 50)
    assert seg.should_cut()                        # forced at M


def test_offline_segmenter_merges_and_caps():
    text = "a.\n\nb.\n\n" + ("word " * 400) + "\n\nend"
    steps = segment_text(text, SegmentConfig(min_tokens=20, max_tokens=100), count_tokens=lambda s: len(s.split()))
    assert "".join(steps).replace(" ", "") == text.replace(" ", "")   # nothing lost
    assert all(len(s.split()) <= 100 for s in steps)
    assert steps[0].startswith("a.\n\nb.")                             # short paragraphs merged


# ---------------------------------------------------------------- tier-2
def test_arithmetic_checker():
    ck = ArithmeticChecker()
    assert ck.check(r"So 4 \times 5 = 20 cm.").status == "CONSISTENT"
    r = ck.check("Then 37 - 7 = 31, so")
    assert r.status == "UNSAT" and "30" in r.hint
    assert ck.check(r"\frac{6}{4} = 1.5").status == "CONSISTENT"
    assert ck.check("Let x = 5.").status == "UNKNOWN"
    assert ck.check("6B = 44").status == "UNKNOWN"


def test_sandbox():
    assert run_sandboxed("print('VERDICT: CONTRADICTION')")[0] == "UNSAT"
    assert run_sandboxed("import os\nprint('VERDICT: CONSISTENT')")[0] == "UNKNOWN"     # blocked import
    assert run_sandboxed("while True: pass", timeout=1.0)[0] == "UNKNOWN"               # timeout


# ---------------------------------------------------------------- metrics
def test_bootstrap_and_paired():
    m, lo, hi = bootstrap_ci(np.array([1, 0, 1, 1, 0, 1, 1, 1.0]))
    assert lo <= m <= hi
    a = {str(i): 1.0 for i in range(50)}; b = {str(i): 0.0 for i in range(50)}
    t = paired_bootstrap(a, b)
    assert t["diff"] == 1.0 and t["p_value"] < 0.01
    assert holm({"x": 0.01, "y": 0.04})["y"] == 0.04


def test_detection_and_processbench():
    det = error_detection([0.9, 0.95, 0.1, 0.2], [True, True, False, False], threshold=0.5)
    assert det["recall_wrong"] == 1.0 and det["false_alarm_rate"] == 0.0 and det["auroc_wrong"] == 1.0
    assert first_error_from_scores([0.9, 0.3, 0.1], 0.5) == 1
    pb = processbench_f1([1, -1, 2], [1, -1, 0])
    assert abs(pb["acc_erroneous"] - 0.5) < 1e-9 and pb["acc_correct"] == 1.0
    assert ece(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0


def test_dev_split_disjoint_from_test():
    from adaptive_fover.data import load_dev, load_math500
    test = {p["problem"].strip() for p in load_math500()}
    dev = load_dev()
    assert len(dev) == 300 and not any(p["problem"].strip() in test for p in dev)
    assert all(p["answer"] for p in dev)
