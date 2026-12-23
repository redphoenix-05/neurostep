"""Fair end-of-budget handling and the matched random-score control (no model needed)."""
import json

from adaptive_fover import PACKAGE_ROOT
from adaptive_fover.baselines import ANSWER_TOKENS, THINK_CLOSE, run_baseline
from adaptive_fover.config import ControllerConfig, DecodingConfig, ExperimentConfig
from adaptive_fover.pipeline import build_prm


class FakeState:
    def __init__(self):
        self.ids, self.sampled_tokens, self.forward_tokens, self.rolled_back_tokens = [0], 0, 0, 0


class FakeEngine:
    """Records the calls; the thinking pass ends with `reason`."""
    def __init__(self, reason):
        self.reason, self.calls = reason, []

    def reseed(self, seed): pass
    def start(self, prompt): return FakeState()
    def append_text(self, st, text): self.calls.append(("append", text))
    def text_since(self, st, start): return ""

    def generate_until(self, st, temperature, top_p, max_tokens, stop_at_think_end=False):
        self.calls.append(("gen", max_tokens))
        return "", self.reason if len([c for c in self.calls if c[0] == "gen"]) == 1 else "eos"


class FakeHooks:
    def set_strength(self, lam): pass


def _run(method, reason):
    eng = FakeEngine(reason)
    cfg = ExperimentConfig(method=method, decoding=DecodingConfig(max_new_tokens=100))
    return eng.calls, run_baseline(cfg, eng, FakeHooks(), "p", 0)["stop_reason"]


def test_truncated_baselines_get_a_forced_answer():
    for method in ("vanilla", "static_steer"):
        calls, why = _run(method, "budget")
        assert calls == [("gen", 100), ("append", THINK_CLOSE), ("gen", ANSWER_TOKENS)] and why == "budget"


def test_finished_baselines_are_not_forced():
    for method in ("vanilla", "static_steer"):
        assert _run(method, "think_end") == ([("gen", 100), ("gen", ANSWER_TOKENS)], "eos")
        assert _run(method, "eos") == ([("gen", 100)], "eos")


def test_random_control_matches_real_trigger_rates():
    c = ControllerConfig(random_prm=True)
    real = json.loads((PACKAGE_ROOT / c.random_prm_scores).read_text(encoding="utf-8"))["scores"]
    prm = build_prm(ExperimentConfig(controller=c))
    drawn = [prm.score_candidate("s") for _ in range(20000)]
    for hit in (lambda v: v < c.tau_rev, lambda v: v >= c.tau_stop):
        a, b = (sum(map(hit, x)) / len(x) for x in (real, drawn))
        assert a > 0.05 and abs(a - b) < 0.02
