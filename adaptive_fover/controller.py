"""Adaptive FoVer closed-loop controller (Paper 1).

At every checkpoint k the policy has produced a candidate step s_k. Then:
  v_k = Tier-1 PRM score of s_k given the accepted steps.
  REVISE   if v_k < tau_rev (and Tier-2, when on, does not clear the step as a false alarm):
           crop the KV-cache back to the end of step k-1, optionally inject the Tier-2 hint,
           raise temperature, set lambda = lam_rev, resample.  Capped per step and per problem.
  STOP     if v_k >= tau_stop and the step states a candidate answer (and, when required, the same
           answer was already stated before) and Tier-2 does not refute the step: close </think>.
  CONTINUE otherwise, with lambda_k = lam_max * tanh(gamma * (tau_target - v_k)).
Everything is logged per checkpoint so all metrics can be recomputed from the logs.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Optional

from .config import ExperimentConfig
from .engine import Engine
from .grading import extract_boxed
from .models import LayerHooks, SteeringAssets, probe_predict
from .segment import StreamingSegmenter
from .tier2 import Tier2

THINK_CLOSE = "\n</think>\n\n"
ANSWER_TOKENS = 1024
_ANS_RE = re.compile(r"(?:final answer|the answer) is[:\s]*\$?\\?\(?\s*([^\n$]{1,40}?)\s*\$?[\.\n]", re.I)


def candidate_answer(step: str) -> Optional[str]:
    b = extract_boxed(step)
    if b:
        return b.strip()
    m = _ANS_RE.search(step + "\n")
    return m.group(1).strip() if m else None


@dataclass
class CheckpointLog:
    k: int
    attempt: int
    action: str
    v: float
    y_hat: Optional[float]
    lam: float
    temperature: float
    step_tokens: int
    tier2_status: str
    tier2_ms: float
    prm_ms: float
    gen_ms: float
    reason: str
    candidate: Optional[str]
    text: str


class AdaptiveController:
    def __init__(self, cfg: ExperimentConfig, engine: Engine, hooks: LayerHooks, prm, assets: SteeringAssets,
                 tier2: Optional[Tier2] = None):
        self.cfg, self.c = cfg, cfg.controller
        self.engine, self.hooks, self.prm, self.assets = engine, hooks, prm, assets
        self.tier2 = tier2 if self.c.enable_tier2 else None
        if self.c.probe_layer not in hooks.capture_layers:
            hooks.capture_layers.add(self.c.probe_layer)

    def _lam_continue(self, v: float) -> float:
        return self.c.lam_max * math.tanh(self.c.gamma * (self.c.tau_target - v))

    def run(self, problem: str, prompt: str, seed: int) -> dict:
        c, dec = self.c, self.cfg.decoding
        self.engine.reseed(seed)
        self.prm.reset(problem)
        st = self.engine.start(prompt)
        think_start = len(st.ids)
        seg = StreamingSegmenter(self.cfg.segment)

        lam = c.lam_init if c.enable_steering else 0.0
        accepted: list[str] = []
        candidates: list[str] = []
        logs: list[CheckpointLog] = []
        retries_problem, retries_step, k = 0, 0, 1
        temp = dec.temperature
        stop_reason = "budget"
        hint_tokens = 0
        n_revise = n_stop = repaired = 0
        pending_repair = False

        while len(st.ids) - think_start < dec.max_new_tokens:
            self.hooks.set_strength(lam if c.enable_steering else 0.0)
            ckpt = len(st.ids)
            t0 = time.perf_counter()
            budget = dec.max_new_tokens - (len(st.ids) - think_start)
            step, reason = self.engine.generate_step(st, seg, temp, dec.top_p, budget)
            gen_ms = (time.perf_counter() - t0) * 1000
            step_clean = step.replace("</think>", "")
            if not step_clean.strip():
                stop_reason = reason
                break

            t1 = time.perf_counter()
            v = self.prm.score_candidate(step_clean)
            prm_ms = (time.perf_counter() - t1) * 1000
            y_hat = probe_predict(self.assets, c.probe_layer, self.hooks.captured.get(c.probe_layer))
            cand = candidate_answer(step_clean)

            action, t2_status, t2_ms, hint = "CONTINUE", "-", 0.0, ""
            # ---- REVISE?
            if c.enable_revise and v < c.tau_rev and retries_step < c.max_retries_per_step \
                    and retries_problem < c.max_retries_per_problem and reason == "step":
                action = "REVISE"
                if self.tier2 is not None:
                    r = self.tier2.check(problem, accepted, step_clean)
                    t2_status, t2_ms, hint = r.status, r.ms, r.hint
                    if r.status in ("CONSISTENT", "CERTIFIED"):
                        action = "CONTINUE"          # Tier-2 overrules a Tier-1 false alarm
            # ---- STOP?
            if action == "CONTINUE" and c.enable_stop and v >= c.tau_stop and cand is not None:
                converged = (not c.require_answer_convergence) or any(_same(cand, p) for p in candidates)
                if converged:
                    action = "STOP"
                    if self.tier2 is not None:
                        r = self.tier2.check(problem, accepted, step_clean)
                        t2_status, t2_ms = r.status, t2_ms + r.ms
                        if r.status == "UNSAT":
                            action = "CONTINUE"

            logs.append(CheckpointLog(k, retries_step, action, round(v, 5), y_hat, round(lam, 5), round(temp, 3),
                                      len(st.ids) - ckpt, t2_status, round(t2_ms, 2), round(prm_ms, 2),
                                      round(gen_ms, 2), reason, cand, step_clean))

            if action == "REVISE":
                n_revise += 1
                retries_step += 1
                retries_problem += 1
                pending_repair = True
                self.engine.rewind(st, ckpt)
                if hint and c.use_hint:
                    hint_text = f"Wait, let me double-check that. {hint}\n\n"
                    before = len(st.ids)
                    self.engine.append_text(st, hint_text)
                    hint_tokens += len(st.ids) - before
                temp = min(1.2, dec.temperature + c.temp_bump * retries_step)
                lam = c.lam_rev if c.enable_steering else 0.0
                continue

            # accept the step
            if pending_repair:
                repaired += int(v >= c.tau_rev)
                pending_repair = False
            accepted.append(step_clean)
            self.prm.commit(step_clean)
            if cand is not None:
                candidates.append(cand)
            retries_step, temp, k = 0, dec.temperature, k + 1
            lam = self._lam_continue(v) if c.enable_steering else 0.0

            if action == "STOP":
                n_stop += 1
                stop_reason = "controller_stop"
                self.engine.append_text(st, "\n\n" if reason == "think_end" else THINK_CLOSE)
                break
            if reason in ("think_end", "eos", "budget"):
                stop_reason = reason
                if reason == "think_end":
                    self.engine.append_text(st, "\n\n")
                break

        # final answer (after </think>), unsteered
        self.hooks.set_strength(0.0)
        if stop_reason == "budget":
            self.engine.append_text(st, THINK_CLOSE)
        answer_text = ""
        if stop_reason != "eos":
            answer_text, _ = self.engine.generate_until(st, dec.temperature, dec.top_p, ANSWER_TOKENS)

        response = self.engine.text_since(st, think_start)
        return {
            "response": response,
            "answer_text": answer_text,
            "stop_reason": stop_reason,
            "policy_sampled_tokens": st.sampled_tokens,
            "policy_final_tokens": len(st.ids) - think_start,
            "policy_forward_tokens": st.forward_tokens,
            "rolled_back_tokens": st.rolled_back_tokens,
            "hint_tokens": hint_tokens,
            "prm_forward_tokens": self.prm.forward_tokens,
            "tier2_calls": sum(1 for l in logs if l.tier2_status != "-"),
            "translator_tokens": getattr(self.tier2, "translator_tokens", 0) if self.tier2 else 0,
            "n_checkpoints": len(logs),
            "n_revise": n_revise,
            "n_repaired": repaired,
            "n_stop": n_stop,
            "checkpoints": [asdict(l) for l in logs],
        }


def _same(a: str, b: str) -> bool:
    from .grading import is_equiv
    return a.strip() == b.strip() or is_equiv(a, b, timeout=2.0)
