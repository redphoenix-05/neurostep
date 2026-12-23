"""Baselines B1-B5, all on the SAME engine as the controller so tokens and FLOPs are comparable.

B1 vanilla       plain decoding until EOS; at max_new_tokens it gets the same forced answer as the controller
B2 static_steer  constant lambda on the reasoning-strength direction (Sheng et al., NeurIPS 2025)
B3 nothink       ASRR zero-shot prefix "Okay, I think I have finished thinking.\\n</think>"
B4 budget_force  s1-style: force </think> after `budget_tokens` thinking tokens
B5 conf_exit     DEER/DeepConf-style: at each checkpoint, elicit a trial answer greedily; stop when its
                 mean token probability >= conf_threshold (trial tokens are counted as compute)
B6 (PRM best-of-N at equal compute) is computed offline from B1 samples: scripts/rerank_bestofn.py
"""
from __future__ import annotations

import time

from .config import ExperimentConfig
from .engine import Engine
from .models import LayerHooks
from .segment import StreamingSegmenter

THINK_CLOSE = "\n</think>\n\n"
NOTHINK_PREFIX = "Okay, I think I have finished thinking.\n</think>\n\n"
TRIAL_SUFFIX = "\n</think>\n\n**Final Answer**\n\\boxed{"
ANSWER_TOKENS = 1024


def _result(engine: Engine, st, start: int, stop_reason: str, extra=None) -> dict:
    out = {
        "response": engine.text_since(st, start),
        "stop_reason": stop_reason,
        "policy_sampled_tokens": st.sampled_tokens,
        "policy_final_tokens": len(st.ids) - start,
        "policy_forward_tokens": st.forward_tokens,
        "rolled_back_tokens": st.rolled_back_tokens,
        "prm_forward_tokens": 0,
    }
    out.update(extra or {})
    return out


def run_baseline(cfg: ExperimentConfig, engine: Engine, hooks: LayerHooks, prompt: str, seed: int) -> dict:
    dec = cfg.decoding
    engine.reseed(seed)
    m = cfg.method
    hooks.set_strength(cfg.static_lambda if m == "static_steer" else 0.0)
    t0 = time.perf_counter()

    if m in ("vanilla", "static_steer"):
        st = engine.start(prompt)
        start = len(st.ids)
        # Same end-of-budget protocol as the controller: max_new_tokens for thinking, then ANSWER_TOKENS
        # for the answer, with </think> forced if the budget ran out (stop_reason stays "budget").
        _, reason = engine.generate_until(st, dec.temperature, dec.top_p, dec.max_new_tokens, stop_at_think_end=True)
        if reason == "budget":
            engine.append_text(st, THINK_CLOSE)
        if reason != "eos":
            engine.generate_until(st, dec.temperature, dec.top_p, ANSWER_TOKENS)
        res = _result(engine, st, start, "budget" if reason == "budget" else "eos")

    elif m == "nothink":
        st = engine.start(prompt + NOTHINK_PREFIX)
        start = len(st.ids)
        _, reason = engine.generate_until(st, dec.temperature, dec.top_p, ANSWER_TOKENS * 4)
        res = _result(engine, st, start, reason)

    elif m == "budget_force":
        st = engine.start(prompt)
        start = len(st.ids)
        _, reason = engine.generate_until(st, dec.temperature, dec.top_p, cfg.budget_tokens, stop_at_think_end=True)
        if reason == "budget":
            engine.append_text(st, THINK_CLOSE)
        if reason != "eos":
            _, reason2 = engine.generate_until(st, dec.temperature, dec.top_p, ANSWER_TOKENS)
        res = _result(engine, st, start, "forced" if reason == "budget" else reason)

    elif m == "conf_exit":
        st = engine.start(prompt)
        start = len(st.ids)
        seg = StreamingSegmenter(cfg.segment)
        trial_tokens, n_trials, stop_reason = 0, 0, "budget"
        while len(st.ids) - start < dec.max_new_tokens:
            step, reason = engine.generate_step(st, seg, dec.temperature, dec.top_p,
                                                dec.max_new_tokens - (len(st.ids) - start))
            if reason != "step":
                stop_reason = reason
                break
            # trial answer, greedy, then roll back
            ckpt = len(st.ids)
            engine.append_text(st, TRIAL_SUFFIX)
            probs, closed, depth = [], False, 1          # we are inside "\boxed{"
            for _ in range(32):
                t, p = engine.step(st, 0.0, 1.0)
                probs.append(p)
                piece = engine.tok.decode([t])
                depth += piece.count("{") - piece.count("}")
                if depth <= 0:
                    closed = True
                    break
            trial_tokens += len(st.ids) - ckpt
            n_trials += 1
            conf = sum(probs) / max(1, len(probs))
            if conf >= cfg.conf_threshold and closed:
                stop_reason = "confident_exit"
                break                                  # keep the trial answer as the final answer
            engine.rewind(st, ckpt)
        if stop_reason == "budget":
            engine.append_text(st, THINK_CLOSE)
        if stop_reason in ("budget", "think_end"):
            engine.generate_until(st, dec.temperature, dec.top_p, ANSWER_TOKENS)
        res = _result(engine, st, start, stop_reason, {"trial_tokens": trial_tokens, "n_trials": n_trials})
    else:
        raise ValueError(f"unknown baseline {m}")

    res["wall_s"] = round(time.perf_counter() - t0, 3)
    return res
