"""Builds the objects an experiment needs and runs one benchmark end to end."""
from __future__ import annotations

import json
import time

from tqdm import tqdm

from . import PACKAGE_ROOT
from .baselines import run_baseline
from .config import ExperimentConfig
from .controller import AdaptiveController
from .data import build_prompt, load_benchmark
from .engine import Engine
from .grading import grade_response
from .metrics import PARAMS, bootstrap_ci, flops, per_problem_accuracy
from .models import LayerHooks, load_model_and_tokenizer, load_steering_assets
from .prm import FoVerPRM, RandomPRM
from .runio import RunWriter
from .tier2 import LLMTranslator, Tier2

BASELINES = {"vanilla", "static_steer", "nothink", "budget_force", "conf_exit"}


def build_policy(cfg: ExperimentConfig):
    model, tok = load_model_and_tokenizer(cfg.policy_model, cfg.device, cfg.dtype, cfg.policy_load_in_4bit)
    assets = load_steering_assets(cfg.policy_model)
    hooks = LayerHooks(model, assets.vectors, steer_from_layer=cfg.controller.steer_layer_start,
                       capture_layers=[cfg.controller.probe_layer])
    return model, tok, hooks, assets


def build_prm(cfg: ExperimentConfig, policy_model=None, policy_tok=None):
    if cfg.controller.random_prm:
        # The control must trigger REVISE/STOP as often as the real verifier does, so it draws from the
        # real verifier's scores. (Runs before 2026-12-24 used Beta(8,1), which never triggered REVISE.)
        path = PACKAGE_ROOT / cfg.controller.random_prm_scores
        return RandomPRM(seed=0, empirical=json.loads(path.read_text(encoding="utf-8"))["scores"])
    if cfg.prm_model == cfg.policy_model and policy_model is not None:
        return FoVerPRM(policy_model, policy_tok)
    model, tok = load_model_and_tokenizer(cfg.prm_model, cfg.device, cfg.dtype, cfg.prm_load_in_4bit)
    return FoVerPRM(model, tok)


def build_tier2(cfg: ExperimentConfig):
    if not cfg.controller.enable_tier2:
        return None
    translator = None
    if cfg.translator_model:
        m, t = load_model_and_tokenizer(cfg.translator_model, cfg.device, cfg.dtype, load_in_4bit=cfg.prm_load_in_4bit)
        translator = LLMTranslator(m, t)
    return Tier2(translator)


def run_experiment(cfg: ExperimentConfig) -> dict:
    writer = RunWriter(cfg.exp_id, cfg.to_dict())
    problems = load_benchmark(cfg.dataset, cfg.split_limit, cfg.split_offset)
    model, tok, hooks, assets = build_policy(cfg)
    engine = Engine(model, tok)
    controller = None
    if cfg.method == "adaptive":
        prm = build_prm(cfg, model, tok)
        controller = AdaptiveController(cfg, engine, hooks, prm, assets, build_tier2(cfg))
    elif cfg.method not in BASELINES:
        raise ValueError(f"unknown method {cfg.method}")

    seeds = cfg.decoding.seeds[: cfg.decoding.num_samples]
    todo = [(p, s) for p in problems for s in seeds if not writer.is_done(p["id"], s)]
    print(f"[{cfg.exp_id}] {len(problems)} problems x {len(seeds)} samples; {len(todo)} to run "
          f"({len(problems) * len(seeds) - len(todo)} already done)")
    for p, seed in tqdm(todo, desc=cfg.exp_id):
        prompt = build_prompt(tok, p["problem"])
        t0 = time.perf_counter()
        if controller is not None:
            res = controller.run(p["problem"], prompt, seed)
        else:
            res = run_baseline(cfg, engine, hooks, prompt, seed)
        res["wall_s"] = round(time.perf_counter() - t0, 3)
        pred, ok = grade_response(res["response"], p["answer"])
        writer.write({"id": p["id"], "seed": seed, "gold": p["answer"], "pred": pred, "correct": ok,
                      "level": p.get("level"), **res})
    metrics = summarise_records(writer.records(), cfg)
    writer.write_metrics(metrics)
    return metrics


def summarise_records(records: list[dict], cfg: ExperimentConfig) -> dict:
    import numpy as np
    if not records:
        return {}
    acc = per_problem_accuracy(records)
    mean, lo, hi = bootstrap_ci(np.array(list(acc.values())))
    n_pol = PARAMS.get(cfg.policy_model, 0.0)
    n_prm = PARAMS.get(cfg.prm_model, 0.0) if cfg.method == "adaptive" and not cfg.controller.random_prm else 0.0
    n_tr = PARAMS.get(cfg.translator_model or "", 0.0)
    out = {
        "exp_id": cfg.exp_id, "method": cfg.method, "dataset": cfg.dataset,
        "n_problems": len(acc), "n_records": len(records),
        "accuracy": mean, "accuracy_ci95": [lo, hi],
        "policy_tokens_sampled_mean": float(np.mean([r["policy_sampled_tokens"] for r in records])),
        "policy_tokens_final_mean": float(np.mean([r["policy_final_tokens"] for r in records])),
        "tflops_mean": float(np.mean([flops(r, n_pol, n_prm, n_tr) for r in records]) / 1e12),
        "wall_s_mean": float(np.mean([r["wall_s"] for r in records])),
    }
    if cfg.method == "adaptive":
        for key in ("n_checkpoints", "n_revise", "n_repaired", "n_stop", "tier2_calls", "rolled_back_tokens"):
            out[f"{key}_mean"] = float(np.mean([r.get(key, 0) for r in records]))
        stopped = [r for r in records if r["stop_reason"] == "controller_stop"]
        out["false_stop_rate"] = float(np.mean([not r["correct"] for r in stopped])) if stopped else None
    levels = {}
    for r in records:
        if r.get("level"):
            levels.setdefault(r["level"], []).append(float(r["correct"]))
    if levels:
        out["accuracy_by_level"] = {k: float(np.mean(v)) for k, v in sorted(levels.items())}
    return out
