"""Experiment configuration. One YAML file per experiment; every field is copied into the results folder."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DecodingConfig:
    temperature: float = 0.6          # DeepSeek-R1 recommended
    top_p: float = 0.95
    max_new_tokens: int = 32768
    num_samples: int = 8              # 16 for AIME
    seeds: list[int] = field(default_factory=lambda: list(range(8)))


@dataclass
class SegmentConfig:
    min_tokens: int = 48              # m: merge paragraphs until a step has >= m tokens
    max_tokens: int = 512             # M: force a checkpoint at least every M tokens
    split_on_boxed: bool = True       # checkpoint as soon as a closed \boxed{...} appears


@dataclass
class ControllerConfig:
    # Tier-1 thresholds (tune on the dev split ONLY)
    tau_rev: float = 0.35
    tau_stop: float = 0.90
    tau_target: float = 0.70
    # Rolling steering: lambda_k = lam_max * tanh(gamma * (tau_target - v_k))
    lam_init: float = 0.0
    lam_max: float = 0.15
    gamma: float = 4.0
    lam_rev: float = 0.10
    steer_layer_start: int = 1        # layer 0 is never steered (as in Sheng et al.)
    # REVISE
    max_retries_per_step: int = 2
    max_retries_per_problem: int = 6
    temp_bump: float = 0.2
    use_hint: bool = True
    # STOP
    require_answer_convergence: bool = True
    # Components on/off (ablations)
    enable_steering: bool = True
    enable_stop: bool = True
    enable_revise: bool = True
    enable_tier2: bool = False
    random_prm: bool = False          # control: replace v_k by a random score
    random_prm_scores: Optional[str] = "data/random_control_scores.json"  # real scores to draw from
    # Probe (RQ1 / logging)
    probe_layer: int = 14


@dataclass
class ExperimentConfig:
    exp_id: str = "debug"
    method: str = "vanilla"           # vanilla | static_steer | nothink | budget_force | conf_exit | prm_bestofn | adaptive
    policy_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    prm_model: str = "ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026"
    translator_model: Optional[str] = None   # Tier-2 code model (e.g. Qwen/Qwen2.5-Coder-7B-Instruct)
    dataset: str = "math500"
    split_limit: Optional[int] = None         # run on the first N problems (cost measurement / debugging)
    split_offset: int = 0                     # skip the first K problems (lets two GPUs run disjoint blocks)
    device: str = "auto"
    dtype: str = "bfloat16"
    prm_load_in_4bit: bool = False
    policy_load_in_4bit: bool = False
    # baseline knobs
    static_lambda: float = 0.0
    budget_tokens: int = 4096
    conf_threshold: float = 0.95
    bestofn_n: int = 4
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls, data: dict[str, Any]):
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    for key, value in (data or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        sub = {"decoding": DecodingConfig, "segment": SegmentConfig, "controller": ControllerConfig}.get(key)
        kwargs[key] = _build(sub, value) if sub and cls is ExperimentConfig else value
    return cls(**kwargs)


def load_config(path: str | Path, overrides: Optional[dict[str, Any]] = None) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for dotted, value in (overrides or {}).items():
        node = data
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return _build(ExperimentConfig, data)


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse CLI overrides like ['controller.tau_rev=0.3', 'split_limit=50']."""
    out = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        out[key] = yaml.safe_load(raw)
    return out
