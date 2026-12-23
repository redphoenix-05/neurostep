"""Model loading, steering vectors, the reasoning-budget probe, and layer hooks.

Steering and hidden-state capture use forward PRE-hooks on the decoder layers, so they work across
transformers versions (the original SteerQwen2DecoderLayer targets transformers 4.48).
Hook on layer i sees hidden_states[i] = the residual stream *entering* layer i, which is exactly the
representation `2. LRM-plans-CoT/embed.py` saved as embeds_i.npy and the probe was trained on.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from . import LRM_PLANS_DIR


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    if name == "bfloat16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        print("[models] this GPU has no bfloat16 support (e.g. T4, P100, GTX 16xx); using float16")
        return torch.float16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_model_and_tokenizer(name: str, device: str = "auto", dtype: str = "bfloat16", load_in_4bit: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = resolve_device(device)
    kwargs = {"dtype": resolve_dtype(dtype, device)}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kwargs["dtype"])
        kwargs["device_map"] = {"": 0}
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not load_in_4bit:
        model.to(device)
    model.eval()
    return model, tok


def decoder_layers(model):
    return model.model.layers


# ----------------------------------------------------------------------------- steering + probe assets
@dataclass
class SteeringAssets:
    vectors: Optional[torch.Tensor]        # [n_vec, d]; vector i is added at the input of layer i
    probe_coef: Optional[np.ndarray]       # [n_layers+1, d]
    probe_intercept: Optional[np.ndarray]  # [n_layers+1]
    source: str = ""


def load_steering_assets(model_name: str, asset_dir: Optional[str] = None) -> SteeringAssets:
    """Loads mean_steering_vectors.npy + regression_coef.npy produced by 2. LRM-plans-CoT/AnalyzeOneModel.py.

    The files shipped in assets/ are the ORIGINAL AUTHORS' release. The RQ1 study should regenerate them;
    point `asset_dir` at the regenerated folder once that is done.
    """
    short = model_name.split("/")[-1]
    base = asset_dir or os.path.join(LRM_PLANS_DIR, "assets", "MATH", short)
    vec_path = os.path.join(base, "mean_steering_vectors.npy")
    reg_path = os.path.join(base, "regression_coef.npy")
    vectors = torch.from_numpy(np.load(vec_path)).float() if os.path.exists(vec_path) else None
    coef = intercept = None
    if os.path.exists(reg_path):
        reg = np.load(reg_path, allow_pickle=True).item()
        coef = np.stack([np.asarray(c, dtype=np.float32) for c in reg["coef"]])
        intercept = np.asarray(reg["intercept"], dtype=np.float32)
    return SteeringAssets(vectors, coef, intercept, base)


class LayerHooks:
    """Adds lambda * v_i to the residual stream entering layer i, and records last-token hidden states."""

    def __init__(self, model, vectors: Optional[torch.Tensor], steer_from_layer: int = 1,
                 capture_layers: Optional[list[int]] = None):
        self.model = model
        self.layers = decoder_layers(model)
        self.n_layers = len(self.layers)
        self.lam = 0.0
        self.enabled = vectors is not None
        self.steer_from = steer_from_layer
        dev = next(model.parameters()).device
        self.vectors = vectors.to(dev) if vectors is not None else None
        self.capture_layers = set(capture_layers or [])
        self.captured: dict[int, torch.Tensor] = {}
        self._handles = [layer.register_forward_pre_hook(self._make_hook(i), with_kwargs=True)
                         for i, layer in enumerate(self.layers)]

    def set_strength(self, lam: float):
        self.lam = float(lam)

    def _make_hook(self, i: int):
        def hook(module, args, kwargs):
            if args:
                hs = args[0]
            else:
                hs = kwargs["hidden_states"]
            if i in self.capture_layers:
                self.captured[i] = hs[:, -1, :].detach().float().cpu()
            if (self.enabled and self.lam != 0.0 and i >= self.steer_from
                    and self.vectors is not None and i < self.vectors.shape[0]):
                hs = hs + self.lam * self.vectors[i].to(hs.dtype)
                if args:
                    args = (hs,) + tuple(args[1:])
                else:
                    kwargs = dict(kwargs, hidden_states=hs)
            return args, kwargs
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def probe_predict(assets: SteeringAssets, layer: int, h: torch.Tensor) -> Optional[float]:
    """Reasoning-strength probe y_hat = h^T w + b (predicted total reasoning tokens, Sheng et al.)."""
    if assets.probe_coef is None or h is None:
        return None
    w = assets.probe_coef[layer]
    return float(h.reshape(-1).numpy() @ w + assets.probe_intercept[layer])
