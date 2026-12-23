"""Token-level generation with an explicit KV-cache, so the controller can stop, roll back and resume.

Invariant kept by every method: the cache holds exactly `ids`, and `logits` are the next-token logits
after the last id. Every forward pass is counted in `forward_tokens` (for FLOPs accounting); every
sampled token, including ones later rolled back, is counted in `sampled_tokens`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import DynamicCache

from .segment import StreamingSegmenter


@dataclass
class GenState:
    ids: list[int]
    cache: DynamicCache
    logits: torch.Tensor
    forward_tokens: int = 0
    sampled_tokens: int = 0
    rolled_back_tokens: int = 0
    events: list = field(default_factory=list)


class Engine:
    def __init__(self, model, tokenizer, seed: int = 0):
        self.model = model
        self.tok = tokenizer
        self.device = next(model.parameters()).device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.eos_ids = {tokenizer.eos_token_id}
        think_end = tokenizer.encode("</think>", add_special_tokens=False)
        self.think_end_id = think_end[0] if len(think_end) == 1 else None

    def reseed(self, seed: int):
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    @torch.no_grad()
    def _forward(self, new_ids: list[int], cache: DynamicCache) -> torch.Tensor:
        x = torch.tensor([new_ids], device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return out.logits[0, -1].float()

    def start(self, prompt: str) -> GenState:
        ids = self.tok.encode(prompt, add_special_tokens=False)
        cache = DynamicCache()
        logits = self._forward(ids, cache)
        return GenState(ids=list(ids), cache=cache, logits=logits, forward_tokens=len(ids))

    def append_text(self, st: GenState, text: str):
        new = self.tok.encode(text, add_special_tokens=False)
        if new:
            st.logits = self._forward(new, st.cache)
            st.ids.extend(new)
            st.forward_tokens += len(new)

    def rewind(self, st: GenState, n: int):
        """Truncate to the first n ids (KV-cache crop) and recompute the logits at position n-1."""
        if n >= len(st.ids):
            return
        st.rolled_back_tokens += len(st.ids) - n
        st.cache.crop(n - 1)
        st.ids = st.ids[:n]
        st.logits = self._forward([st.ids[-1]], st.cache)
        st.forward_tokens += 1

    def sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> tuple[int, float]:
        """Returns (token, probability of that token under the untempered distribution)."""
        probs_raw = torch.softmax(logits, dim=-1)
        if temperature <= 0:
            t = int(torch.argmax(logits))
            return t, float(probs_raw[t])
        probs = torch.softmax(logits / temperature, dim=-1).cpu()
        sorted_p, idx = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_p, 0) - sorted_p < top_p
        sorted_p = sorted_p * keep
        choice = torch.multinomial(sorted_p / sorted_p.sum(), 1, generator=self.gen)
        t = int(idx[choice])
        return t, float(probs_raw[t])

    def step(self, st: GenState, temperature: float, top_p: float) -> tuple[int, float]:
        t, p = self.sample(st.logits, temperature, top_p)
        st.logits = self._forward([t], st.cache)
        st.ids.append(t)
        st.forward_tokens += 1
        st.sampled_tokens += 1
        return t, p

    def generate_step(self, st: GenState, seg: StreamingSegmenter, temperature: float, top_p: float,
                      budget: int) -> tuple[str, str]:
        """Generate until the segmenter cuts a step, </think>, EOS, or the token budget runs out.

        Returns (step_text, reason) with reason in {"step", "think_end", "eos", "budget"}.
        """
        seg.reset()
        start = len(st.ids)
        reason = "budget"
        for _ in range(max(0, budget)):
            t, _ = self.step(st, temperature, top_p)
            if t in self.eos_ids:
                reason = "eos"
                break
            if self.think_end_id is not None and t == self.think_end_id:
                reason = "think_end"
                break
            seg.push(self.tok.decode([t]), 1)
            if seg.should_cut():
                reason = "step"
                break
        text = self.tok.decode(st.ids[start:], skip_special_tokens=False)
        return text, reason

    def generate_until(self, st: GenState, temperature: float, top_p: float, max_tokens: int,
                       stop_at_think_end: bool = False) -> tuple[str, str]:
        start = len(st.ids)
        reason = "budget"
        for _ in range(max(0, max_tokens)):
            t, _ = self.step(st, temperature, top_p)
            if t in self.eos_ids:
                reason = "eos"
                break
            if stop_at_think_end and self.think_end_id is not None and t == self.think_end_id:
                reason = "think_end"
                break
        return self.tok.decode(st.ids[start:], skip_special_tokens=True), reason

    def text_since(self, st: GenState, start: int) -> str:
        return self.tok.decode(st.ids[start:], skip_special_tokens=True)
