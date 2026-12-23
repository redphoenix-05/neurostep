"""Tier-1: FoVer-PRM step scoring, incremental.

Input format is copied verbatim from `1. FoVer/src/prm/preprocessing.py` (including the "Sotluion"
typo, which is what the released PRMs were trained on). The score of a step is
softmax([logit("incorrect"), logit("correct")])[1] at the assistant position that answers that step,
the same rule as `extract_fover_scores` in `1. FoVer/src/prm/postprocessing.py`.

Incremental scoring: the PRM keeps its own KV-cache over the conversation so far and only processes
the tokens that changed (common-prefix reuse). `tests/test_prm.py` checks this equals full rescoring.
"""
from __future__ import annotations

import random
from typing import Optional

import torch
from transformers import DynamicCache

FIRST_STEP_TEMPLATE = """** Problem **
{problem}

** Task **
Your task is to evaluate the accuracy of each step in the provided solution to the above question. For each step, respond with "correct" if the reasoning is logically valid and mathematically sound, or if the step is a general statement or transition that does not contain reasoning. Respond with "incorrect" if the step includes any errors or flawed logic.

** Sotluion **
{first_step}"""


def fover_conversation(problem: str, steps: list[str]) -> list[dict]:
    """Conversation up to (and including) the user turn of the LAST step; earlier steps get dummy 'correct'."""
    conv = []
    for i, step in enumerate(steps):
        content = FIRST_STEP_TEMPLATE.format(problem=problem, first_step=step) if i == 0 else step
        conv.append({"role": "user", "content": content})
        if i < len(steps) - 1:
            conv.append({"role": "assistant", "content": "correct"})
    return conv


class FoVerPRM:
    def __init__(self, model, tokenizer, max_context: int = 16384):
        self.model = model
        self.tok = tokenizer
        self.device = next(model.parameters()).device
        self.pos_id = tokenizer.encode("correct", add_special_tokens=False)[0]
        self.neg_id = tokenizer.encode("incorrect", add_special_tokens=False)[0]
        self.max_context = max_context
        self.reset("")

    # ------------------------------------------------------------------ state
    def reset(self, problem: str):
        self.problem = problem
        self.steps: list[str] = []
        self.cache = DynamicCache()
        self.cached_ids: list[int] = []
        self.forward_tokens = 0

    def commit(self, step: str):
        self.steps.append(step.strip())

    # ------------------------------------------------------------------ scoring
    def _ids_for(self, steps: list[str]) -> list[int]:
        conv = fover_conversation(self.problem, steps)
        out = self.tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True)
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        return list(out)

    @torch.no_grad()
    def _score_ids(self, ids: list[int]) -> float:
        # longest common prefix with what is cached; keep at least one token to recompute logits
        n = 0
        lim = min(len(ids), len(self.cached_ids)) - 1
        while n < lim and ids[n] == self.cached_ids[n]:
            n += 1
        if n < len(self.cached_ids):
            self.cache.crop(n)
        new = ids[n:]
        x = torch.tensor([new], device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.forward_tokens += len(new)
        self.cached_ids = list(ids)
        logits = out.logits[0, -1].float()
        pair = torch.stack([logits[self.neg_id], logits[self.pos_id]])
        return float(torch.softmax(pair, dim=0)[1])

    def score_candidate(self, step: str) -> float:
        """Score a new step given the committed ones, without committing it."""
        steps = self.steps + [step.strip()]
        ids = self._ids_for(steps)
        if len(ids) > self.max_context:          # keep the problem + the most recent steps
            keep = list(steps)
            while len(ids) > self.max_context and len(keep) > 2:
                keep = [keep[0]] + keep[2:]
                ids = self._ids_for(keep)
        return self._score_ids(ids)

    def score_trace(self, problem: str, steps: list[str]) -> list[float]:
        """Offline: score every step of a finished solution (used by the Tier-1 study)."""
        self.reset(problem)
        scores = []
        for s in steps:
            scores.append(self.score_candidate(s))
            self.commit(s)
        return scores

    @torch.no_grad()
    def score_trace_full(self, problem: str, steps: list[str]) -> list[float]:
        """Reference implementation without caching (used only by tests)."""
        scores = []
        for k in range(1, len(steps) + 1):
            conv = fover_conversation(problem, [s.strip() for s in steps[:k]])
            ids = self.tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            x = torch.tensor([list(ids)], device=self.device)
            logits = self.model(input_ids=x).logits[0, -1].float()
            pair = torch.stack([logits[self.neg_id], logits[self.pos_id]])
            scores.append(float(torch.softmax(pair, dim=0)[1]))
        return scores


class RandomPRM:
    """Control condition: random scores drawn from an empirical score distribution (or Beta(8,1))."""

    def __init__(self, seed: int = 0, empirical: Optional[list[float]] = None):
        self.rng = random.Random(seed)
        self.empirical = empirical
        self.forward_tokens = 0
        self.steps: list[str] = []

    def reset(self, problem: str):
        self.steps = []

    def commit(self, step: str):
        self.steps.append(step)

    def score_candidate(self, step: str) -> float:
        if self.empirical:
            return self.rng.choice(self.empirical)
        return self.rng.betavariate(8, 1)
