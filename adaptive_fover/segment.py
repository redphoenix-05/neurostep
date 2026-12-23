"""Step segmentation for long <think> traces.

Rule (identical online and offline, so the Tier-1 study and the controller see the same steps):
  * a step may end only at a paragraph break ("\\n\\n");
  * it ends there once it holds >= m tokens (min_tokens), OR it contains a closed \\boxed{...};
  * a step is force-cut after M tokens (max_tokens) even without a paragraph break.
"""
from __future__ import annotations

from typing import Callable

from .config import SegmentConfig
from .grading import has_closed_boxed


def approx_tokens(text: str) -> int:
    return max(1, round(len(text) / 3.6))


class StreamingSegmenter:
    """Feed decoded text piece by piece; `should_cut()` says when the current step is complete."""

    def __init__(self, cfg: SegmentConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.text = ""
        self.n_tokens = 0

    def push(self, piece: str, n_new_tokens: int = 1):
        self.text += piece
        self.n_tokens += n_new_tokens

    def should_cut(self) -> bool:
        if self.n_tokens >= self.cfg.max_tokens:
            return True
        if not self.text.endswith("\n\n"):
            return False
        if self.n_tokens >= self.cfg.min_tokens:
            return True
        return self.cfg.split_on_boxed and has_closed_boxed(self.text)


def segment_text(text: str, cfg: SegmentConfig, count_tokens: Callable[[str], int] = approx_tokens) -> list[str]:
    """Offline version of the same rule, for already-generated traces."""
    def split_long(piece: str) -> list[str]:
        n = count_tokens(piece)
        if n <= cfg.max_tokens:
            return [piece]
        size = max(1, int(len(piece) * cfg.max_tokens / n))
        return [piece[i:i + size] for i in range(0, len(piece), size)]

    paragraphs = text.split("\n\n")
    steps, cur, cur_tok = [], "", 0
    for i, para in enumerate(paragraphs):
        piece = para + ("\n\n" if i < len(paragraphs) - 1 else "")
        for chunk in split_long(piece):
            t = count_tokens(chunk)
            if cur and cur_tok + t > cfg.max_tokens:
                steps.append(cur)
                cur, cur_tok = "", 0
            cur += chunk
            cur_tok += t
            if chunk.endswith("\n\n") and (cur_tok >= cfg.min_tokens or
                                           (cfg.split_on_boxed and has_closed_boxed(cur))):
                steps.append(cur)
                cur, cur_tok = "", 0
    if cur.strip():
        steps.append(cur)
    return [s for s in steps if s.strip()]
