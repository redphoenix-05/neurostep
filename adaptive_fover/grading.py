"""Answer extraction and grading.

Uses Hugging Face `math-verify` with its multiprocessing timeouts disabled (they crash on Windows),
plus a thread-based timeout. Falls back to normalised string match.
NOTE: `3. efficient-reasoning/utils/grader.py` returns False for \\frac{1}{2} vs 0.5 on this machine
(ANTLR version clash), so it is NOT used.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import re
from typing import Optional

logging.getLogger("math_verify").setLevel(logging.ERROR)
_POOL = cf.ThreadPoolExecutor(max_workers=2)


def extract_boxed(text: str) -> Optional[str]:
    """Content of the LAST \\boxed{...} (or \\fbox{...}), with nested braces handled."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth, start = 0, i
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j].strip()
    return None


def has_closed_boxed(text: str) -> bool:
    return extract_boxed(text) is not None


def _normalise(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\(left|right|!|,|;|:)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    s = s.rstrip(".")
    if re.fullmatch(r"-?0*\d+", s):
        s = str(int(s))
    return s


def _mv(gold: str, pred: str) -> bool:
    from math_verify import parse, verify
    g = parse(f"${gold}$", parsing_timeout=None)
    p = parse(f"${pred}$", parsing_timeout=None)
    return bool(verify(g, p, timeout_seconds=None))


def is_equiv(pred: Optional[str], gold: str, timeout: float = 5.0) -> bool:
    if pred is None or pred == "":
        return False
    if _normalise(pred) == _normalise(gold):
        return True
    try:
        return _POOL.submit(_mv, gold, pred).result(timeout=timeout)
    except Exception:
        return False


def grade_response(response: str, gold: str) -> tuple[Optional[str], bool]:
    """Grade the text AFTER </think> when present (the final answer), else the whole response."""
    answer_part = response.split("</think>")[-1] if "</think>" in response else response
    pred = extract_boxed(answer_part) or extract_boxed(response)
    return pred, is_equiv(pred, gold)
