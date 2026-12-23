"""Benchmark loading and frozen dev/test splits.

Every problem is a dict: {"id", "problem", "answer", "level" (optional), "source"}.
Thresholds are tuned on `dev` only. `dev` is drawn from MATH (Levels 3-5) with every MATH500
problem removed, so it never overlaps the test set.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Optional

from . import LRM_PLANS_DIR, PACKAGE_ROOT
from .grading import extract_boxed

QUESTIONS = LRM_PLANS_DIR / "Data" / "Questions"
CUSTOM = PACKAGE_ROOT / "data" / "custom"
SPLITS = PACKAGE_ROOT / "data" / "splits"

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def _read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def _norm_answer(ans) -> str:
    if isinstance(ans, list):
        ans = ans[0] if ans else ""
    s = str(ans).strip()
    if s.startswith("$") and s.endswith("$"):
        s = s.strip("$").strip()
    return s


def load_math500() -> list[dict]:
    rows = _read_json(QUESTIONS / "MATH500.json")
    return [{"id": f"math500_{i}", "problem": r["problem"], "answer": _norm_answer(r["answer"]),
             "level": r.get("level"), "type": r.get("type"), "source": "MATH500"} for i, r in enumerate(rows)]


def load_aime2024() -> list[dict]:
    rows = _read_json(QUESTIONS / "AIME2024.json")
    return [{"id": f"aime2024_{r['ID']}", "problem": r["problem"], "answer": _norm_answer(r["answer"]),
             "source": "AIME2024"} for r in rows]


def load_olympiadbench() -> list[dict]:
    """Text-only, single-answer OlympiadBench maths problems (multi-answer items dropped)."""
    rows = _read_json(QUESTIONS / "OlympiadBench.json")
    out = []
    for r in rows:
        if r.get("is_multiple_answer"):
            continue
        problem = (r.get("context") + "\n\n" if r.get("context") else "") + r["problem"]
        out.append({"id": f"olymp_{r['id']}", "problem": problem, "answer": _norm_answer(r["answer"]),
                    "source": "OlympiadBench"})
    return out


def load_dev(n: int = 300, seed: int = 0) -> list[dict]:
    """MATH Levels 3-5, disjoint from MATH500; answer = last \\boxed{} of the reference solution."""
    test_problems = {p["problem"].strip() for p in load_math500()}
    rows = _read_json(QUESTIONS / "math.json")
    pool = []
    for i, r in enumerate(rows):
        if r.get("level") not in ("Level 3", "Level 4", "Level 5"):
            continue
        if r["problem"].strip() in test_problems:
            continue
        ans = extract_boxed(r["solution"])
        if not ans:
            continue
        pool.append({"id": f"mathdev_{i}", "problem": r["problem"], "answer": ans,
                     "level": r["level"], "source": "MATH-dev"})
    random.Random(seed).shuffle(pool)
    return pool[:n]


def load_custom(name: str) -> list[dict]:
    """Any file data/custom/<name>.json(l) with fields problem + answer (e.g. aime2025, aime2026, hmmt2025)."""
    for ext in (".jsonl", ".json"):
        path = CUSTOM / f"{name}{ext}"
        if path.exists():
            rows = _read_json(path)
            return [{"id": f"{name}_{r.get('id', i)}", "problem": r["problem"],
                     "answer": _norm_answer(r["answer"]), "source": name} for i, r in enumerate(rows)]
    raise FileNotFoundError(f"Put {name}.jsonl (fields: problem, answer) in {CUSTOM}")


LOADERS = {
    "math500": load_math500,
    "aime2024": load_aime2024,
    "olympiadbench": load_olympiadbench,
    "dev": load_dev,
}


def load_benchmark(name: str, limit: Optional[int] = None, offset: int = 0) -> list[dict]:
    rows = LOADERS[name]() if name in LOADERS else load_custom(name)
    rows = rows[offset:] if offset else rows
    return rows[:limit] if limit else rows


def build_prompt(tokenizer, problem: str) -> str:
    """R1-style chat prompt; guarantees the assistant turn opens with '<think>\\n'."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{problem}\n{PROMPT_SUFFIX}"}],
        tokenize=False, add_generation_prompt=True)
    if not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    return text


def freeze_splits(names=("dev", "math500", "aime2024", "olympiadbench")) -> dict[str, str]:
    """Write id lists + a content hash so the exact splits can be cited and re-checked."""
    SPLITS.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in names:
        rows = load_benchmark(name)
        ids = [r["id"] for r in rows]
        digest = hashlib.sha256("".join(r["id"] + r["problem"] + r["answer"] for r in rows).encode()).hexdigest()[:16]
        with open(SPLITS / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump({"name": name, "n": len(ids), "sha256_16": digest, "ids": ids}, f, indent=1)
        manifest[name] = f"{len(ids)} problems, hash {digest}"
    return manifest
