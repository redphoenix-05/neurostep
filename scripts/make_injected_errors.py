"""Verifier study (b): build planted-error pairs from CORRECT R1 traces.

Input: a generations.jsonl from a vanilla run on the dev split, e.g.
  results/b1_vanilla_1p5b_dev/generations.jsonl
For each correct trace: segment the <think> part, pick a step k in the middle half that contains a
number, perturb it once (change a number / flip + and - / swap * and +), and save the pair
  steps_clean = steps[:k+1], steps_error = steps[:k] + [perturbed step k].
The step label is known: steps[:k] correct, perturbed step k wrong, clean step k assumed correct.

  python scripts/make_injected_errors.py results/b1_vanilla_1p5b_dev/generations.jsonl --n 300
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_fover import PACKAGE_ROOT  # noqa: E402
from adaptive_fover.config import SegmentConfig  # noqa: E402
from adaptive_fover.data import load_benchmark  # noqa: E402
from adaptive_fover.segment import segment_text  # noqa: E402

NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")


def perturb(step: str, rng: random.Random):
    kinds = ["number", "sign", "op"]
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "number":
            nums = list(NUM.finditer(step))
            if nums:
                m = rng.choice(nums)
                old = m.group(1)
                val = float(old) if "." in old else int(old)
                new = val + rng.choice([1, 2, 3, -1, -2]) if val > 3 else val * 2 + 1
                new_s = str(round(new, 6) if isinstance(new, float) else new)
                if new_s != old:
                    return step[:m.start(1)] + new_s + step[m.end(1):], f"number {old}->{new_s}"
        if kind == "sign":
            idx = [i for i, ch in enumerate(step) if ch in "+-" and 0 < i < len(step) - 1 and step[i - 1] == " "]
            if idx:
                i = rng.choice(idx)
                return step[:i] + ("-" if step[i] == "+" else "+") + step[i + 1:], "sign flip"
        if kind == "op":
            if "\\times" in step:
                return step.replace("\\times", "+", 1), "times->plus"
            if " * " in step:
                return step.replace(" * ", " + ", 1), "times->plus"
    return None, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("generations")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="dev")
    ap.add_argument("--out", default=str(PACKAGE_ROOT / "data" / "injected_errors.jsonl"))
    args = ap.parse_args()

    problems = {p["id"]: p for p in load_benchmark(args.dataset)}
    rng = random.Random(args.seed)
    cfg = SegmentConfig()
    recs = [json.loads(l) for l in open(args.generations, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r["correct"] and "</think>" in r["response"]]
    seen, out = set(), []
    rng.shuffle(recs)
    for r in recs:
        if r["id"] in seen or r["id"] not in problems:
            continue
        think = r["response"].split("</think>")[0]
        steps = segment_text(think, cfg)
        if len(steps) < 4:
            continue
        cand = [k for k in range(len(steps) // 4, max(len(steps) // 4 + 1, 3 * len(steps) // 4)) if NUM.search(steps[k])]
        if not cand:
            continue
        k = rng.choice(cand)
        bad, kind = perturb(steps[k], rng)
        if bad is None:
            continue
        out.append({"id": r["id"], "seed": r["seed"], "problem": problems[r["id"]]["problem"], "k": k,
                    "perturbation": kind, "steps_clean": steps[:k + 1], "steps_error": steps[:k] + [bad]})
        seen.add(r["id"])
        if len(out) >= args.n:
            break
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} pairs to {args.out} (from {len(recs)} correct traces)")
