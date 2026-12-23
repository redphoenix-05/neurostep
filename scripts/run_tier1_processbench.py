"""Verifier study (a): score ProcessBench with a PRM; report ProcessBench F1, step AUROC and recall at FAR<=0.15.

  python scripts/run_tier1_processbench.py --prm ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026 --splits gsm8k math olympiadbench omnimath
  python scripts/run_tier1_processbench.py --prm ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026 --limit 20   # cost check

The decision threshold is chosen on even-indexed samples and evaluated on odd-indexed ones (no test tuning).
Only steps up to and including the first error carry labels (later steps are excluded).
Note: only FoVer-format PRMs are supported by FoVerPRM; a different PRM (e.g. Qwen2.5-Math-PRM-7B)
needs its own scoring wrapper (its model card gives the format).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from adaptive_fover import RESULTS_DIR  # noqa: E402
from adaptive_fover.metrics import error_detection, first_error_from_scores, processbench_f1  # noqa: E402
from adaptive_fover.models import load_model_and_tokenizer  # noqa: E402
from adaptive_fover.prm import FoVerPRM  # noqa: E402


def best_threshold(scores_list, labels):
    grid = np.linspace(0.05, 0.99, 95)
    f1s = [processbench_f1([first_error_from_scores(s, t) for s in scores_list], labels)["f1"] for t in grid]
    return float(grid[int(np.argmax(f1s))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prm", default="ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026")
    ap.add_argument("--splits", nargs="*", default=["gsm8k", "math", "olympiadbench", "omnimath"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seed of the label-balanced sample used with --limit")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--deadline_s", type=float, default=None, help="stop scoring after this many seconds (summaries still written)")
    args = ap.parse_args()

    from datasets import load_dataset
    model, tok = load_model_and_tokenizer(args.prm, args.device, "bfloat16", args.load_in_4bit)
    prm = FoVerPRM(model, tok)
    out_dir = RESULTS_DIR / f"tier1_processbench_{args.prm.split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"prm": args.prm}
    t_start = time.perf_counter()

    for split in args.splits:
        ds = load_dataset("Qwen/ProcessBench", split=split)
        if args.limit and args.limit < len(ds):
            # ProcessBench rows are ordered (erroneous solutions first), so taking the first N rows gives no
            # correct solutions and F1 = 0. Take a seeded, label-balanced sample instead.
            import random
            labels_all = list(ds["label"])
            err = [i for i, l in enumerate(labels_all) if l >= 0]
            cor = [i for i, l in enumerate(labels_all) if l < 0]
            rng = random.Random(args.seed)
            rng.shuffle(err); rng.shuffle(cor)
            half = args.limit // 2
            take = err[:max(half, args.limit - len(cor))] + cor[:max(args.limit - half, args.limit - len(err))]
            take = take[:args.limit]
            rng.shuffle(take)
            ds = ds.select(take)
        path = out_dir / f"{split}.jsonl"
        done = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line); done[r["id"]] = r
        with open(path, "a", encoding="utf-8") as f:
            for ex in tqdm(ds, desc=split):
                if ex["id"] in done:
                    continue
                if args.deadline_s and time.perf_counter() - t_start > args.deadline_s:
                    break
                t0 = time.perf_counter()
                scores = prm.score_trace(ex["problem"], list(ex["steps"]))
                r = {"id": ex["id"], "label": int(ex["label"]), "scores": scores,
                     "ms_per_step": (time.perf_counter() - t0) * 1000 / max(1, len(scores)),
                     "prm_tokens": prm.forward_tokens}
                f.write(json.dumps(r) + "\n"); done[r["id"]] = r
        rows = [done[k] for k in sorted(done)]
        if len(rows) < 4:
            summary[split] = {"n_solutions": len(rows), "note": "too few scored solutions (deadline)"}
            continue
        labels = [r["label"] for r in rows]
        scores_list = [r["scores"] for r in rows]
        thr = best_threshold(scores_list[0::2], labels[0::2])
        test_scores, test_labels = scores_list[1::2], labels[1::2]
        pb = processbench_f1([first_error_from_scores(s, thr) for s in test_scores], test_labels)
        # step-level detection on labelled steps (up to and including the first error)
        sv, sc = [], []
        for s, lab in zip(test_scores, test_labels):
            upto = len(s) if lab < 0 else lab + 1
            for i in range(min(upto, len(s))):
                sv.append(s[i]); sc.append(not (lab >= 0 and i == lab))
        det = error_detection(sv, sc, threshold=thr)
        pb_fixed = processbench_f1([first_error_from_scores(s, 0.5) for s in scores_list], labels)
        summary[split] = {"n_solutions": len(rows), "n_correct_solutions": int(sum(l < 0 for l in labels)),
                          "threshold_from_even_half": thr, "processbench_test_half": pb,
                          "processbench_all_thr0.5": pb_fixed, "step_detection": det,
                          "ms_per_step_mean": float(np.mean([r["ms_per_step"] for r in rows]))}
        print(split, json.dumps(summary[split], indent=1))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("saved", out_dir / "summary.json")
