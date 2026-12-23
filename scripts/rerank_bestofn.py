"""B6: PRM best-of-N, computed from existing vanilla samples (no new policy generation).

For each problem, take the first N samples of a vanilla run, score each trace's steps with the PRM,
rank by the minimum step score, and keep the best. Compute = N x vanilla policy FLOPs + PRM FLOPs,
so N can be chosen to match Adaptive FoVer's measured compute.

  python scripts/rerank_bestofn.py results/b1_vanilla_1p5b_math500 --n 2 4 8
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

from adaptive_fover.config import SegmentConfig  # noqa: E402
from adaptive_fover.data import load_benchmark  # noqa: E402
from adaptive_fover.metrics import PARAMS, bootstrap_ci  # noqa: E402
from adaptive_fover.models import load_model_and_tokenizer  # noqa: E402
from adaptive_fover.prm import FoVerPRM  # noqa: E402
from adaptive_fover.segment import segment_text  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--prm", default="ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026")
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    run = Path(args.run_dir)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    probs = {p["id"]: p for p in load_benchmark(cfg["dataset"])}
    recs = [json.loads(l) for l in (run / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(list)
    for r in recs:
        by[r["id"]].append(r)
    model, tok = load_model_and_tokenizer(args.prm, "auto", "bfloat16", args.load_in_4bit)
    prm = FoVerPRM(model, tok)
    cache_path = run / f"prm_scores_{args.prm.split('/')[-1]}.jsonl"
    cache = {}
    if cache_path.exists():
        for l in cache_path.read_text(encoding="utf-8").splitlines():
            c = json.loads(l); cache[(c["id"], c["seed"])] = c
    seg = SegmentConfig()
    with open(cache_path, "a", encoding="utf-8") as f:
        for pid, rs in tqdm(by.items()):
            for r in sorted(rs, key=lambda x: x["seed"])[: max(args.n)]:
                if (pid, r["seed"]) in cache:
                    continue
                steps = segment_text(r["response"].split("</think>")[0], seg)
                before = prm.forward_tokens
                scores = prm.score_trace(probs[pid]["problem"], steps) if steps else [0.0]
                c = {"id": pid, "seed": r["seed"], "min_score": min(scores), "prm_tokens": prm.forward_tokens - before}
                f.write(json.dumps(c) + "\n"); cache[(pid, r["seed"])] = c
    n_pol, n_prm = PARAMS.get(cfg["policy_model"], 0), PARAMS.get(args.prm, 0)
    out = {}
    for n in args.n:
        correct, tfl = [], []
        for pid, rs in by.items():
            rs = sorted(rs, key=lambda x: x["seed"])[:n]
            best = max(rs, key=lambda r: cache[(pid, r["seed"])]["min_score"])
            correct.append(float(best["correct"]))
            tfl.append(sum(2 * n_pol * r["policy_forward_tokens"] + 2 * n_prm * cache[(pid, r["seed"])]["prm_tokens"]
                           for r in rs) / 1e12)
        m, lo, hi = bootstrap_ci(np.array(correct))
        out[f"best_of_{n}"] = {"accuracy": m, "ci95": [lo, hi], "tflops_mean": float(np.mean(tfl))}
    (run / "bestofn_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
