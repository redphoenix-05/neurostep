"""Verifier study (b, scoring) + the GATE: does the PRM catch planted errors in R1 traces?

  python scripts/run_tier1_injected.py --prm ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026

Scores the clean and the perturbed version of step k (and the accepted steps before it).
Threshold chosen on even pairs, evaluated on odd pairs. Prints GO / NO-GO against the verifier gate:
error recall >= 0.6 at false-alarm rate <= 0.15.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from adaptive_fover import PACKAGE_ROOT, RESULTS_DIR  # noqa: E402
from adaptive_fover.metrics import ece, error_detection  # noqa: E402
from adaptive_fover.models import load_model_and_tokenizer  # noqa: E402
from adaptive_fover.prm import FoVerPRM  # noqa: E402

GATE_RECALL, GATE_FAR = 0.6, 0.15

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prm", default="ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026")
    ap.add_argument("--pairs", default=str(PACKAGE_ROOT / "data" / "injected_errors.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--deadline_s", type=float, default=None, help="stop scoring after this many seconds")
    args = ap.parse_args()

    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()][: args.limit]
    model, tok = load_model_and_tokenizer(args.prm, args.device, "bfloat16", args.load_in_4bit)
    prm = FoVerPRM(model, tok)
    out_dir = RESULTS_DIR / f"tier1_injected_{args.prm.split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # rows are written as they are scored, so a stopped session keeps its work and can resume
    path = out_dir / "scores.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line); done[r["id"]] = r
    t_start = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for p in tqdm(pairs):
            if p["id"] in done:
                continue
            if args.deadline_s and time.perf_counter() - t_start > args.deadline_s:
                print(f"deadline reached after {len(done)} pairs; summarising what was scored")
                break
            t0 = time.perf_counter()
            prefix_scores = prm.score_trace(p["problem"], p["steps_clean"][:-1])
            v_clean = prm.score_candidate(p["steps_clean"][-1])
            v_error = prm.score_candidate(p["steps_error"][-1])
            r = {"id": p["id"], "k": p["k"], "perturbation": p["perturbation"], "prefix_scores": prefix_scores,
                 "v_clean": v_clean, "v_error": v_error,
                 "ms": (time.perf_counter() - t0) * 1000, "context_steps": len(p["steps_clean"])}
            f.write(json.dumps(r) + "\n"); f.flush(); done[r["id"]] = r
    order = {p["id"]: i for i, p in enumerate(pairs)}
    rows = sorted((r for r in done.values() if r["id"] in order), key=lambda r: order[r["id"]])

    def flatten(rs):
        v, c = [], []
        for r in rs:
            v += [r["v_clean"], r["v_error"]]; c += [True, False]
        return v, c

    dev_v, dev_c = flatten(rows[0::2])
    det_dev = error_detection(dev_v, dev_c, max_far=GATE_FAR)
    thr = det_dev.get("threshold_v_at_far") or 0.5
    test_v, test_c = flatten(rows[1::2])
    det = error_detection(test_v, test_c, threshold=thr, max_far=GATE_FAR)
    pref = [s for r in rows for s in r["prefix_scores"]]
    summary = {
        "prm": args.prm, "n_pairs": len(rows), "threshold_from_even_half": thr, "test_half": det,
        "prefix_false_alarm_rate": float(np.mean(np.array(pref) < thr)) if pref else None,
        "ece_on_pairs": ece(np.array(test_v), np.array(test_c, int)),
        "mean_v_clean": float(np.mean([r["v_clean"] for r in rows])),
        "mean_v_error": float(np.mean([r["v_error"] for r in rows])),
        "by_perturbation": {},
    }
    for kind in sorted({r["perturbation"].split()[0] for r in rows}):
        sub = [r for r in rows if r["perturbation"].startswith(kind)]
        summary["by_perturbation"][kind] = {"n": len(sub), "recall_at_thr": float(np.mean([r["v_error"] < thr for r in sub]))}
    recall, far = det.get("recall_wrong", 0), det.get("false_alarm_rate", 1)
    summary["gate"] = "GO" if (recall >= GATE_RECALL and far <= GATE_FAR) else "NO-GO"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"\nGATE: {summary['gate']}  (recall {recall:.2f} needs >= {GATE_RECALL}; false alarms {far:.2f} needs <= {GATE_FAR})")
