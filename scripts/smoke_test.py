"""End-to-end smoke test on any machine (CPU is fine): every method on 2 MATH500 problems with tiny settings.

Uses Qwen2.5-0.5B-Instruct as BOTH policy and stand-in PRM, so the numbers mean nothing; it only
proves the whole pipeline runs, logs and grades. Run this first on the experiment machine.

  python scripts/smoke_test.py                       # tiny, CPU OK
  python scripts/smoke_test.py --real                # real R1-1.5B + FoVer-PRM, 2 problems, short budget (GPU)
"""
import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_fover import RESULTS_DIR  # noqa: E402
from adaptive_fover.config import ControllerConfig, DecodingConfig, ExperimentConfig, SegmentConfig  # noqa: E402
from adaptive_fover.pipeline import run_experiment  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep results/smoke_* folders")
    args = ap.parse_args()

    policy = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" if args.real else "Qwen/Qwen2.5-0.5B-Instruct"
    prm = "ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026" if args.real else policy
    dec = DecodingConfig(max_new_tokens=600 if args.real else 160, num_samples=1, seeds=[0])
    seg = SegmentConfig(min_tokens=24, max_tokens=96)
    summary = {}
    for method in ["vanilla", "static_steer", "nothink", "budget_force", "conf_exit", "adaptive"]:
        exp = f"smoke_{'real_' if args.real else ''}{method}"
        shutil.rmtree(RESULTS_DIR / exp, ignore_errors=True)
        ctrl = ControllerConfig(enable_tier2=True, tau_rev=0.5, tau_stop=0.8, require_answer_convergence=False)
        cfg = ExperimentConfig(exp_id=exp, method=method, policy_model=policy, prm_model=prm, dataset="math500",
                               split_limit=2, static_lambda=-0.1, budget_tokens=80, conf_threshold=0.5,
                               decoding=dec, segment=seg, controller=ctrl,
                               prm_load_in_4bit=args.real, notes="smoke test - numbers are meaningless")
        m = run_experiment(cfg)
        gc.collect()                       # free this method's models before loading the next
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        summary[method] = {k: m.get(k) for k in ("accuracy", "policy_tokens_sampled_mean", "tflops_mean",
                                                 "wall_s_mean", "n_checkpoints_mean", "n_revise_mean")}
        if not args.keep:
            shutil.rmtree(RESULTS_DIR / exp, ignore_errors=True)
    print(json.dumps(summary, indent=1))
    print("\nSMOKE TEST PASSED: every method ran end to end.")
