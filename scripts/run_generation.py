"""Run a baseline or the Adaptive FoVer controller on one benchmark.

  python scripts/run_generation.py configs/b1_vanilla_1p5b_math500.yaml
  python scripts/run_generation.py configs/af_full_1p5b_math500.yaml --set split_limit=50 exp_id=af_full_cost50

Resumable: re-running the same command skips (problem, seed) pairs that are already done.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_fover.config import load_config, parse_overrides  # noqa: E402
from adaptive_fover.pipeline import run_experiment  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. controller.tau_rev=0.3 split_limit=50")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    print(json.dumps(run_experiment(cfg), indent=1))
