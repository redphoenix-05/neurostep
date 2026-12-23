"""Adaptive FoVer: verification-guided closed-loop control of large reasoning models (Paper 1: training-free closed-loop control)."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent          # .../neurostep
WORKSPACE_ROOT = PACKAGE_ROOT.parent                             # .../CSE 4000
BASE_REPOS = WORKSPACE_ROOT / "05_Base_Paper_Implementations"
LRM_PLANS_DIR = BASE_REPOS / "2. LRM-plans-CoT"
RESULTS_DIR = PACKAGE_ROOT / "results"

__version__ = "0.1.0"
