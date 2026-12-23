"""Results folders: results/<exp_id>/{config.yaml, meta.json, generations.jsonl, metrics.json}.

Runs are resumable: (id, seed) pairs already in generations.jsonl are skipped, so a cloud GPU
session that dies can simply be restarted with the same command.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import yaml

from . import PACKAGE_ROOT, RESULTS_DIR, WORKSPACE_ROOT


def git_hash() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORKSPACE_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "adaptive_fover", "configs", "scripts"], cwd=PACKAGE_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return (h or "no-git") + ("-dirty" if dirty else "")
    except Exception:
        return "no-git"


def environment() -> dict:
    import torch, transformers
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return env


class RunWriter:
    def __init__(self, exp_id: str, config: dict, root: Path = RESULTS_DIR):
        self.dir = Path(root) / exp_id
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.yaml"
        if cfg_path.exists():
            old = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if old != config:
                raise RuntimeError(f"{cfg_path} exists with a DIFFERENT config. Use a new exp_id.")
        cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        meta_path = self.dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
        meta["sessions"].append({"start": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_hash(), "env": environment()})
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        self.gen_path = self.dir / "generations.jsonl"
        self.done = set()
        if self.gen_path.exists():
            for line in self.gen_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.done.add((r["id"], r["seed"]))

    def is_done(self, pid: str, seed: int) -> bool:
        return (pid, seed) in self.done

    def write(self, record: dict):
        with open(self.gen_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.done.add((record["id"], record["seed"]))

    def records(self) -> list[dict]:
        if not self.gen_path.exists():
            return []
        return [json.loads(l) for l in self.gen_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def write_metrics(self, metrics: dict):
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
