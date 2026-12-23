"""Do low verifier scores repair themselves? Offline analysis of logged controller runs (no GPU).

For every ACCEPTED step that the verifier flags (v < tau_rev), look at the accepted steps after it.
A step can only be accepted while flagged when REVISE is off (steering-only runs) or its retry cap is reached.
A recovering score does not prove that the error was repaired: that needs step labels.

  python scripts/analyze_flag_persistence.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_fover import RESULTS_DIR  # noqa: E402

TAU, HORIZON = 0.35, 3
GROUPS = {
    "steering_only (REVISE off)": ["s1_af_s"],
    "af_full (REVISE on)": ["cost_af_full", "af_full_8k_a", "af_full_8k_b", "af_full_8k_c"],
    "af_full_t2 (REVISE on)": ["s1_af_full_t2"],
}


def load(exp):
    path = next(RESULTS_DIR.glob(f"*/results/{exp}/generations.jsonl"))
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def auroc(score, wrong):
    pos = [s for s, w in zip(score, wrong) if w]
    neg = [s for s, w in zip(score, wrong) if not w]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if pos and neg else None


def analyse(records):
    runs, recovered, n_flag, n_step = [], [], 0, 0
    feats, wrong, share = [], [], {True: [], False: []}
    revise_ok = []
    for r in records:
        cps = r["checkpoints"]
        for a, b in zip(cps, cps[1:]):
            if a["action"] == "REVISE":
                revise_ok.append(b["v"] >= TAU)
        low = [c["v"] < TAU for c in cps if c["action"] != "REVISE"]
        n_step, n_flag = n_step + len(low), n_flag + sum(low)
        own, i = [], 0
        while i < len(low):
            j = i
            while j < len(low) and low[j]:
                j += 1
            if j > i:
                own.append(j - i)
                if i + HORIZON < len(low):                 # the following steps were all observed
                    recovered.append(j - i <= HORIZON)
            i = max(j, i + 1)
        runs += own
        feats.append((sum(low) / max(1, len(low)), max(own, default=0)))
        wrong.append(not r["correct"])
        share[bool(r["correct"])].append(sum(low) / max(1, len(low)))
    return {
        "problems": len(records), "wrong_answers": int(sum(wrong)),
        "accepted_steps": n_step, "flagged_accepted_steps": n_flag,
        "flag_rate_correct_problems": float(np.mean(share[True])),
        "flag_rate_wrong_problems": float(np.mean(share[False])) if share[False] else None,
        "flag_episodes": len(runs),
        "episodes_of_length_1": float(np.mean([x == 1 for x in runs])) if runs else None,
        f"episodes_over_within_{HORIZON}_steps": float(np.mean(recovered)) if recovered else None,
        "revise_next_attempt_unflagged": float(np.mean(revise_ok)) if revise_ok else None,
        "auroc_wrong_answer": {"flag_rate": auroc([f[0] for f in feats], wrong),
                               "longest_flag_episode": auroc([f[1] for f in feats], wrong)},
    }


if __name__ == "__main__":
    out = {"tau_rev": TAU, **{g: analyse([r for e in exps for r in load(e)]) for g, exps in GROUPS.items()}}
    dst = RESULTS_DIR / "analysis_flag_persistence" / "summary.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
