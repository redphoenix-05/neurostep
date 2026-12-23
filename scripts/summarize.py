"""Collect every results/<exp_id>/metrics.json for one dataset into a table, paired tests vs. a
reference run, and the two headline Pareto plots (accuracy vs. tokens, accuracy vs. TFLOPs).

  python scripts/summarize.py --dataset math500 --reference b1_vanilla_1p5b_math500
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_fover import RESULTS_DIR  # noqa: E402
from adaptive_fover.metrics import holm, paired_bootstrap, per_problem_accuracy  # noqa: E402


def load(run_dir: Path):
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    recs = [json.loads(l) for l in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return m, per_problem_accuracy(recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default=None, help="exp_id to test every other run against")
    args = ap.parse_args()

    runs = {}
    for d in sorted(RESULTS_DIR.iterdir()):
        if (d / "metrics.json").exists():
            m, acc = load(d)
            if m.get("dataset") == args.dataset:
                runs[d.name] = (m, acc)
    if not runs:
        sys.exit(f"no finished runs for {args.dataset} in {RESULTS_DIR}")

    tests = {}
    if args.reference and args.reference in runs:
        ref = runs[args.reference][1]
        for name, (_, acc) in runs.items():
            if name != args.reference:
                tests[name] = paired_bootstrap(acc, ref)
        adj = holm({k: v["p_value"] for k, v in tests.items()})
        for k in tests:
            tests[k]["p_holm"] = adj[k]

    lines = ["| Run | Method | N | Accuracy % [95% CI] | Policy tokens | TFLOPs | s/problem | vs. ref (pts, Holm p) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, (m, _) in sorted(runs.items(), key=lambda kv: kv[1][0]["tflops_mean"]):
        t = tests.get(name)
        vs = f"{100*t['diff']:+.1f} (p={t['p_holm']:.3f})" if t else "-"
        lines.append(f"| {name} | {m['method']} | {m['n_problems']} | {100*m['accuracy']:.1f} "
                     f"[{100*m['accuracy_ci95'][0]:.1f}, {100*m['accuracy_ci95'][1]:.1f}] | "
                     f"{m['policy_tokens_sampled_mean']:.0f} | {m['tflops_mean']:.1f} | {m['wall_s_mean']:.1f} | {vs} |")
    table = "\n".join(lines)
    print(table)
    out = RESULTS_DIR / f"summary_{args.dataset}"
    out.mkdir(exist_ok=True)
    (out / "table.md").write_text(table + "\n", encoding="utf-8")
    (out / "paired_tests.json").write_text(json.dumps(tests, indent=1), encoding="utf-8")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, label in [(axes[0], "policy_tokens_sampled_mean", "Policy tokens per problem"),
                           (axes[1], "tflops_mean", "Total TFLOPs per problem (policy + verifier)")]:
        for name, (m, _) in runs.items():
            lo, hi = m["accuracy_ci95"]
            ax.errorbar(m[key], 100 * m["accuracy"], yerr=[[100 * (m["accuracy"] - lo)], [100 * (hi - m["accuracy"])]],
                        fmt="o", capsize=3, color="tab:blue" if m["method"] == "adaptive" else "tab:gray")
            ax.annotate(name, (m[key], 100 * m["accuracy"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(label); ax.set_ylabel("Accuracy (%)"); ax.grid(alpha=0.3)
    fig.suptitle(f"{args.dataset}: accuracy vs. cost (blue = Adaptive FoVer, grey = baselines)")
    fig.tight_layout(); fig.savefig(out / "pareto.png", dpi=200)
    print("saved", out)
