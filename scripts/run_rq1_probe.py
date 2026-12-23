"""RQ1: is the model's reasoning-budget signal blind to a mid-trace error?

For each planted-error pair (same problem, same prefix; step k clean vs. perturbed):
  1. Feed prompt + steps[:k] + (clean | error) step k into the policy; record the residual stream
     entering every layer at the last token, then continue generating J more checkpoints with the
     SAME seed, recording again at each checkpoint.
  2. y_hat = probe(h) per layer (Sheng et al. regression, predicted reasoning tokens).
  3. Test: Wilcoxon signed-rank on y_hat(error) - y_hat(clean) at each offset, per layer, Holm-corrected.
  4. Control: logistic-regression probe "is step k wrong?" on h at the end of step k (5-fold CV AUROC).
     High AUROC + no y_hat change = the model encodes the error but does not re-plan its budget.

  python scripts/run_rq1_probe.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --limit 150 --continue_steps 5
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from adaptive_fover import PACKAGE_ROOT, RESULTS_DIR  # noqa: E402
from adaptive_fover.config import SegmentConfig  # noqa: E402
from adaptive_fover.data import build_prompt  # noqa: E402
from adaptive_fover.engine import Engine  # noqa: E402
from adaptive_fover.metrics import holm  # noqa: E402
from adaptive_fover.models import LayerHooks, load_model_and_tokenizer, load_steering_assets  # noqa: E402
from adaptive_fover.segment import StreamingSegmenter  # noqa: E402


def run_branch(engine, hooks, prompt, steps, continue_steps, seed, seg_cfg, assets):
    engine.reseed(seed)
    st = engine.start(prompt + "".join(steps))
    H = [torch.stack([hooks.captured[i][0] for i in sorted(hooks.captured)])]   # [layers, d]
    seg = StreamingSegmenter(seg_cfg)
    for _ in range(continue_steps):
        _, reason = engine.generate_step(st, seg, 0.6, 0.95, 1024)
        H.append(torch.stack([hooks.captured[i][0] for i in sorted(hooks.captured)]))
        if reason != "step":
            break
    yh = []
    for h in H:
        hv = h.numpy()
        yh.append([float(hv[l] @ assets.probe_coef[l] + assets.probe_intercept[l]) for l in range(hv.shape[0])])
    return np.array(yh), H[0].numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--pairs", default=str(PACKAGE_ROOT / "data" / "injected_errors.jsonl"))
    ap.add_argument("--asset_dir", default=None, help="regenerated LRM-plans-CoT assets (default: authors' release)")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--continue_steps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from scipy.stats import wilcoxon
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    model, tok = load_model_and_tokenizer(args.model, args.device, "bfloat16")
    assets = load_steering_assets(args.model, args.asset_dir)
    n_layers = len(model.model.layers)
    n_probe = min(n_layers, assets.probe_coef.shape[0])
    hooks = LayerHooks(model, None, capture_layers=list(range(n_probe)))
    engine = Engine(model, tok)
    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()][: args.limit]

    out_dir = RESULTS_DIR / f"rq1_probe_{args.model.split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_cfg = SegmentConfig()
    deltas = {}           # offset -> list of [layers] deltas
    X, y = [], []
    for i, p in enumerate(tqdm(pairs)):
        prompt = build_prompt(tok, p["problem"])
        yc, hc = run_branch(engine, hooks, prompt, p["steps_clean"], args.continue_steps, 1000 + i, seg_cfg, assets)
        ye, he = run_branch(engine, hooks, prompt, p["steps_error"], args.continue_steps, 1000 + i, seg_cfg, assets)
        for j in range(min(len(yc), len(ye))):
            deltas.setdefault(j, []).append(ye[j] - yc[j])
        X += [hc, he]; y += [0, 1]
    np.save(out_dir / "hidden_at_k.npy", np.array(X)); np.save(out_dir / "labels.npy", np.array(y))

    summary = {"model": args.model, "n_pairs": len(pairs), "asset_dir": assets.source, "offsets": {}}
    for j, rows in sorted(deltas.items()):
        D = np.array(rows)                      # [pairs, layers]
        pv = {}
        for l in range(D.shape[1]):
            try:
                pv[str(l)] = float(wilcoxon(D[:, l]).pvalue)
            except ValueError:
                pv[str(l)] = 1.0
        adj = holm(pv)
        summary["offsets"][j] = {
            "n": int(D.shape[0]),
            "mean_delta_by_layer": [float(x) for x in D.mean(0)],
            "median_delta_by_layer": [float(x) for x in np.median(D, 0)],
            "holm_p_by_layer": [adj[str(l)] for l in range(D.shape[1])],
            "n_layers_significant_0.05": int(sum(adj[str(l)] < 0.05 for l in range(D.shape[1]))),
        }
    Xa, ya = np.array(X), np.array(y)
    auc = []
    for l in range(Xa.shape[1]):
        clf = LogisticRegression(max_iter=2000, C=0.1)
        auc.append(float(cross_val_score(clf, Xa[:, l, :], ya, cv=5, scoring="roc_auc").mean()))
    summary["error_probe_auroc_by_layer"] = auc
    summary["error_probe_best"] = {"layer": int(np.argmax(auc)), "auroc": float(max(auc))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, s in summary["offsets"].items():
        ax[0].plot(s["mean_delta_by_layer"], label=f"k+{j}")
    ax[0].axhline(0, color="grey", lw=0.8); ax[0].set_xlabel("layer"); ax[0].set_ylabel("mean y_hat(error) - y_hat(clean)")
    ax[0].set_title("Budget probe shift after a planted error"); ax[0].legend(fontsize=8)
    ax[1].plot(auc, marker="o"); ax[1].axhline(0.5, color="grey", lw=0.8)
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("CV AUROC"); ax[1].set_title("Linear probe: is step k wrong?")
    fig.tight_layout(); fig.savefig(out_dir / "rq1_probe.png", dpi=200)
    print(json.dumps({k: v for k, v in summary.items() if k != "offsets"}, indent=1))
    print("saved", out_dir)
