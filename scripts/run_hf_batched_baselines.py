"""Batched base-paper baselines with Hugging Face `generate` (fast; any OS, e.g. a T4 GPU).

Methods (same prompts, sampling and answer budget as the engine versions in adaptive_fover/baselines.py):
  vanilla        plain decoding; forced </think> + answer at --max_new_tokens       (B1)
  static_steer   constant lambda on the reasoning-strength direction, Sheng et al.  (B2)
  nothink        ASRR zero-shot "finished thinking" prefix, Zhang et al.            (B3)
  budget_force   s1-style: force </think> after --budget thinking tokens            (B4)

Accuracy and token counts are directly comparable with run_generation.py (same records, same grader).
Wall-clock time is NOT comparable (batched vs. one sample at a time), so cost is compared in tokens/FLOPs.

  python scripts/run_hf_batched_baselines.py --method static_steer --lam -0.15 --dataset math500 --limit 100
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from adaptive_fover.baselines import ANSWER_TOKENS, NOTHINK_PREFIX, THINK_CLOSE  # noqa: E402
from adaptive_fover.data import build_prompt, load_benchmark  # noqa: E402
from adaptive_fover.grading import grade_response  # noqa: E402
from adaptive_fover.metrics import PARAMS, bootstrap_ci  # noqa: E402
from adaptive_fover.models import LayerHooks, load_model_and_tokenizer, load_steering_assets  # noqa: E402
from adaptive_fover.runio import RunWriter  # noqa: E402


def clean(tok, ids):
    ids = [i for i in ids if i != tok.pad_token_id]
    text = tok.decode(ids, skip_special_tokens=False)
    for s in {tok.pad_token, tok.eos_token}:
        text = text.replace(s, "")
    return ids, text


def generate(model, tok, prompts, max_new, args, seed):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    prompt_lens = enc["attention_mask"].sum(1).tolist()
    return [clean(tok, g.tolist()) for g in out[:, enc["input_ids"].shape[1]:]], prompt_lens


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["vanilla", "static_steer", "nothink", "budget_force"])
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--budget", type=int, default=4096, help="thinking budget for budget_force")
    ap.add_argument("--lam", type=float, default=0.0, help="steering strength for static_steer")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--answer_batch", type=int, default=4, help="group size of the budget_force answer pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--exp_id", required=True)
    args = ap.parse_args()

    writer = RunWriter(args.exp_id, {"script": "run_hf_batched_baselines", **vars(args)})
    model, tok = load_model_and_tokenizer(args.model, "auto", "bfloat16")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    hooks = None
    if args.method == "static_steer":
        assets = load_steering_assets(args.model)
        assert assets.vectors is not None, f"no steering vectors in {assets.source}"
        hooks = LayerHooks(model, assets.vectors)
        hooks.set_strength(args.lam)
    problems = [p for p in load_benchmark(args.dataset, args.limit, args.offset) if not writer.is_done(p["id"], args.seed)]
    print(f"[{args.exp_id}] {len(problems)} problems to run", flush=True)

    for b in range(0, len(problems), args.batch):
        chunk = problems[b:b + args.batch]
        base = [build_prompt(tok, p["problem"]) for p in chunk]
        seed = args.seed * 100003 + args.offset + b
        t0 = time.perf_counter()
        if args.method == "nothink":
            outs, plen = generate(model, tok, [p + NOTHINK_PREFIX for p in base], ANSWER_TOKENS * 4, args, seed)
            texts = [t for _, t in outs]
            sampled = [len(i) for i, _ in outs]
            forward = [pl + n for pl, n in zip(plen, sampled)]
            reasons = ["eos"] * len(chunk)
        else:
            # Every thinking method ends the same way (as the controller does): when the thinking budget
            # runs out, close </think> and answer. budget_force only uses a smaller budget.
            think_budget = args.budget if args.method == "budget_force" else args.max_new_tokens
            outs, plen = generate(model, tok, base, think_budget, args, seed)
            texts = [t for _, t in outs]
            sampled = [len(i) for i, _ in outs]
            forward = [pl + n for pl, n in zip(plen, sampled)]
            reasons = ["eos"] * len(chunk)
            need = [k for k, (ids, t) in enumerate(outs) if len(ids) >= think_budget]
            if need:
                cont = []
                for k in need:
                    t = texts[k]
                    cont.append(base[k] + t + ("" if "</think>" in t else THINK_CLOSE))
                    if "</think>" not in t:
                        texts[k] = t + THINK_CLOSE
                # the answer pass re-reads ~4k-token contexts without a cache: in one batch of 20 this
                # ran out of memory on a 16 GB T4 (Phase 2), so it runs in small groups
                outs2, plen2 = [], []
                for g in range(0, len(cont), args.answer_batch):
                    o, pl = generate(model, tok, cont[g:g + args.answer_batch], ANSWER_TOKENS, args, seed + 7 + g)
                    outs2 += o
                    plen2 += pl
                for k, (ids2, t2), pl2 in zip(need, outs2, plen2):
                    texts[k] += t2
                    sampled[k] += len(ids2)
                    forward[k] += pl2 + len(ids2)   # the answer pass re-reads the context (no shared cache)
                    reasons[k] = "forced" if args.method == "budget_force" else "budget"
        wall = time.perf_counter() - t0
        for p, text, n, fw, why in zip(chunk, texts, sampled, forward, reasons):
            pred, ok = grade_response(text, p["answer"])
            writer.write({"id": p["id"], "seed": args.seed, "gold": p["answer"], "pred": pred, "correct": ok,
                          "level": p.get("level"), "response": text, "policy_sampled_tokens": n,
                          "policy_final_tokens": n, "policy_forward_tokens": fw, "stop_reason": why,
                          "wall_s": round(wall / len(chunk), 3), "batch_wall_s": round(wall, 1)})
        done = writer.records()
        print(f"  batch {b // args.batch + 1}: {len(chunk)} in {wall:.0f}s; running acc "
              f"{sum(r['correct'] for r in done) / len(done):.3f} over {len(done)}", flush=True)

    import numpy as np
    recs = writer.records()
    acc = np.array([float(r["correct"]) for r in recs])
    mean, lo, hi = bootstrap_ci(acc)
    m = {"exp_id": args.exp_id, "method": args.method, "dataset": args.dataset, "n_records": len(recs),
         "accuracy": mean, "accuracy_ci95": [lo, hi],
         "policy_tokens_sampled_mean": float(np.mean([r["policy_sampled_tokens"] for r in recs])),
         "tflops_mean": float(np.mean([2 * PARAMS[args.model] * r["policy_forward_tokens"] for r in recs]) / 1e12),
         "truncated_rate": float(np.mean([r["stop_reason"] == "budget" for r in recs])),
         "lam": args.lam if args.method == "static_steer" else None}
    writer.write_metrics(m)
    print(json.dumps(m, indent=1))
