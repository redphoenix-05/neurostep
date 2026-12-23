# NeuroStep — Adaptive FoVer

Code for the thesis *Adaptive, Verification-Guided Control of Large Reasoning Models at Inference Time*
and its first paper, *From Static Plans to Rolling Budgets: Verification-Guided Activation Steering and
KV-Cache Backtracking for Large Reasoning Models*.

Ariyan Aftab Spandan (Roll 2107045) · Supervisor: Md. Abdul Awal · CSE 4000, Dept. of CSE, KUET

---

## ▶ Next step (keep this section current)

**Status on 2026-12-24:** a pilot has been run (R1-1.5B, MATH500 problems 0–59, one sample, 8,192-token budget).
**It does not show an accuracy gain yet:** in those runs only the controller and budget forcing got a forced answer
when the budget ran out; vanilla and static steering did not. On the 51 problems that vanilla finished, the
controller solved 47 and vanilla 46. The code is now fixed, and the comparison must be re-run.

**Do next, in order:**

1. Re-run B1, B2 and the random-score control on problems 0–59 under new `exp_id`s.
2. Repeat the verifier gate with many more pairs and with natural errors (pilot: **NO-GO**, 21% false alarms, limit 15%).
3. Label a sample of flagged steps by hand, to test whether errors that persist matter more than brief ones.
4. Tune the thresholds on `dev`, then freeze them.
5. Batch the controller, then run the full grid with equal-compute self-consistency and PRM best-of-N.

When a step is done, tick it in the status table (section 7), add a line to the change log (section 8),
and rewrite this box with the new next step.

---

## 1. What the system does

A reasoning model (DeepSeek-R1-Distill-Qwen) writes its `<think>` trace step by step. After every step:

| Tier | What runs | When | Output |
| --- | --- | --- | --- |
| Tier 1 | FoVer-PRM (7B process reward model) scores the new step | every step | v_k = P(step is correct) |
| Tier 2 | Exact arithmetic check with SymPy; optional code model writes a SymPy check | only before REVISE or STOP | UNSAT (with hint) / CONSISTENT / UNKNOWN |
| Controller | Decides the action | every step | CONTINUE, REVISE or STOP |

* **CONTINUE**: keep going; the steering strength on the model's reasoning-budget direction is set to
  λ_k = λ_max · tanh(γ · (τ_target − v_k)) (more reasoning when unsure, less when confident).
* **REVISE** (v_k < τ_rev): cut the KV-cache back to the end of the previous step, optionally insert the Tier-2 hint,
  raise the temperature and resample. Capped at 2 retries per step and 6 per problem.
* **STOP** (v_k ≥ τ_stop, the step states an answer, and that answer was stated before): close `</think>` and answer.

Every checkpoint is logged (score, action, λ, probe value, timings), so every metric can be recomputed from the logs.

## 2. Folder layout

The base-paper repositories are third-party code and are not part of this repository. The code expects
them in a folder `05_Base_Paper_Implementations/` next to this folder (`BASE_REPOS` in
`adaptive_fover/__init__.py`). The steering vectors and the budget probe are read from
`05_Base_Paper_Implementations/2. LRM-plans-CoT/` (Sheng et al., NeurIPS 2025), so clone the authors'
repository there before running the steering methods.

```
neurostep/
├── README.md              ← this file (maintain it)
├── requirements.txt
├── adaptive_fover/        the Python package
│   ├── config.py          all settings (YAML-backed dataclasses)
│   ├── data.py            benchmarks, frozen dev/test splits, R1 prompt format
│   ├── grading.py         \boxed{} extraction + math-verify equivalence (Windows-safe)
│   ├── segment.py         step segmentation — same rule online and offline
│   ├── models.py          model loading, steering vectors, budget probe, layer hooks
│   ├── engine.py          token-by-token generation with KV-cache rollback
│   ├── prm.py             Tier 1: incremental FoVer-PRM scoring (+ random-score control)
│   ├── tier2.py           Tier 2: arithmetic checker, LLM→SymPy translator, subprocess runner
│   ├── controller.py      the CONTINUE / REVISE / STOP loop
│   ├── baselines.py       B1–B5 on the same engine (fair token / FLOP comparison)
│   ├── metrics.py         bootstrap CIs, paired tests, Holm, FLOPs, ECE, ProcessBench F1
│   ├── runio.py           resumable results folders (config + git hash + environment)
│   └── pipeline.py        builds everything and runs one benchmark
├── configs/               one YAML per experiment (16 files)
├── scripts/               command-line entry points (section 4)
├── tests/                 pytest: 20 tests
├── data/
│   ├── splits/            frozen split id lists + content hashes (cite in the paper)
│   └── custom/            put extra benchmarks here (AIME 2025/2026, HMMT) as JSONL
└── results/<exp_id>/      config.yaml, meta.json, generations.jsonl, metrics.json
```

**Data splits (frozen with `scripts/freeze_splits.py`):**

| Split | Problems | Hash | Use |
| --- | --- | --- | --- |
| dev | 300 (MATH Levels 3–5, no overlap with MATH500) | 52efa44628ee813c | ALL threshold tuning |
| math500 | 500 | 2542162c5bc5ac22 | test |
| aime2024 | 30 | cb1af1751171d481 | test (16 samples per problem) |
| olympiadbench | 581 (single-answer, text-only) | b2c7ccecd1f962d4 | test |

## 3. Hardware

GPU requirements, in short:

| Work | Minimum GPU | Comfortable |
| --- | --- | --- |
| Tests, CPU smoke test, splits, summaries, planted-error building | none (CPU) | — |
| Baselines on R1-1.5B | 8 GB | 16 GB |
| Verifier study (PRM in 4-bit) | 12 GB | 16–24 GB |
| Adaptive FoVer on R1-1.5B (PRM in 4-bit) | **16 GB** | 24 GB |
| Adaptive FoVer + Tier-2 code model | 24 GB | 40 GB |
| Anything with the R1-7B policy | 40 GB | 48–80 GB |

The laptop used so far (GTX 1650, 4 GB) can only run the tests and the CPU smoke test.
GPUs without bfloat16 (T4, P100, GTX 16xx) are detected and switched to float16 automatically.

## 4. Scripts

| Script | What it does | Writes to |
| --- | --- | --- |
| `freeze_splits.py` | Writes split id lists and hashes | `data/splits/` |
| `smoke_test.py [--real]` | Every method on 2 problems with a short budget | deleted afterwards |
| `run_generation.py <config> [--set k=v ...]` | Any baseline or Adaptive FoVer on a benchmark (resumable) | `results/<exp_id>/` |
| `run_hf_batched_baselines.py --method …` | Batched B1–B4 with HF `generate` (any OS); used for dev traces | `results/<exp_id>/` |
| `run_tier1_processbench.py` | Scores ProcessBench with a PRM; F1, AUROC, recall at ≤15% false alarms | `results/tier1_processbench_*` |
| `make_injected_errors.py <generations.jsonl>` | Builds clean/planted-error step pairs from correct R1 traces | `data/injected_errors.jsonl` |
| `run_tier1_injected.py` | Scores the pairs and prints **GATE: GO / NO-GO** | `results/tier1_injected_*` |
| `run_rq1_probe.py` | RQ1: budget-probe shift after a planted error (Wilcoxon + Holm), plus an error probe | `results/rq1_probe_*` |
| `rerank_bestofn.py <run_dir>` | B6: PRM best-of-N from existing vanilla samples | `<run_dir>/bestofn_summary.json` |
| `analyze_flag_persistence.py` | Offline: how long low verifier scores last in logged runs (needs the raw generations) | `results/analysis_flag_persistence/` |
| `summarize.py --dataset X --reference Y` | Main table with CIs and paired tests, plus Pareto plots | `results/summary_X/` |

Any config value can be overridden: `--set split_limit=50 decoding.num_samples=1 controller.tau_rev=0.3 exp_id=new_name`.
A results folder refuses a different config under the same `exp_id`, so change `exp_id` whenever you change a setting.

## 5. How to run everything, in order

**A. Setup**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build; match your driver
pip install -r requirements.txt
```
The model weights (about 19 GB for the core pair) are downloaded automatically on the first run.

**B. Prove the pipeline works on this machine**
```bash
python -m pytest tests -q
# If pytest crashes before running tests with "Could not deserialize ATN" (a plugin from another
# installed package), run it as:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
python scripts/smoke_test.py --real
```

**C. Measure cost (about 1–2 h)**
```bash
python scripts/run_generation.py configs/b1_vanilla_1p5b_math500.yaml --set split_limit=20 decoding.num_samples=1 exp_id=cost_vanilla
python scripts/run_generation.py configs/af_full_1p5b_math500.yaml   --set split_limit=20 decoding.num_samples=1 exp_id=cost_af_full
```
Multiply `wall_s_mean` by problems × samples for each planned run, then agree the budget.

**D. Verifier study and the go/no-go gate**
```bash
python scripts/run_tier1_processbench.py --load_in_4bit --limit 200      # then without --limit
python scripts/run_hf_batched_baselines.py --method vanilla --dataset dev --limit 60 --max_new_tokens 4096 --batch 20 --exp_id b1_vanilla_1p5b_dev   # or:
python scripts/run_generation.py configs/b1_vanilla_1p5b_dev.yaml --set split_limit=120 decoding.num_samples=1 decoding.max_new_tokens=8192
python scripts/make_injected_errors.py results/b1_vanilla_1p5b_dev/generations.jsonl --n 300
python scripts/run_tier1_injected.py --load_in_4bit
```
GO = error recall ≥ 0.6 at false-alarm rate ≤ 0.15. On NO-GO, pick a fallback (another PRM, a hidden-state
probe as Tier 1, or LoRA-tuning the PRM on R1 steps) and record the decision in the change log.

**E. RQ1 probe**
```bash
python scripts/run_rq1_probe.py --limit 150 --continue_steps 5
```

**F. Tune on dev only, freeze, then run the grid**
```bash
python scripts/run_generation.py configs/tune_af_full_1p5b_dev.yaml --set controller.tau_rev=0.3 controller.tau_stop=0.9 exp_id=tune_r30_s90
# copy the chosen thresholds into configs/af_*.yaml and abl_*.yaml; never change them afterwards
for c in b1_vanilla b2_static_neg015 b2_static_pos005 b3_nothink b4_budget2k b4_budget4k b5_confexit \
         af_s af_stop af_revise af_full af_full_t2 abl_randomprm abl_nohint; do
  python scripts/run_generation.py configs/${c}_1p5b_math500.yaml
done
python scripts/rerank_bestofn.py results/b1_vanilla_1p5b_math500 --n 2 4 8 --load_in_4bit
# AIME: add  --set dataset=aime2024 exp_id=<name>_aime2024 decoding.num_samples=16
```

**G. Tables and plots**
```bash
python scripts/summarize.py --dataset math500 --reference b1_vanilla_1p5b_math500
```

## 6. Experiment grid (configs/)

| Config | Method | What it tests |
| --- | --- | --- |
| b1_vanilla | plain decoding | reference |
| b2_static_neg015 / pos005 | constant steering λ = −0.15 / +0.05 | Sheng et al. baseline |
| b3_nothink | ASRR no-think prefix | cheapest length control |
| b4_budget2k / 4k | force `</think>` at 2k / 4k tokens | budget forcing |
| b5_confexit | stop when a trial answer is confident | training-free early exit |
| (B6) rerank_bestofn | PRM best-of-N | equal-compute reranking |
| af_s | rolling steering only | contribution of steering |
| af_stop | + STOP | contribution of early exit |
| af_revise | + REVISE | contribution of rollback |
| af_full | steering + STOP + REVISE | main method without Tier 2 |
| af_full_t2 | + Tier 2 | **main method** |
| abl_randomprm | random scores drawn from the real PRM score distribution | does the verifier signal matter? |
| abl_nohint | Tier 2 without the hint text | does the hint matter? |
| tune_af_full_1p5b_dev | af_full on dev | threshold tuning only |

Decoding for all runs: temperature 0.6, top-p 0.95, up to 32,768 new tokens, 8 samples (16 for AIME).

## 7. Status

| Item | Status |
| --- | --- |
| Frozen splits (dev / MATH500 / AIME 2024 / OlympiadBench) | ✅ done |
| Segmentation, grading, KV-rollback engine, steering hooks, probe capture | ✅ done, tested |
| Incremental FoVer-PRM scoring (exact training format) | ✅ done, tested against full rescoring |
| Controller + per-checkpoint logging | ✅ done, smoke-tested on CPU |
| Tier 2 arithmetic checker; LLM→SymPy translator | ✅ done; translator not yet tested with a real code model |
| Baselines B1–B6 | ✅ done (vLLM path untested: needs Linux) |
| Verifier study scripts + gate | ✅ done |
| RQ1 probe + statistics | ✅ done |
| Metrics, paired tests, Pareto plots | ✅ done, tested |
| Model weights downloaded | ✅ done |
| Real-model smoke test | ✅ done |
| Cost measurement | ✅ done (about 4–5 min per problem on a T4) |
| Verifier study result (GO / NO-GO) | ⚠ NO-GO on 38 pairs; repeat with more |
| RQ1 result | ⬜ to do |
| Threshold tuning on dev | ⬜ to do |
| Main grid on R1-1.5B (MATH500, AIME 2024) | ⬜ to do |
| R1-7B runs | ⬜ to do (40 GB GPU) |
| AIME 2025/2026, HMMT in `data/custom/` | ⬜ to do |
| FOLIO + FoVer-Z3 as Tier 2 for logic | ⬜ not built |
| Second PRM (Qwen2.5-Math-PRM-7B) wrapper | ⬜ not built |
| Natural-error labels (LLM judge + 100 hand-checked) | ⬜ not built |
| Batched controller (several samples at once, faster) | ⬜ not built |
| Regenerate steering vectors / probe with `2. LRM-plans-CoT` | ⬜ to do (currently the authors' released files) |

## 8. Change log (add a line for every change or finished run)

| Date | Change |
| --- | --- |
| 2026-11-29 | Package written; 17 tests pass; CPU smoke test passes for all 6 methods; splits frozen. |
| 2026-11-29 | Fixed: confidence-exit treated a half-closed `\boxed{` as an answer; arithmetic checker missed `\frac`. |
| 2026-11-29 | Replaced the `3. efficient-reasoning` grader (returns `\frac{1}{2}` ≠ `0.5` here, ANTLR clash) with math-verify. |
| 2026-11-29 | Auto-switch to float16 on GPUs without bfloat16; 4-bit compute dtype follows it. |
| 2026-12-06 | Cloud-GPU dry runs: fixed two tests that left inputs on CPU, smoke-test GPU memory leak between methods; added `run_hf_batched_vanilla.py`; ProcessBench and gate scripts now write rows incrementally and take `--deadline_s`. Phase-1 run launched on a cloud GPU (2 × T4). |
| 2026-12-08 | Phase 2 run; `run_hf_batched_baselines.py` (B1–B4 batched, answer pass of budget forcing in small groups after an out-of-memory error). Stage-1 run as a notebook. Removed `run_hf_batched_vanilla.py` (replaced by `run_hf_batched_baselines.py --method vanilla`) and the unused vLLM script; the Phase-2 launcher is kept with its results in `results/phase2/`. |
| 2026-11-29 | Workspace reorganised for the pre-defense: base repos now in `../05_Base_Paper_Implementations/` (`BASE_REPOS` updated), planning docs in `../04_Research_Planning/`; run metadata now flags uncommitted changes in `adaptive_fover/`, `configs/`, `scripts/`. 17 tests pass. |
| 2026-12-24 | Fixed: vanilla and static steering now get the same forced answer at the end of the budget as the controller. Random-score control now draws from real verifier scores (the old one never triggered REVISE). Added `analyze_flag_persistence.py` and 3 tests. |

## 9. Rules that keep the results publishable

1. Every number in the thesis or a paper comes from a `results/<exp_id>/` folder, never from
   `05_Base_Paper_Implementations/0. Early prototype (demonstration only)/adaptive_fover_paper1_prototype.py` (its numbers are scripted).
2. Thresholds and λ settings are tuned on `dev` only, then frozen before any test run.
3. Report accuracy with 95% bootstrap CIs and paired tests (`summarize.py` does both).
4. Report total compute (policy + PRM + translator FLOPs), not only tokens.
5. Commit before each run: `meta.json` stores the git hash, and `-dirty` means uncommitted code was used.
6. Back up `results/**/generations.jsonl` outside git; those are the raw outputs reviewers may ask for.

## 10. Known limitations of the current code

* The controller decodes one sample at a time, so it is slow; budget GPU hours from step C, not from guesses.
* STOP needs a stated answer (`\boxed{}` or "the answer is …") inside the trace; R1 often states it only at the end, which limits early exit.
* The Tier-2 arithmetic checker only checks purely numeric equations (e.g. `37 - 7 = 30`); claims involving variables need the translator.
* The subprocess runner is a timeout and import allow-list, not a security sandbox; run model-written code only on machines you control.
* Steering vectors and the budget probe are the original authors' release for the R1-Distill models; other models need regenerated assets.
