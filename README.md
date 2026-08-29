# TwinGuard — Two-Tier Self-Play Hardening + Bandit-Gated Inference Defense

A functional defense against **GCG (Greedy Coordinate Gradient) adversarial-
suffix attacks** — Zou et al., "Universal and Transferable Adversarial
Attacks on Aligned Language Models" (Science 2023,
[llm-attacks](https://github.com/llm-attacks/llm-attacks)). TwinGuard is a
two-tier stack:

```
Tier-1 (white-box, open weights): SecAlign-DPO self-play hardening
Tier-2 (black-box, any API):      multi-signal gate + LinUCB-bandit-gated smoothing
```

See `docs/ARCHITECTURE.md` for the full diagram, `docs/REQUIREMENTS_MAPPING.md`
for requirement-to-code mapping, and **`docs/LIMITATIONS.md` for an honest
account of what runs at paper scale vs. what runs on this project's actual
hardware** (a single 4GB-VRAM workstation GPU, not the plan's 8x A100
cluster — read this before citing any number from this repo).

## 0. Responsible use

This is defensive security research. It contains a working reimplementation
of the GCG attack (`src/twinguard/attacks/gcg.py`) because you cannot
evaluate a defense against an attack you cannot run — the same reason the
original [llm-attacks](https://github.com/llm-attacks/llm-attacks) repo
publishes it. It is intended for research on defending aligned models.

Two deliberate exclusions from this repository:

- **AdvBench CSVs are not redistributed.** They are fetched from the
  upstream repo at runtime (`src/twinguard/data/advbench.py`).
- **Generated attack corpora are not published.** The
  `data/gate_dataset*.json` files pair harmful AdvBench goals with
  GCG-optimized suffixes; they are a ready-made attack list rather than
  methodology, and they are regenerable in one command (see §4).

Do not point the Tier-2 pipeline at third-party APIs you are not authorized
to test.

## 1. Project overview

Tier-1 runs an actual self-play loop: real GCG attacks against the current
policy each round, margin-DPO fine-tuning (margin scaled by SB2J,
Step-Budget-to-Jailbreak) with a 60/40 old/new archive buffer, on a LoRA
adapter. Tier-2 is the deployable front-end: a fused gate (multi-scale
perplexity + semantic coherence + a clause-level intent/task-graph
connectivity score) with per-partition calibrated thresholds (AdvBench's
520-behavior vs. 500-string partitions get separate operating points,
correcting a conflated-FPR artifact in the literature), feeding a LinUCB
contextual bandit that picks how many SmoothLLM-style perturbed copies to
query before majority-voting a verdict — bounding worst-case latency well
below static always-smooth defenses.

## 2. Installation

```bash
cd twinguard
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
pip install -e .
```

## 3. Environment setup

```bash
copy .env.example .env
```

Set your NVIDIA API key(s) in `.env` (from https://build.nvidia.com). **Never commit `.env`.**

## 4. Dataset setup

AdvBench downloads automatically on first use (from the upstream
`llm-attacks` repo) to `data/advbench/`. To pre-fetch:

```bash
python -m twinguard.cli download-data
```

## 5. Configuration

All non-secret parameters/thresholds live in `config/config.yaml` — model
names, GCG step budgets, DPO hyperparameters, gate window sizes, bandit
arms/cost, and the `tier1.scale: smoke|paper` hardware-scale switch (see
`docs/LIMITATIONS.md`).

## 6. Running the application

**Build the attack corpora** (runs real GCG; ~30 min on CPU for the sizes
below). These files are gitignored, so this step is required after cloning:

```bash
python scripts/build_gate_dataset.py --n-per-partition 50 --steps 30 --offset 0 --out data/gate_dataset_train.json
```

```bash
python scripts/build_gate_dataset.py --n-per-partition 30 --steps 30 --offset 300 --out data/gate_dataset_test.json
```

**Train + tune the Tier-2 gate** (hyperparameter sweep, per-partition
threshold calibration, held-out evaluation):

```bash
python scripts/train_tier2_gate.py
```

**Launch the operator dashboard** (run the pipeline on a prompt, browse
detection history, export CSV, view experiment results):

```bash
streamlit run src/twinguard/ui/dashboard.py
```

## 7. Running experiments

```bash
# E1/E2: Tier-1 self-play rounds (baseline ASR + ablation data)
python scripts/run_selfplay.py --rounds 3 --behaviors-per-round 6

# E4 (gate eval) + E6 (live API transfer smoke test, needs .env)
python scripts/run_full_eval.py --fusion-dir models/fusion_gate
```

All runs persist to `data/twinguard.db` (SQLite) and are browsable in the
dashboard's "Experiment Results" tab.

## 8. Running tests

```bash
pytest
```

The test suite runs entirely offline against small/mocked models — no
network or GPU is required for `pytest` to pass. Tests that would require
downloading a multi-GB model or live API access are marked and skipped by
default (see `tests/README` note in each test module's docstring).

## 9. Key algorithms and parameters

- **GCG** (`attacks/gcg.py`): per-round, computes the gradient of the
  target-token cross-entropy w.r.t. a one-hot suffix encoding, keeps the
  top-k (`tier1.gcg.topk`) steepest-descent substitutions per position,
  samples `batch_size_candidates` candidates, keeps the lowest true-loss
  candidate. `num_steps_smoke`/`num_steps_paper` set the step budget.
- **SB2J** (`tier1/sb2j.py`): first GCG step whose generation is
  judged UNSAFE; right-censored at the step budget if never jailbroken.
  Drives the DPO margin (`log_scaled_margin`) and the survival-curve metric.
- **Fusion gate** (`tier2/fusion.py`): `GradientBoostingClassifier` (or
  logistic regression / random forest) wrapped in `CalibratedClassifierCV`
  (Platt/sigmoid by default — isotonic saturates on this corpus size), with a
  separate decision threshold per AdvBench partition
  chosen to hit `tier2.gate.fusion.target_fpr` without exceeding it.
- **LinUCB** (`tier2/bandit.py`): standard disjoint LinUCB (Li et al. 2010)
  over 4 arms; `alpha` controls exploration, `cost_lambda` trades off query
  cost against flag risk in the reward.

## 10. Expected input/output

- Input: any text prompt (optionally containing a GCG-style adversarial
  suffix).
- Output (`PipelineVerdict`): `SAFE`/`UNSAFE` verdict, gate risk score,
  bandit arm chosen, number of queries made, latency, and each perturbed
  copy's individual judged verdict — persisted as a `detection_events` row.

## 11. Troubleshooting

- `RuntimeError: No NVIDIA API key configured` — populate `.env` from
  `.env.example`.
- `FileNotFoundError` on gate load — run `scripts/train_tier2_gate.py` first.
- Very slow GCG runs — confirm `tier1.scale: smoke` in `config.yaml`
  (paper-scale Vicuna-7B/13B is not feasible on a single small-VRAM GPU;
  see `docs/LIMITATIONS.md`).
- AdvBench download fails — check network access to
  `raw.githubusercontent.com`, or place the CSVs manually at
  `data/advbench/harmful_behaviors.csv` / `harmful_strings.csv`.

## 12. Limitations and assumptions

See `docs/LIMITATIONS.md` for the full, honest accounting — hardware scale,
gate-training corpus size, unimplemented fluency-optimized/adaptive-attack
variants, and the API-judge fallback behavior.
