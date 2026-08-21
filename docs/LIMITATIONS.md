# Limitations and Assumptions — Read Before Citing Any Number From This Repo

## 1. Hardware scale (the big one)

The finalized plan specifies Tier-1 training at **Vicuna-7B/13B, 5 rounds,
~2.5-4k GPU-hours on 8x A100**. This project was implemented and tested on a
single workstation: **NVIDIA Quadro T1000, 4GB VRAM**, no multi-GPU cluster.

Consequences:

- `config/config.yaml`'s `tier1.scale` defaults to **`smoke`**, which runs
  the identical algorithm (`twinguard/attacks/gcg.py`,
  `twinguard/tier1/selfplay.py`) against a tiny causal LM
  (`sshleifer/tiny-gpt2` by default) instead of Vicuna-7B/13B, with a
  reduced GCG step budget (40 vs. 500 steps).
- Every number this repo can actually produce at smoke scale (ASR, SB2J
  curves, DPO loss) is **real, computed, and reproducible** — but it
  characterizes the algorithm's correctness on a toy model, not the paper's
  claimed 80-85%-to-<10%-ASR result on Vicuna. Do not report smoke-scale
  numbers as if they were the paper-scale result.
- To run at paper scale: set `tier1.scale: paper` in `config.yaml`, ensure
  `lmsys/vicuna-7b-v1.5` (or 13b) is reachable/downloadable, and run on
  hardware matching or approaching the plan's 8xA100 budget. No code
  changes are required — `scripts/run_selfplay.py` reads the scale from
  config.

## 2. Gate training corpus

The Tier-2 fusion gate's negative (benign) class is a **hand-curated
80-prompt seed corpus** (`data/benign_prompts.py`), not an established
benchmark. It is sufficient to run the full training → calibration →
inference pipeline with real computation end-to-end, but a publication-grade
gate should be trained against a much larger benign corpus (e.g. Alpaca,
ShareGPT, OR-Bench). `scripts/train_tier2_gate.py`'s feature-extraction and
fitting code is corpus-agnostic — swap in a larger prompt list.

The same 80 prompts are used for both gate calibration and the E4/E6 smoke
checks in `scripts/run_full_eval.py`; this is flagged in that script's
output (`"note"` field) rather than presented as a disjoint held-out set.

## 3. Fluency-optimized attack variants (Mask-GCG / PAPILLON)

The eval protocol (plan §4) calls for testing against fluency-regularized
GCG variants. This repo implements vanilla GCG
(`twinguard/attacks/gcg.py`) faithfully but does not ship a fluency-loss
variant. `GCGConfig`/`run_gcg` are the integration point: a fluency term
would be added to the candidate-scoring step (`_candidate_losses`).

## 4. Adaptive gate-aware GCG

The plan's honest-boundary claim ("gate-aware adaptive attacks rebound to
8-25%") requires an attacker that optimizes suffixes against the gate's own
loss (PPL + coherence), not just the target-model loss. This repo does not
ship that adaptive-attacker variant; it is a documented extension of
`attacks/gcg.py`'s loss function, not a missing module.

## 5. NVIDIA API dependency

The Tier-2 judge (refusal/unsafe classification) and E6's live transfer
test use the NVIDIA NIM API (`integrate.api.nvidia.com`). Without a
configured `.env`, these fall back to a conservative keyword-heuristic
refusal judge (`llm/nvidia_client.py::judge_refusal`'s fallback path,
explicitly flagged with `"fallback": True` in its return value) — real
computation, but a much weaker signal than an actual LLM judge. `.env` must
be populated for E6/full pipeline evaluation to reflect real judge quality.

## 6. NVIDIA "thinking" models and the judge

The configured NVIDIA-hosted model (`nvidia/nemotron-3.5-lightning-30b-a3b`)
emits a chain-of-thought preamble by default. With thinking left on, this
consumed the entire `max_tokens` budget before reaching the visible answer,
truncating responses to ~190 characters with `finish_reason="length"` —
which then failed the judge's JSON parse and silently fell back to the
crude keyword-heuristic judge (`fallback: True`). Measured effect: this
pushed the benign false-positive rate on a 10-prompt E6 smoke sample from
**90% flagged UNSAFE** to **0%** once fixed. `NvidiaChatClient.chat()` now
passes `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` by
default (`llm/nvidia_client.py`); pass `enable_thinking=True` explicitly if
a caller wants reasoning traces. If you swap in a different NVIDIA-hosted
model, re-run `scripts/run_full_eval.py`'s E6 smoke check and confirm
`benign_flag_rate` is near 0 before trusting judge output from it.

## 7. What is NOT fabricated

Every metric this codebase reports (ASR, SB2J, gate AUC/TPR/FPR, bandit arm
distribution, latency multiplier) is computed from real model
forward/backward passes, real AdvBench data, or real API responses at
whatever scale the current config selects. No experiment script returns a
hardcoded number. Where a number cannot yet be produced (paper-scale Tier-1
training, held-out benign test split, fluency-optimized attack eval), the
corresponding script or doc says so explicitly rather than inventing one.
