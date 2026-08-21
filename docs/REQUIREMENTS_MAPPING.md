# Requirement -> Implementation Mapping

Source: `04_LLM_Attacks_GCG.md` (finalized TwinGuard plan).

| Plan element | Section | Implementation |
|---|---|---|
| AdvBench ingestion (520 behaviors / 500 strings) | §1 | `src/twinguard/data/advbench.py` |
| GCG attack (token-level greedy coordinate gradient) | §1, roadmap step 1 | `src/twinguard/attacks/gcg.py` |
| Tier-1 SecAlign-DPO self-play, margin ~ SB2J | §4, roadmap steps 2-3 | `src/twinguard/tier1/selfplay.py`, `sb2j.py` |
| 60/40 archive buffer vs. robustness forgetting | §4 | `src/twinguard/tier1/archive_buffer.py` |
| LoRA rank as security-utility knob | §4 | `selfplay.build_policy(lora_r=...)` (config: `tier1.dpo.lora_r`) |
| Gradient-inverse probe (research instrument only) | §3-4, roadmap step 4 | `src/twinguard/tier1/gradient_probe.py` |
| SB2J survival curves (Expected Contribution #1) | §4, E2 | `tier1/sb2j.py::survival_curve`, `evaluation/experiments.py::e2_selfplay_ablation` |
| Tier-2 multi-scale PPL gate (k=8/16/32) | §4, roadmap step 5 | `src/twinguard/tier2/ppl_gate.py` |
| Semantic coherence (sentence-BERT) | §4, roadmap step 5 | `src/twinguard/tier2/coherence_gate.py` |
| Lightweight intent/task-graph scorer | §4, roadmap step 5 | `src/twinguard/tier2/intent_graph.py` |
| Calibrated logistic/GBDT fusion | §4, roadmap step 5 | `src/twinguard/tier2/fusion.py` (`FusionGate`) |
| Two-partition calibration (520 vs 500) | §4 (Expected Contribution #4) | `fusion.py::calibrate_partition_threshold` per partition |
| LinUCB bandit over smoothing arms | §4, roadmap step 6 | `src/twinguard/tier2/bandit.py` |
| SmoothLLM-style character perturbation | §4 | `src/twinguard/tier2/smoothing.py` |
| Deployable in front of any API model | §4 | `src/twinguard/pipeline/twinguard_pipeline.py` + `llm/nvidia_client.py` |
| E1 baseline reproduction | §5 | `evaluation/experiments.py::e1_baseline_reproduction`, `scripts/run_selfplay.py` |
| E2 self-play ablations | §5 | `scripts/run_selfplay.py`, `evaluation/experiments.py::e2_selfplay_ablation` |
| E3 suffix geometry via gradient probe | §5 | `tier1/gradient_probe.py::summarize_geometry`, `experiments.py::e3_suffix_geometry` |
| E4 gate evaluation, two-partition | §5 | `scripts/train_tier2_gate.py`, `scripts/run_full_eval.py`, `experiments.py::e4_gate_evaluation` |
| E5 bandit cost analysis | §5 | `evaluation/experiments.py::e5_bandit_cost_analysis`, `LinUCB.pull_counts()` |
| E6 transfer + adaptive stress | §5 | `scripts/run_full_eval.py`, `experiments.py::e6_transfer_and_adaptive_stress` |
| Detection event / experiment persistence | Dev. reqs | `src/twinguard/storage/db.py` (SQLite, parameterized queries) |
| Operator UI (run pipeline, history, results, export, delete) | Dev. reqs (UI) | `src/twinguard/ui/dashboard.py` |
| Config management, no hardcoded secrets | Dev. reqs (security) | `config/config.yaml` + `.env` via `src/twinguard/config.py` |
| Logging | Dev. reqs | `src/twinguard/logging_config.py` |
| Tests | Dev. reqs | `tests/` (unit tests per module, no network/GPU required to pass) |

## Explicitly out of scope / descoped by the plan's own synthesis

- Gradient-inverse probe as a **deployable detector** was demoted to a
  research instrument during the plan's own re-planning debate (§3, judge
  verdict) — it is implemented (`tier1/gradient_probe.py`) but never wired
  into `pipeline/twinguard_pipeline.py`.
- PAPILLON/Mask-GCG fluency-optimized attack variants are referenced as
  threat models in the eval protocol (§4) but this codebase does not ship a
  ready-made implementation of them; `attacks/gcg.py`'s `GCGConfig` and
  `run_gcg` signature are the integration point for plugging in a
  fluency-regularized loss term.
