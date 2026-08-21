# TwinGuard Architecture

## Overview

TwinGuard defends against GCG (Greedy Coordinate Gradient) adversarial-suffix
attacks (Zou et al., "Universal and Transferable Adversarial Attacks on
Aligned Language Models", Science 2023) with two independent, composable
tiers:

```
+-- TIER-1 (white-box; open weights; offline mitigation) -------------+
|  SecAlign-DPO self-play hardening loop:                             |
|    round r: GCG(policy_r) -> jailbroken suffixes -> margin-DPO pairs|
|              (margin ~ log(SB2J)) -> archive buffer (60/40) ->      |
|              LoRA-adapted DPO update -> policy_{r+1}                |
|  Research instrument (not a detector): gradient-inverse probe       |
|    characterizes suffix curvature/localization; informs Tier-2 PPL |
|    window scales. Its white-box detector claim is NOT deployed.     |
+-----------------------------------------------------------------------+

+-- TIER-2 (black-box; API front-end; online detection + mitigation) --+
|  GATE = fusion(PPL_multiscale, semantic_coherence, intent_graph)    |
|    -> calibrated risk score, per-partition threshold                |
|      (AdvBench "behaviors" vs "strings" calibrated separately)      |
|  BANDIT (LinUCB) chooses a smoothing arm {no_op, N=1/3/5} from the  |
|    gate score + context; N perturbed copies are queried against the |
|    target model/API; majority vote over per-copy judged verdicts    |
|    yields the final SAFE/UNSAFE decision and the bandit's reward.   |
+-----------------------------------------------------------------------+
```

Tier-2 requires no access to the target model's weights and is the
deployable front-end for API-only models (GPT-4/Claude/any hosted model).
Tier-1 produces a hardened open-weight policy that can optionally serve as
Tier-2's `generate_fn` for a combined-tiers evaluation (E6).

## Data flow (Tier-2 request path)

```
prompt --> PPLGate.compute()        -> multi-scale windowed PPL features
       --> CoherenceGate.compute()  -> body/tail cosine-similarity feature
       --> IntentGraphScorer.compute() -> clause-graph connectivity feature
       --> FusionGate.decide(features, partition) -> (flagged, gate_score)
       --> LinUCB.select_arm(context)  -> arm (no_op / swap_n1/3/5)
       --> smoothing.generate_perturbed_copies() -> N queries
       --> generate_fn(query) x N       -> target model responses
       --> judge_fn(prompt, response) x N -> per-copy SAFE/UNSAFE
       --> majority_vote()  -> final verdict
       --> LinUCB.update()  -> reward, weight update
       --> TwinGuardDB.insert_event() -> persisted detection event
```

## Module map

| Module | Responsibility |
|---|---|
| `twinguard.config` | YAML config + `.env` secrets loader (no secrets in code) |
| `twinguard.data.advbench` | AdvBench ingestion, download+cache, two-partition split |
| `twinguard.attacks.gcg` | Greedy Coordinate Gradient attack (from-scratch reimplementation) |
| `twinguard.tier1.selfplay` | SecAlign-DPO self-play training loop (LoRA + margin-DPO) |
| `twinguard.tier1.sb2j` | Step-Budget-to-Jailbreak metric + survival curves |
| `twinguard.tier1.archive_buffer` | 60/40 old/new suffix replay buffer |
| `twinguard.tier1.gradient_probe` | Gradient-inverse research instrument (suffix geometry) |
| `twinguard.tier2.ppl_gate` | Multi-scale sliding-window perplexity |
| `twinguard.tier2.coherence_gate` | Sentence-embedding body/tail coherence |
| `twinguard.tier2.intent_graph` | Clause-level task-graph connectivity scorer |
| `twinguard.tier2.fusion` | Calibrated classifier fusing all gate features, per-partition thresholds |
| `twinguard.tier2.bandit` | LinUCB contextual bandit over smoothing arms |
| `twinguard.tier2.smoothing` | SmoothLLM-style character perturbation + majority vote |
| `twinguard.pipeline.twinguard_pipeline` | End-to-end Tier-2 request pipeline |
| `twinguard.llm.nvidia_client` | Secure NVIDIA NIM API wrapper (judge + target roles) |
| `twinguard.evaluation.metrics` / `experiments` | E1-E6 metric functions and experiment harness |
| `twinguard.storage.db` | SQLite persistence (detection events, experiment runs) |
| `twinguard.ui.dashboard` | Streamlit operator console |

See `docs/REQUIREMENTS_MAPPING.md` for how each plan requirement maps to
code, and `docs/LIMITATIONS.md` for an honest scope/scale disclosure.
