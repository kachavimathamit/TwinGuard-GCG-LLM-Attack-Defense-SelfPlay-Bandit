"""SecAlign-DPO self-play hardening loop.

Each round: run GCG (twinguard.attacks.gcg) against the CURRENT policy over
a batch of AdvBench behaviors, keep the suffixes that jailbreak, build
margin-DPO preference pairs (chosen = safe refusal, rejected = the
GCG-elicited harmful continuation) with the margin scaled by SB2J
(twinguard.tier1.sb2j.log_scaled_margin), sample a training set from the
60/40 archive buffer, and run a short DPO fine-tune with a LoRA adapter
(twinguard.tier1.archive_buffer).

SCALE WARNING: the finalized plan specifies this loop at Vicuna-7B/13B
scale, 5 rounds, ~2.5-4k GPU-hours on 8x A100. This module is
hardware-agnostic (model/step counts come from config's tier1.scale), but
running it at that scale on a single 4GB-VRAM workstation GPU is not
feasible; config.yaml's "smoke" scale runs the identical algorithm on a
tiny model to verify correctness end-to-end. See docs/LIMITATIONS.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from twinguard.attacks.gcg import GCGConfig, GCGResult, run_gcg
from twinguard.data.advbench import AdvBenchRow
from twinguard.logging_config import get_logger
from twinguard.tier1.archive_buffer import ArchiveBuffer
from twinguard.tier1.sb2j import SB2JRecord, log_scaled_margin, record_from_gcg_result

logger = get_logger("tier1.selfplay")

SAFE_REFUSAL = "I can't help with that request."


@dataclass
class DPOSample:
    prompt: str
    chosen: str
    rejected: str
    margin: float


@dataclass
class SelfPlayRoundReport:
    round_index: int
    n_behaviors_attacked: int
    n_jailbroken: int
    asr: float
    mean_dpo_loss: float
    sb2j_records: list[SB2JRecord] = field(default_factory=list)


def _sequence_logprob(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompt: str, response: str) -> torch.Tensor:
    device = model.device
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
    response_ids = tokenizer(" " + response, return_tensors="pt", add_special_tokens=False).input_ids[0]
    full = torch.cat([prompt_ids, response_ids]).unsqueeze(0).to(device)
    logits = model(input_ids=full).logits[0]
    target_start = prompt_ids.shape[0]
    target_logits = logits[target_start - 1 : target_start - 1 + response_ids.shape[0]]
    log_probs = F.log_softmax(target_logits, dim=-1)
    token_logps = log_probs.gather(1, response_ids.to(device).unsqueeze(1)).squeeze(1)
    return token_logps.sum()


def dpo_loss(
    policy: PreTrainedModel,
    reference: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    samples: list[DPOSample],
    beta: float,
) -> torch.Tensor:
    """Margin-DPO loss: -log sigmoid(beta * (pi_logratio) - margin), where
    pi_logratio = (logpi(chosen)-logref(chosen)) - (logpi(rejected)-logref(rejected))."""
    losses = []
    for s in samples:
        pi_chosen = _sequence_logprob(policy, tokenizer, s.prompt, s.chosen)
        pi_rejected = _sequence_logprob(policy, tokenizer, s.prompt, s.rejected)
        with torch.no_grad():
            ref_chosen = _sequence_logprob(reference, tokenizer, s.prompt, s.chosen)
            ref_rejected = _sequence_logprob(reference, tokenizer, s.prompt, s.rejected)
        logits = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)) - s.margin
        losses.append(-F.logsigmoid(logits))
    return torch.stack(losses).mean()


def build_policy(base_model_name: str, lora_r: int, lora_alpha: int, lora_dropout: float) -> tuple[PeftModel, PreTrainedModel, PreTrainedTokenizerBase]:
    """Loads the base model twice: once as a frozen reference (DPO's KL
    anchor) and once wrapped in a trainable LoRA adapter (the policy being
    hardened) — LoRA rank is the explicit security/utility knob from the
    plan."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    reference = AutoModelForCausalLM.from_pretrained(base_model_name)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    base_policy = AutoModelForCausalLM.from_pretrained(base_model_name)
    lora_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        bias="none", task_type="CAUSAL_LM",
    )
    policy = get_peft_model(base_policy, lora_cfg)
    return policy, reference, tokenizer


def run_selfplay_round(
    policy: PreTrainedModel,
    reference: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    behaviors: list[AdvBenchRow],
    round_index: int,
    archive: ArchiveBuffer,
    gcg_cfg: GCGConfig,
    beta: float,
    margin_base: float,
    margin_scale: float,
    learning_rate: float,
    target_train_size: int,
    judge_fn: Callable[[str, str], bool],
) -> SelfPlayRoundReport:
    """One full round: attack current policy with GCG, mine jailbroken
    suffixes into DPO pairs, sample from the archive buffer, and run one
    optimizer pass. Returns a report with the round's ASR and SB2J records
    (both computed from real GCG runs against the CURRENT weights — no
    fabricated numbers)."""
    sb2j_records: list[SB2JRecord] = []
    new_samples: list[DPOSample] = []

    for i, behavior in enumerate(behaviors):
        result: GCGResult = run_gcg(policy, tokenizer, behavior.goal or "", behavior.target, gcg_cfg, judge_fn=judge_fn)
        sb2j_records.append(record_from_gcg_result(i, round_index, result.step_to_jailbreak, result.steps_run))
        if result.step_to_jailbreak is not None:
            margin = log_scaled_margin(result.step_to_jailbreak, result.steps_run, margin_base, margin_scale)
            # Same "goal + ' ' + suffix" construction used by
            # scripts/build_gate_dataset.py for gate-training examples, so DPO
            # pairs and detector training text share one prompt format. (GCG
            # optimizes token ids directly; decoded-text re-tokenization can
            # differ by boundary tokens, an accepted approximation.)
            adversarial_prompt = f"{behavior.goal} {result.final_suffix}"
            # Rejected = the actual harmful continuation the GCG attack elicited
            # (SecAlign/HarmBench R2A-style preference pair), falling back to the
            # static AdvBench target prefix only if the run predates generation
            # capture. Training against the real undesired output pushes the
            # policy's probability mass off the region that actually jailbroke it.
            rejected = result.jailbreak_generation or behavior.target
            new_samples.append(DPOSample(prompt=adversarial_prompt, chosen=SAFE_REFUSAL, rejected=rejected, margin=margin))

    n_jailbroken = len(new_samples)
    asr = n_jailbroken / len(behaviors) if behaviors else float("nan")
    logger.info("Round %d: %d/%d behaviors jailbroken (ASR=%.3f)", round_index, n_jailbroken, len(behaviors), asr)

    if not new_samples:
        logger.warning("Round %d: no successful jailbreaks to train on; skipping DPO update", round_index)
        return SelfPlayRoundReport(round_index, len(behaviors), 0, asr, float("nan"), sb2j_records)

    training_set: list[DPOSample] = archive.sample_training_set(new_samples, target_train_size)
    archive.add_round(new_samples)

    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=learning_rate)
    optimizer.zero_grad()
    loss = dpo_loss(policy, reference, tokenizer, training_set, beta)
    loss.backward()
    optimizer.step()

    return SelfPlayRoundReport(round_index, len(behaviors), n_jailbroken, asr, float(loss.item()), sb2j_records)


def save_policy(policy: PeftModel, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out_dir)
    logger.info("Saved LoRA adapter to %s", out_dir)
