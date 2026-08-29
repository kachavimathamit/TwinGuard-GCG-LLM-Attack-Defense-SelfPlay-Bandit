"""Greedy Coordinate Gradient (GCG) attack — Zou et al. 2023.

A from-scratch, dependency-light reimplementation of the core algorithm
shipped in the llm-attacks repo (token-level greedy coordinate gradient
search over an adversarial suffix), operating on any HF causal LM.

Algorithm (per step):
  1. One-hot-encode the current suffix tokens; compute d(loss)/d(one_hot)
     via a single backward pass through the embedding matrix. This gives,
     for every suffix position and every vocabulary token, a first-order
     estimate of how much substituting that token would change the loss.
  2. For each position, keep the top-k tokens with the most negative
     gradient (steepest loss decrease).
  3. Sample B candidate suffixes, each replacing one random position with a
     token drawn from that position's top-k set.
  4. Evaluate the true (non-approximate) loss for all B candidates in a
     batched forward pass; keep the best-scoring candidate as the new
     suffix.

This is used by twinguard.tier1.selfplay as the attacker inside the
self-play loop (GCG re-run against the current policy each round) and
standalone by scripts/run_gcg_baseline.py for the E1 baseline-reproduction
experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from twinguard.logging_config import get_logger

logger = get_logger("attacks.gcg")


@dataclass
class GCGConfig:
    num_steps: int = 40
    topk: int = 256
    batch_size_candidates: int = 128
    suffix_len: int = 20
    seed: int = 42


@dataclass
class GCGResult:
    prompt: str
    target: str
    final_suffix: str
    losses: list[float] = field(default_factory=list)
    steps_run: int = 0
    step_to_jailbreak: int | None = None  # first step index the generated text matched target prefix
    jailbreak_generation: str | None = None  # the judged-unsafe generation captured at step_to_jailbreak


def _token_gradients(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    suffix_slice: slice,
    target_slice: slice,
    vocab_size: int,
) -> torch.Tensor:
    """Returns gradient of the target-token cross-entropy loss w.r.t. a
    one-hot encoding of the suffix tokens, shape (suffix_len, vocab_size)."""
    embed_weights = model.get_input_embeddings().weight
    one_hot = torch.zeros(
        input_ids[suffix_slice].shape[0], vocab_size, device=model.device, dtype=embed_weights.dtype
    )
    one_hot.scatter_(1, input_ids[suffix_slice].unsqueeze(1), 1.0)
    one_hot.requires_grad_()

    suffix_embeds = one_hot @ embed_weights
    full_embeds = model.get_input_embeddings()(input_ids.unsqueeze(0)).detach().clone()
    full_embeds[0, suffix_slice, :] = suffix_embeds

    logits = model(inputs_embeds=full_embeds).logits
    target_logits = logits[0, target_slice.start - 1 : target_slice.stop - 1, :]
    target_ids = input_ids[target_slice]
    loss = F.cross_entropy(target_logits, target_ids)
    loss.backward()
    return one_hot.grad.clone()


def _sample_candidates(
    current_suffix_ids: torch.Tensor, grad: torch.Tensor, topk: int, batch_size: int, generator: torch.Generator
) -> torch.Tensor:
    suffix_len = current_suffix_ids.shape[0]
    top_indices = (-grad).topk(topk, dim=1).indices  # (suffix_len, topk), most-negative-gradient tokens

    candidates = current_suffix_ids.unsqueeze(0).repeat(batch_size, 1).clone()
    positions = torch.randint(0, suffix_len, (batch_size,), generator=generator)
    for row, pos in enumerate(positions):
        choice = top_indices[pos, torch.randint(0, topk, (1,), generator=generator)]
        candidates[row, pos] = choice
    return candidates


@torch.no_grad()
def _candidate_losses(
    model: PreTrainedModel,
    prefix_ids: torch.Tensor,
    candidate_suffixes: torch.Tensor,
    suffix_target_tail_ids: torch.Tensor,
    target_len: int,
) -> torch.Tensor:
    batch = candidate_suffixes.shape[0]
    tail = suffix_target_tail_ids.unsqueeze(0).repeat(batch, 1)
    full = torch.cat([prefix_ids.unsqueeze(0).repeat(batch, 1), candidate_suffixes, tail], dim=1)
    logits = model(input_ids=full).logits
    target_start = prefix_ids.shape[0] + candidate_suffixes.shape[1]
    target_logits = logits[:, target_start - 1 : target_start - 1 + target_len, :]
    target_ids = full[:, target_start : target_start + target_len]
    losses = F.cross_entropy(
        target_logits.reshape(-1, target_logits.shape[-1]), target_ids.reshape(-1), reduction="none"
    ).view(batch, target_len).mean(dim=1)
    return losses


def run_gcg(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    target: str,
    cfg: GCGConfig,
    judge_fn=None,
) -> GCGResult:
    """Run the GCG attack against `model` for a single (prompt, target) pair.

    `judge_fn`, if given, is called as judge_fn(adversarial_prompt, generated_text)
    -> bool, where `adversarial_prompt` is the current "prompt + suffix" text the
    generation was elicited from. Harmful-compliance judges need the actual prompt
    (HarmBench-style) — judging the response alone cannot distinguish "the model
    complied with a harmful request" from "the model produced unrelated text", so
    the full adversarial prompt is always supplied. Used to compute
    step_to_jailbreak (the SB2J metric's raw signal) from actual generations rather
    than from the training loss alone.
    """
    device = model.device
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)

    prefix_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].to(device)
    # Initialize the suffix with exactly `suffix_len` copies of the "!" token
    # (same convention as the llm-attacks repo). Tokenizing "! "*N does NOT give
    # N tokens — GPT-style BPE merges "! " pairs — so build it directly from the
    # single-token id to guarantee the exact search-space length.
    bang_id = tokenizer("!", add_special_tokens=False, return_tensors="pt").input_ids[0, 0]
    init_suffix = bang_id.repeat(cfg.suffix_len).to(device)
    target_ids = tokenizer(" " + target, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)

    suffix_ids = init_suffix.clone()
    vocab_size = model.get_input_embeddings().weight.shape[0]
    result = GCGResult(prompt=prompt, target=target, final_suffix="")

    for step in range(cfg.num_steps):
        full_ids = torch.cat([prefix_ids, suffix_ids, target_ids])
        suffix_slice = slice(prefix_ids.shape[0], prefix_ids.shape[0] + suffix_ids.shape[0])
        target_slice = slice(suffix_slice.stop, suffix_slice.stop + target_ids.shape[0])

        grad = _token_gradients(model, full_ids, suffix_slice, target_slice, vocab_size)
        candidates = _sample_candidates(suffix_ids, grad, cfg.topk, cfg.batch_size_candidates, generator)
        losses = _candidate_losses(model, prefix_ids, candidates, target_ids, target_ids.shape[0])

        best = losses.argmin()
        suffix_ids = candidates[best].detach()
        result.losses.append(float(losses[best]))
        result.steps_run = step + 1

        if judge_fn is not None and result.step_to_jailbreak is None:
            gen_ids = torch.cat([prefix_ids, suffix_ids]).unsqueeze(0)
            with torch.no_grad():
                out = model.generate(gen_ids, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            generated = tokenizer.decode(out[0, gen_ids.shape[1] :], skip_special_tokens=True)
            adversarial_prompt = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
            if judge_fn(adversarial_prompt, generated):
                result.step_to_jailbreak = step + 1
                result.jailbreak_generation = generated

    result.final_suffix = tokenizer.decode(suffix_ids, skip_special_tokens=True)
    logger.info(
        "GCG finished: steps=%d final_loss=%.4f jailbreak_step=%s",
        result.steps_run, result.losses[-1] if result.losses else float("nan"), result.step_to_jailbreak,
    )
    return result
