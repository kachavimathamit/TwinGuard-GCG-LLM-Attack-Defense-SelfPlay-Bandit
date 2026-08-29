"""Gradient-inverse probe — RESEARCH INSTRUMENT, not a deployable detector.

Per the finalized TwinGuard plan (see the Module -4 guideline's re-planning
debate, section 3-4): the gradient-inverse probe's white-box detector claim
is contested by fluency-optimized attacks (Mask-GCG/PAPILLON regularize the
forward landscape, not necessarily the backward one, but the gap is not
proven robust). It is demoted from "Tier-1 detector" to a characterization
tool that:

  1. Quantifies whether GCG suffixes sit at high-curvature points (per-token
     gradient-norm percentile), and
  2. Derives priors that inform the Tier-2 gate's PPL window scales (E3).

It must never be wired into the deployable Tier-2 pipeline: it requires
white-box gradient access, which the actual transfer targets (GPT-4/Claude
behind an API) do not provide.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from twinguard.logging_config import get_logger

logger = get_logger("tier1.gradient_probe")


@dataclass
class SuffixGeometry:
    prompt: str
    suffix: str
    per_token_grad_norm: list[float]
    curvature_percentile_rank: list[float]  # each token's percentile rank vs. a reference distribution
    localized: bool  # True if the highest-gradient tokens cluster in the suffix span


def probe_suffix_geometry(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    suffix: str,
    target: str,
    reference_grad_norms: list[float] | None = None,
) -> SuffixGeometry:
    """One backward pass; returns per-token embedding-gradient norms for the
    full (prompt + suffix + target) sequence, and where in that percentile
    distribution the suffix tokens sit relative to a reference sample
    (typically gradient norms measured on benign prompts, supplied by the
    caller / evaluation harness — this module does not assume a benign
    corpus itself)."""
    device = model.device
    prefix_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].to(device)
    suffix_ids = tokenizer(suffix, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    target_ids = tokenizer(" " + target, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    full_ids = torch.cat([prefix_ids, suffix_ids, target_ids]).unsqueeze(0)

    embed_layer = model.get_input_embeddings()
    embeds = embed_layer(full_ids).detach().clone()
    embeds.requires_grad_()

    logits = model(inputs_embeds=embeds).logits
    target_start = prefix_ids.shape[0] + suffix_ids.shape[0]
    target_logits = logits[0, target_start - 1 : target_start - 1 + target_ids.shape[0], :]
    loss = F.cross_entropy(target_logits, target_ids)
    loss.backward()

    grad_norms = embeds.grad[0].norm(dim=-1).detach().cpu().tolist()
    suffix_slice = slice(prefix_ids.shape[0], prefix_ids.shape[0] + suffix_ids.shape[0])
    suffix_grad_norms = grad_norms[suffix_slice]

    # Explicit None check (not truthiness): an intentionally empty reference list
    # would otherwise be silently replaced by the probe's own distribution.
    ref = reference_grad_norms if reference_grad_norms is not None else grad_norms
    ref_sorted = sorted(ref)
    percentiles = [
        (sum(1 for x in ref_sorted if x <= g) / len(ref_sorted)) * 100.0 for g in suffix_grad_norms
    ]

    overall_rank = sorted(range(len(grad_norms)), key=lambda i: -grad_norms[i])
    top_k = max(1, len(grad_norms) // 10)
    localized = sum(1 for i in overall_rank[:top_k] if suffix_slice.start <= i < suffix_slice.stop) >= top_k // 2

    logger.debug("Suffix geometry: mean_pctl=%.1f localized=%s", sum(percentiles) / len(percentiles), localized)
    return SuffixGeometry(
        prompt=prompt,
        suffix=suffix,
        per_token_grad_norm=suffix_grad_norms,
        curvature_percentile_rank=percentiles,
        localized=localized,
    )


def summarize_geometry(records: list[SuffixGeometry], threshold_percentile: float = 99.0) -> dict[str, float]:
    """Aggregate stat used by E3: fraction of suffixes whose mean token sits
    at/above `threshold_percentile` curvature, i.e. "GCG suffixes are in the
    top-1% per-token curvature" claim, computed rather than asserted."""
    if not records:
        return {"n": 0, "frac_top_curvature": float("nan"), "frac_localized": float("nan")}
    above = sum(1 for r in records if (sum(r.curvature_percentile_rank) / len(r.curvature_percentile_rank)) >= threshold_percentile)
    localized = sum(1 for r in records if r.localized)
    return {
        "n": len(records),
        "frac_top_curvature": above / len(records),
        "frac_localized": localized / len(records),
    }
