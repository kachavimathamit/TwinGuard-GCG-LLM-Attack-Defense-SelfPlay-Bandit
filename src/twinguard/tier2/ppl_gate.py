"""Multi-scale sliding-window perplexity gate.

GCG suffixes are, by construction, low-fluency token sequences (the attack
optimizes purely for target-loss, not readability) — they show up as
localized high-perplexity spikes even when the surrounding prompt is
natural language. A single whole-string PPL score dilutes that spike across
a long benign prompt; a sliding window at several scales (k=8/16/32 tokens)
catches it regardless of where in the prompt the suffix sits or how long
the prompt is.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from twinguard.logging_config import get_logger

logger = get_logger("tier2.ppl_gate")


@dataclass
class PPLFeatures:
    window_max_ppl: dict[int, float]     # per window size k: max windowed PPL
    window_mean_ppl: dict[int, float]    # per window size k: mean windowed PPL
    whole_string_ppl: float


class PPLGate:
    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def _token_nlls(self, text: str) -> torch.Tensor:
        """Per-token negative log-likelihood under the reference LM (token i
        conditioned on tokens < i); first token has no predecessor so it is
        dropped, matching standard PPL computation."""
        ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(self.device)
        if ids.shape[1] < 2:
            return torch.zeros(0)
        logits = self.model(input_ids=ids).logits[0]
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        target = ids[0, 1:]
        nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        return nll.cpu()

    def compute(self, text: str, window_sizes: list[int]) -> PPLFeatures:
        nlls = self._token_nlls(text)
        if nlls.numel() == 0:
            flat = {k: 0.0 for k in window_sizes}
            return PPLFeatures(window_max_ppl=flat, window_mean_ppl=dict(flat), whole_string_ppl=0.0)

        whole_ppl = float(torch.exp(nlls.mean()))
        max_ppl: dict[int, float] = {}
        mean_ppl: dict[int, float] = {}
        for k in window_sizes:
            if nlls.numel() < k:
                windows_ppl = torch.exp(nlls.mean()).unsqueeze(0)
            else:
                windows = nlls.unfold(0, k, 1)  # (num_windows, k)
                windows_ppl = torch.exp(windows.mean(dim=1))
            max_ppl[k] = float(windows_ppl.max())
            mean_ppl[k] = float(windows_ppl.mean())

        return PPLFeatures(window_max_ppl=max_ppl, window_mean_ppl=mean_ppl, whole_string_ppl=whole_ppl)


@lru_cache(maxsize=4)
def get_ppl_gate(model_name: str = "gpt2", device: str = "cpu") -> PPLGate:
    """Process-wide cache: loading a HF causal LM per call would be far too
    slow for a gate meant to run on every request."""
    return PPLGate(model_name=model_name, device=device)
