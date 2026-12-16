"""Qwen3 LoRA for the fixed, six-axis flight vocabulary in the simulated arena."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from qwen_source import DIGEST, TAG, ensure_base

RANK = 8
FEATURES = {"hidden": (12, 4096), "ffn": (12, 12288), "norm": (4096,), "tokens": (8, 4096)}
SHAPES = {**FEATURES, "lora_a": (RANK, 12288), "lora_b": (4096, RANK)}


def features(directory: Path, device: str, progress, source=None):
    """The 12 fixed prompts never change. Cache their frozen activations on disk."""
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "flight-v1.pt"
    if source or not cache.is_file():
        base = ensure_base(directory, progress, source)
    if cache.is_file():
        data = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        from qwen_features import extract
        data = extract(base, device, progress)
    for key, shape in FEATURES.items():
        if data[key].shape != shape or not torch.isfinite(data[key]).all():
            raise ValueError("Invalid Qwen3 activation cache. Rebuild flight-v1.pt.")
    if not cache.is_file():
        temp = cache.with_suffix(".partial")
        torch.save(data, temp)
        os.replace(temp, cache)
    return {k: data[k].float() for k in FEATURES}


class FlightLoRA(nn.Module):
    """Train only the rank-8 delta on model.layers.35.mlp.down_proj.

    Each signed unit observation is one fixed text prompt. For control, combine
    the resulting logit contrasts linearly with the six continuous observations.
    A..H are the four pairs of steering channels, not executable text.
    """

    model = TAG
    base_digest = DIGEST

    def __init__(self, data):
        super().__init__()
        for key in FEATURES:
            self.register_buffer(key, data[key].detach().clone())
        self.lora_a = nn.Parameter(torch.empty(RANK, 12288))
        self.lora_b = nn.Parameter(torch.zeros(4096, RANK))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def forward(self, observations):
        # alpha == rank. The frozen residual already contains the base down projection.
        delta = F.linear(F.linear(self.ffn, self.lora_a), self.lora_b)
        states = F.rms_norm(self.hidden + delta, (4096,), self.norm, eps=1e-6)
        logits = F.linear(states, self.tokens)
        response = (logits[::2] - logits[1::2]) / 8
        return (observations @ response).clamp(-1, 1)
