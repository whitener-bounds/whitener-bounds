"""Llama-2-7B with factorized layers, for the timings (Section 6.7 of the paper).

The inference cost does not depend on the whitener, because every whitener produces factors of the same
shapes, so random factors are enough.
"""
from __future__ import annotations

import torch

from wr import modelutil as mu


def rank(d, p, keep):
    """Rank that keeps a fraction of the parameters of a d x p layer, rounded down to a multiple of 64."""
    return 64 * int(keep * d * p / (d + p) // 64)


class Factorized(torch.nn.Module):
    def __init__(self, layer, keep):
        super().__init__()
        d, p, w = layer.in_features, layer.out_features, layer.weight
        r = rank(d, p, keep)
        self.first = torch.nn.Linear(d, r, bias=False, device=w.device, dtype=w.dtype)
        self.second = torch.nn.Linear(r, p, bias=layer.bias is not None, device=w.device, dtype=w.dtype)

    def forward(self, x):
        return self.second(self.first(x))


def factorize(model, keep):
    """Replace every linear layer of every block."""
    for block in mu.blocks_of(model):
        for parent in (block.self_attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(parent, name, Factorized(child, keep))
