"""AdamW, gradient clipping and a warmup-then-cosine learning-rate schedule."""

from __future__ import annotations

import math

import numpy as np


def global_grad_norm(grads: dict) -> float:
    """Euclidean norm of all gradients taken together, summed in float64."""
    total = 0.0
    for name in sorted(grads):
        g = grads[name]
        total += float(np.sum(g * g, dtype=np.float64))
    return math.sqrt(total)


def clip_grad_norm(grads: dict, max_norm: float) -> float:
    """Scale every gradient in place so their global norm is at most ``max_norm``.

    Returns the norm measured before clipping.
    """
    norm = global_grad_norm(grads)
    if norm > max_norm > 0.0:
        scale = max_norm / norm
        for g in grads.values():
            g *= scale
    return norm


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int,
              min_ratio: float = 0.1) -> float:
    """Linear warmup to ``base_lr``, then a cosine fall to ``min_ratio * base_lr``.

    ``step`` counts from 0. At ``step == warmup_steps`` the rate is exactly
    ``base_lr``; at ``step == total_steps`` it is ``min_ratio * base_lr``.
    """
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class AdamW:
    """Adam with decoupled weight decay.

    One step, for each parameter ``p`` with gradient ``g`` at step ``t``::

        p  = p * (1 - lr * weight_decay)          (matrices only)
        m  = b1 * m + (1 - b1) * g
        v  = b2 * v + (1 - b2) * g * g
        p  = p - lr * (m / (1 - b1**t)) / (sqrt(v / (1 - b2**t)) + eps)

    The decay shrinks the weight directly and never passes through the
    gradient statistics, which is the difference from adding an L2 term to the
    loss. Biases and LayerNorm gains (1-D arrays) are not decayed.
    """

    def __init__(self, params: dict, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01) -> None:
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict, lr: float | None = None) -> None:
        """Update every parameter in place from ``grads``."""
        lr = self.lr if lr is None else lr
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for name in self.params:
            p, g = self.params[name], grads[name]
            if p.ndim >= 2 and self.weight_decay:
                p *= 1.0 - lr * self.weight_decay
            m, v = self.m[name], self.v[name]
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * (g * g)
            p -= lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
