"""Hold the model against the FLOPs math.

A FLOP is one floating-point addition or multiplication. The plan:

1. Count the FLOPs one training token costs, from the model's shape.
2. Time a big matrix multiplication on this machine to get FLOPs per second.
3. Predicted tokens per second = measured FLOP rate / FLOPs per token.
4. Time real training steps and compare.

The formula for FLOPs per training token (forward plus backward) is::

    6 * N_lin  +  12 * n_layers * T * d_model

``N_lin`` is the number of weights inside matrix multiplications: the query,
key, value and output projections, both MLP matrices and the output head.
Embedding tables are lookups, and biases and LayerNorm gains are elementwise,
so none of them count. Each weight costs 2 FLOPs per token going forward (a
multiply and an add) and the backward pass costs twice the forward, hence 6.
The second term is attention: scores and the weighted sum of values each cost
2 * T * d_model per token per layer going forward, and the factor 3 turns
forward into forward plus backward. The code computes the full T by T score
matrix and then masks it, so it is counted in full.

The formula leaves out softmax, GELU, LayerNorm and every other elementwise
step, and it ignores NumPy call overhead. For a model this small those are a
large share of the real time, so the measured speed is expected to sit below
the prediction. The ratio printed by this module says by how much.
"""

from __future__ import annotations

import time

import numpy as np

from .data import make_dataset
from .model import GPT, GPTConfig
from .train import TrainConfig, train

FORMULA = "FLOPs per training token = 6 * N_lin + 12 * n_layers * T * d_model"


def count_params(cfg: GPTConfig) -> int:
    """Every trainable number in the model, in closed form."""
    d, m, V, T = cfg.d_model, cfg.mlp_dim, cfg.vocab_size, cfg.block_size
    embeddings = V * d + T * d
    per_layer = (2 * d                       # first LayerNorm
                 + d * 3 * d + 3 * d         # query, key, value projection
                 + d * d + d                 # attention output projection
                 + 2 * d                     # second LayerNorm
                 + d * m + m + m * d + d)    # MLP
    head = 2 * d + d * V + V                 # final LayerNorm and output head
    return embeddings + cfg.n_layers * per_layer + head


def linear_weight_params(cfg: GPTConfig) -> int:
    """N_lin: the weights that sit inside matrix multiplications."""
    d, m, V = cfg.d_model, cfg.mlp_dim, cfg.vocab_size
    return cfg.n_layers * (3 * d * d + d * d + 2 * d * m) + d * V


def flops_per_token(cfg: GPTConfig, seq_len: int | None = None) -> int:
    """Training FLOPs per token for sequences of ``seq_len`` (default: block size)."""
    T = cfg.block_size if seq_len is None else seq_len
    return 6 * linear_weight_params(cfg) + 12 * cfg.n_layers * T * cfg.d_model


def measure_matmul_rate(m: int, k: int, n: int, dtype=np.float32, min_seconds: float = 0.05,
                        trials: int = 5, seed: int = 0) -> float:
    """FLOPs per second of an (m x k) @ (k x n) NumPy matmul on this machine.

    Each trial repeats the product until ``min_seconds`` have passed; the
    fastest trial is reported, which is the least disturbed one.
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, k)).astype(dtype)
    b = rng.standard_normal((k, n)).astype(dtype)
    out = np.empty((m, n), dtype=dtype)
    np.matmul(a, b, out=out)
    best = float("inf")
    for _ in range(trials):
        iters = 0
        start = time.perf_counter()
        while True:
            np.matmul(a, b, out=out)
            iters += 1
            elapsed = time.perf_counter() - start
            if elapsed >= min_seconds:
                break
        best = min(best, elapsed / iters)
    return 2.0 * m * k * n / best


def model_matmul_rate(cfg: GPTConfig, batch_size: int, **kwargs) -> float:
    """Matmul rate at the shape of the model's biggest layer: (batch * T, d) @ (d, 4d)."""
    return measure_matmul_rate(batch_size * cfg.block_size, cfg.d_model, cfg.mlp_dim, **kwargs)


def predicted_tokens_per_second(rate_flops: float, flops_token: float) -> float:
    """FLOP rate divided by FLOPs per token."""
    return rate_flops / flops_token


def measure_training_speed(cfg: GPTConfig, batch_size: int = 64, steps: int = 20,
                           seed: int = 0, warmup_steps: int = 3) -> float:
    """Tokens per second of real training steps, after a few untimed warm-up steps."""
    model = GPT(cfg, seed=seed)
    data = make_dataset(seed)
    train(model, data, TrainConfig(steps=warmup_steps, batch_size=batch_size, seed=seed))
    result = train(model, data, TrainConfig(steps=steps, batch_size=batch_size, seed=seed + 1))
    return result.tokens_per_second


def speed_report(cfg: GPTConfig, measured_tps: float, rate_flops: float) -> dict:
    """Predicted and measured speed side by side, plus their ratio (measured / predicted)."""
    fpt = flops_per_token(cfg)
    predicted = predicted_tokens_per_second(rate_flops, fpt)
    return {
        "params": count_params(cfg),
        "flops_per_token": fpt,
        "matmul_rate": rate_flops,
        "predicted_tps": predicted,
        "measured_tps": measured_tps,
        "ratio": measured_tps / predicted,
    }
