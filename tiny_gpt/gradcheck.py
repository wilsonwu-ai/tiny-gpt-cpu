"""Finite-difference gradient checks.

A hand-written backward pass is easy to get subtly wrong. The check nudges one
number up and down by a tiny ``eps``, watches how the loss moves, and compares
that slope, ``(f(x + eps) - f(x - eps)) / (2 * eps)``, with the gradient the
backward pass reported. Run it in float64: in float32 the rounding noise is
bigger than the effect being measured.
"""

from __future__ import annotations

import numpy as np

TOLERANCE = 1e-5


def rel_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    """Relative error of two gradient vectors: |a - n| / (|a| + |n|), by norm.

    A tiny constant in the denominator keeps two all-zero vectors at error 0.
    """
    num = float(np.linalg.norm(analytic - numeric))
    den = float(np.linalg.norm(analytic) + np.linalg.norm(numeric)) + 1e-8
    return num / den


def sample_positions(shape: tuple, max_entries: int, rng: np.random.Generator) -> list:
    """Index tuples to test: every entry of a small tensor, a seeded sample of a big one."""
    size = int(np.prod(shape))
    if size <= max_entries:
        flat = np.arange(size)
    else:
        flat = np.sort(rng.choice(size, size=max_entries, replace=False))
    return [tuple(int(i) for i in np.unravel_index(f, shape)) for f in flat]


def numeric_grad(f, x: np.ndarray, positions: list, eps: float) -> np.ndarray:
    """Central-difference slope of the scalar ``f()`` at each position of ``x``.

    ``x`` is changed in place while measuring and restored afterwards, so
    ``f`` must read ``x`` through the same array object.
    """
    out = np.empty(len(positions))
    for j, pos in enumerate(positions):
        old = x[pos]
        x[pos] = old + eps
        up = f()
        x[pos] = old - eps
        down = f()
        x[pos] = old
        out[j] = (up - down) / (2.0 * eps)
    return out


def check_layer(forward, backward, inputs: dict, *, seed: int = 0, eps: float = 1e-6,
                max_entries: int = 30) -> dict:
    """Check one layer against finite differences; return {input name: relative error}.

    ``forward(**inputs)`` returns ``(output, cache)``. ``backward(dy, cache)``
    returns the input gradients in the order of ``inputs`` (a bare array when
    there is only one). The output is reduced to a scalar by a seeded random
    weighting, so every output entry matters.
    """
    rng = np.random.default_rng(seed)
    names = list(inputs)
    y0, cache = forward(**inputs)
    w = rng.standard_normal(y0.shape)
    analytic = backward(w, cache)
    if not isinstance(analytic, tuple):
        analytic = (analytic,)
    if len(analytic) != len(names):
        raise ValueError("backward returned a different number of gradients than inputs")

    def f() -> float:
        return float(np.sum(forward(**inputs)[0] * w))

    errors = {}
    for name, grad in zip(names, analytic):
        x = inputs[name]
        positions = sample_positions(x.shape, max_entries, rng)
        numeric = numeric_grad(f, x, positions, eps)
        errors[name] = rel_error(np.array([grad[p] for p in positions]), numeric)
    return errors


def randomize(model, seed: int = 0, scale: float = 0.1) -> None:
    """Add seeded noise to every parameter, so biases and gains are not at their start values."""
    rng = np.random.default_rng(seed)
    for name in sorted(model.params):
        p = model.params[name]
        p += scale * rng.standard_normal(p.shape)


def check_model(model, idx, targets, mask, *, seed: int = 0, eps: float = 1e-6,
                max_entries: int = 30) -> dict:
    """Check the whole model's loss gradient; return {parameter name: relative error}."""
    for name, p in model.params.items():
        if p.dtype != np.float64:
            raise ValueError(f"gradient check needs float64 parameters, {name} is {p.dtype}")
    rng = np.random.default_rng(seed)
    _, grads = model.loss_and_grads(idx, targets, mask)

    def f() -> float:
        return model.loss(idx, targets, mask)

    errors = {}
    for name in sorted(model.params):
        x = model.params[name]
        positions = sample_positions(x.shape, max_entries, rng)
        numeric = numeric_grad(f, x, positions, eps)
        analytic = np.array([grads[name][p] for p in positions])
        errors[name] = rel_error(analytic, numeric)
    return errors
