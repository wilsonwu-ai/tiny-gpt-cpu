"""Layer functions with hand-written backward passes.

Every operation is a pair: ``<op>_forward`` returns ``(output, cache)`` and
``<op>_backward`` takes the gradient of the loss with respect to the output
plus that cache and returns the gradients with respect to the inputs.

Nothing here hides a step behind a framework. Shapes: ``B`` batch, ``T``
sequence length, ``D`` model width, ``H`` heads, ``V`` vocabulary size.

Python floats (never NumPy float64 scalars) are used for constants, so a
float32 input stays float32 and a float64 input stays float64.
"""

from __future__ import annotations

import math

import numpy as np

_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_A = 0.044715


# --------------------------------------------------------------- linear

def linear_forward(x: np.ndarray, W: np.ndarray, b: np.ndarray):
    """y = x @ W + b over the last axis. W has shape (D_in, D_out)."""
    x2 = x.reshape(-1, x.shape[-1])
    y = x2 @ W + b
    return y.reshape(*x.shape[:-1], W.shape[1]), (x, W)


def linear_backward(dy: np.ndarray, cache):
    """Return (dx, dW, db). The weight gradient sums over every row of the batch."""
    x, W = cache
    x2 = x.reshape(-1, x.shape[-1])
    dy2 = dy.reshape(-1, dy.shape[-1])
    dx = (dy2 @ W.T).reshape(x.shape)
    return dx, x2.T @ dy2, dy2.sum(axis=0)


# ----------------------------------------------------------- layer norm

def layernorm_forward(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    """Normalise the last axis to zero mean and unit variance, then scale and shift."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd, g)


def layernorm_backward(dy: np.ndarray, cache):
    """Return (dx, dg, db).

    Subtle point: the mean and the variance both depend on x, so dx has two
    correction terms. One removes the mean of the incoming gradient, the other
    removes the part of it that points along the normalised vector itself.
    """
    xhat, rstd, g = cache
    d = xhat.shape[-1]
    dxhat = dy * g
    dx = rstd * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    dg = (dy * xhat).reshape(-1, d).sum(axis=0)
    db = dy.reshape(-1, d).sum(axis=0)
    return dx, dg, db


# ------------------------------------------------------------------ gelu

def gelu_forward(x: np.ndarray):
    """GELU with the tanh approximation: 0.5 x (1 + tanh(c (x + a x^3)))."""
    t = np.tanh(_GELU_C * (x + _GELU_A * x * x * x))
    return 0.5 * x * (1.0 + t), (x, t)


def gelu_backward(dy: np.ndarray, cache):
    """Return dx. The inner polynomial's derivative is c (1 + 3 a x^2)."""
    x, t = cache
    du = _GELU_C * (1.0 + 3.0 * _GELU_A * x * x)
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du)


# ------------------------------------------------------------- embedding

def embedding_forward(idx: np.ndarray, table: np.ndarray):
    """Look up one row of ``table`` per integer in ``idx``."""
    return table[idx], (idx, table.shape)


def embedding_backward(dy: np.ndarray, cache):
    """Return dtable. Rows used several times add up their gradients.

    A one-hot matrix product does the adding. It is exact and, for a small
    vocabulary, faster than a scatter-add.
    """
    idx, shape = cache
    onehot = (idx.reshape(-1, 1) == np.arange(shape[0])).astype(dy.dtype)
    return onehot.T @ dy.reshape(-1, shape[1])


# -------------------------------------------------------------- softmax

def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis, shifted by the row maximum for stability."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------- attention

def _split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    B, T, D = x.shape
    return x.reshape(B, T, n_heads, D // n_heads).transpose(0, 2, 1, 3)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    B, H, T, hd = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * hd)


def attention_forward(x, Wqkv, bqkv, Wo, bo, n_heads: int):
    """Multi-head causal self-attention. x has shape (B, T, D)."""
    B, T, D = x.shape
    qkv, c_qkv = linear_forward(x, Wqkv, bqkv)
    q = _split_heads(qkv[..., :D], n_heads)
    k = _split_heads(qkv[..., D:2 * D], n_heads)
    v = _split_heads(qkv[..., 2 * D:], n_heads)
    scale = 1.0 / math.sqrt(D // n_heads)
    scores = (q @ k.transpose(0, 1, 3, 2)) * scale
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores[..., future] = -np.inf
    p = softmax(scores)
    o = _merge_heads(p @ v)
    y, c_out = linear_forward(o, Wo, bo)
    return y, (c_qkv, q, k, v, p, c_out, scale)


def attention_backward(dy, cache):
    """Return (dx, dWqkv, dbqkv, dWo, dbo).

    Subtle point: no special code is needed for the causal mask. A masked
    position has probability exactly 0, so the softmax backward gives it a
    gradient of exactly 0, and a later token can never push a gradient into an
    earlier position's score.
    """
    c_qkv, q, k, v, p, c_out, scale = cache
    do, dWo, dbo = linear_backward(dy, c_out)
    B, T, D = do.shape
    n_heads = p.shape[1]
    do = _split_heads(do, n_heads)
    dp = do @ v.transpose(0, 1, 3, 2)
    dv = p.transpose(0, 1, 3, 2) @ do
    dscores = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    dscores = dscores * scale
    dq = dscores @ k
    dk = dscores.transpose(0, 1, 3, 2) @ q
    dqkv = np.concatenate([_merge_heads(dq), _merge_heads(dk), _merge_heads(dv)], axis=-1)
    dx, dWqkv, dbqkv = linear_backward(dqkv, c_qkv)
    return dx, dWqkv, dbqkv, dWo, dbo


# ------------------------------------------------------------------- mlp

def mlp_forward(x, W1, b1, W2, b2):
    """Two linear layers with a GELU between them."""
    h, c1 = linear_forward(x, W1, b1)
    a, cg = gelu_forward(h)
    y, c2 = linear_forward(a, W2, b2)
    return y, (c1, cg, c2)


def mlp_backward(dy, cache):
    """Return (dx, dW1, db1, dW2, db2)."""
    c1, cg, c2 = cache
    da, dW2, db2 = linear_backward(dy, c2)
    dh = gelu_backward(da, cg)
    dx, dW1, db1 = linear_backward(dh, c1)
    return dx, dW1, db1, dW2, db2


# --------------------------------------------------------- cross entropy

def cross_entropy_forward(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray):
    """Mean negative log-likelihood over the positions where ``mask`` is 1.

    ``logits`` is (B, T, V), ``targets`` is (B, T) of integers, and ``mask`` is
    anything that broadcasts to (B, T). Positions with mask 0 add nothing to the
    loss and receive no gradient.
    """
    mask = np.broadcast_to(mask, targets.shape).astype(logits.dtype)
    denom = float(mask.sum(dtype=np.float64))
    if denom <= 0.0:
        raise ValueError("loss mask selects no positions")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    nll = -np.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    loss = float((nll * mask).sum(dtype=np.float64) / denom)
    return loss, (logp, targets, mask, denom)


def cross_entropy_backward(cache) -> np.ndarray:
    """Return dlogits for a loss gradient of 1: (softmax - onehot) * mask / count."""
    logp, targets, mask, denom = cache
    dlogits = np.exp(logp)
    b_idx, t_idx = np.indices(targets.shape)
    dlogits[b_idx, t_idx, targets] -= 1.0
    return dlogits * (mask / denom)[..., None]
