"""The GPT: parameters, a forward pass that caches activations, and a backward pass.

Layout of one block (pre-LayerNorm, so each sub-layer sees a normalised input
and adds its result to the untouched residual stream)::

    x = x + attention(layernorm(x))
    x = x + mlp(layernorm(x))

The whole network is token embedding plus position embedding, ``n_layers`` such
blocks, a final LayerNorm and a linear output head. The backward pass walks the
same steps in reverse order, calling the hand-written backward of each
operation from ``layers.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import layers as L


@dataclass(frozen=True)
class GPTConfig:
    """Shape of the network. ``d_mlp`` of 0 means 4 times ``d_model``."""

    vocab_size: int = 12
    block_size: int = 8
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_mlp: int = 0

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.block_size, self.d_model, self.n_layers, self.n_heads) < 1:
            raise ValueError("all sizes must be at least 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("width must be divisible by the number of heads")

    @property
    def mlp_dim(self) -> int:
        return self.d_mlp if self.d_mlp > 0 else 4 * self.d_model


def init_params(cfg: GPTConfig, seed: int = 0, dtype=np.float32, init_std: float = 0.02):
    """Seeded parameter dictionary. Weights are normal, biases zero, LayerNorm gain one.

    The two projections that write into the residual stream (attention output
    and MLP output) are scaled down by 1 / sqrt(2 * n_layers), so the stream's
    variance does not grow with depth.
    """
    rng = np.random.default_rng(seed)
    d, m, V, T = cfg.d_model, cfg.mlp_dim, cfg.vocab_size, cfg.block_size
    proj_std = init_std / math.sqrt(2 * cfg.n_layers)

    def normal(shape, std):
        return (rng.standard_normal(shape) * std).astype(dtype)

    def zeros(n):
        return np.zeros(n, dtype=dtype)

    def ones(n):
        return np.ones(n, dtype=dtype)

    p = {"tok_emb": normal((V, d), init_std), "pos_emb": normal((T, d), init_std)}
    for i in range(cfg.n_layers):
        pre = f"l{i}."
        p[pre + "ln1.g"], p[pre + "ln1.b"] = ones(d), zeros(d)
        p[pre + "attn.Wqkv"], p[pre + "attn.bqkv"] = normal((d, 3 * d), init_std), zeros(3 * d)
        p[pre + "attn.Wo"], p[pre + "attn.bo"] = normal((d, d), proj_std), zeros(d)
        p[pre + "ln2.g"], p[pre + "ln2.b"] = ones(d), zeros(d)
        p[pre + "mlp.W1"], p[pre + "mlp.b1"] = normal((d, m), init_std), zeros(m)
        p[pre + "mlp.W2"], p[pre + "mlp.b2"] = normal((m, d), proj_std), zeros(d)
    p["lnf.g"], p["lnf.b"] = ones(d), zeros(d)
    p["head.W"], p["head.b"] = normal((d, V), init_std), zeros(V)
    return p


class GPT:
    """A small GPT whose every gradient is written out by hand."""

    def __init__(self, cfg: GPTConfig, seed: int = 0, dtype=np.float32, init_std: float = 0.02):
        self.cfg = cfg
        self.params = init_params(cfg, seed, dtype, init_std)

    def n_params(self) -> int:
        """Total number of trainable numbers."""
        return int(sum(p.size for p in self.params.values()))

    # ------------------------------------------------------------ forward
    def forward(self, idx: np.ndarray):
        """Return (logits, cache). ``idx`` is an integer array of shape (B, T)."""
        cfg, p = self.cfg, self.params
        idx = np.asarray(idx)
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch, time)")
        T = idx.shape[1]
        if T > cfg.block_size:
            raise ValueError("sequence is longer than block_size")
        tok, c_tok = L.embedding_forward(idx, p["tok_emb"])
        x = tok + p["pos_emb"][:T]
        block_caches = []
        for i in range(cfg.n_layers):
            pre = f"l{i}."
            h, c_ln1 = L.layernorm_forward(x, p[pre + "ln1.g"], p[pre + "ln1.b"])
            a, c_att = L.attention_forward(
                h, p[pre + "attn.Wqkv"], p[pre + "attn.bqkv"],
                p[pre + "attn.Wo"], p[pre + "attn.bo"], cfg.n_heads)
            x = x + a
            h, c_ln2 = L.layernorm_forward(x, p[pre + "ln2.g"], p[pre + "ln2.b"])
            m, c_mlp = L.mlp_forward(
                h, p[pre + "mlp.W1"], p[pre + "mlp.b1"], p[pre + "mlp.W2"], p[pre + "mlp.b2"])
            x = x + m
            block_caches.append((c_ln1, c_att, c_ln2, c_mlp))
        xf, c_lnf = L.layernorm_forward(x, p["lnf.g"], p["lnf.b"])
        logits, c_head = L.linear_forward(xf, p["head.W"], p["head.b"])
        return logits, (c_tok, T, block_caches, c_lnf, c_head)

    def logits(self, idx: np.ndarray) -> np.ndarray:
        """Forward pass that throws the cache away."""
        return self.forward(idx)[0]

    # ----------------------------------------------------------- backward
    def backward(self, dlogits: np.ndarray, cache) -> dict:
        """Gradient of the loss with respect to every parameter, same keys as ``params``."""
        c_tok, T, block_caches, c_lnf, c_head = cache
        g: dict = {}
        dxf, g["head.W"], g["head.b"] = L.linear_backward(dlogits, c_head)
        dx, g["lnf.g"], g["lnf.b"] = L.layernorm_backward(dxf, c_lnf)
        for i in reversed(range(self.cfg.n_layers)):
            pre = f"l{i}."
            c_ln1, c_att, c_ln2, c_mlp = block_caches[i]
            # x_out = x_mid + mlp(ln2(x_mid)): the gradient reaches x_mid twice,
            # once straight through the residual and once through the branch.
            dh, g[pre + "mlp.W1"], g[pre + "mlp.b1"], g[pre + "mlp.W2"], g[pre + "mlp.b2"] = \
                L.mlp_backward(dx, c_mlp)
            dbranch, g[pre + "ln2.g"], g[pre + "ln2.b"] = L.layernorm_backward(dh, c_ln2)
            dx = dx + dbranch
            dh, g[pre + "attn.Wqkv"], g[pre + "attn.bqkv"], g[pre + "attn.Wo"], g[pre + "attn.bo"] = \
                L.attention_backward(dx, c_att)
            dbranch, g[pre + "ln1.g"], g[pre + "ln1.b"] = L.layernorm_backward(dh, c_ln1)
            dx = dx + dbranch
        # x = tok_emb[idx] + pos_emb[:T]: the position table is shared by the
        # whole batch, so its gradient sums over the batch axis. Rows beyond T
        # were never used and keep a gradient of zero.
        dpos = np.zeros_like(self.params["pos_emb"])
        dpos[:T] = dx.sum(axis=0)
        g["pos_emb"] = dpos
        g["tok_emb"] = L.embedding_backward(dx, c_tok)
        return g

    # --------------------------------------------------------------- loss
    def loss(self, idx, targets, mask) -> float:
        """Masked mean cross-entropy, no gradients."""
        loss, _ = L.cross_entropy_forward(self.logits(idx), np.asarray(targets), mask)
        return loss

    def loss_and_grads(self, idx, targets, mask):
        """Return (loss, grads) for one batch."""
        logits, cache = self.forward(idx)
        loss, ce_cache = L.cross_entropy_forward(logits, np.asarray(targets), mask)
        return loss, self.backward(L.cross_entropy_backward(ce_cache), cache)
