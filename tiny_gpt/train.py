"""Training loop, evaluation loss and exact-match accuracy by greedy decoding."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .data import ANSWER_LEN, PROMPT_LEN, SEQ_LEN, Dataset, answer_mask, encode_pairs, make_batch
from .model import GPT
from .optim import AdamW, clip_grad_norm, cosine_lr


@dataclass
class TrainConfig:
    """Training settings. Warmup is capped at a tenth of the run."""

    steps: int = 1000
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    seed: int = 0
    log_every: int = 0


@dataclass
class TrainResult:
    """What a run produced. ``step_seconds`` covers the training step only."""

    losses: list = field(default_factory=list)
    step_seconds: float = 0.0
    tokens_per_step: int = 0
    steps: int = 0

    @property
    def tokens_per_second(self) -> float:
        """Tokens pushed through forward and backward per second of step time."""
        if self.step_seconds <= 0.0:
            return 0.0
        return self.steps * self.tokens_per_step / self.step_seconds


def train(model: GPT, data: Dataset, tcfg: TrainConfig,
          log: Optional[Callable[[int, float, float], None]] = None) -> TrainResult:
    """Train ``model`` in place on ``data.train_pairs``.

    The loss counts only the answer characters. The clock runs only around the
    forward pass, the backward pass and the optimiser step, so batch drawing
    and logging stay out of the measured speed.
    """
    if tcfg.steps < 1:
        raise ValueError("steps must be at least 1")
    rng = np.random.default_rng(tcfg.seed)
    tokens = encode_pairs(data.train_pairs)
    mask = answer_mask(tokens.shape[1] - 1)
    opt = AdamW(model.params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    warmup = min(tcfg.warmup_steps, max(1, tcfg.steps // 10))
    result = TrainResult(tokens_per_step=tcfg.batch_size * (tokens.shape[1] - 1))
    for step in range(tcfg.steps):
        x, y = make_batch(tokens, tcfg.batch_size, rng)
        lr = cosine_lr(step, tcfg.steps, tcfg.lr, warmup)
        t0 = time.perf_counter()
        loss, grads = model.loss_and_grads(x, y, mask)
        clip_grad_norm(grads, tcfg.max_grad_norm)
        opt.step(grads, lr)
        result.step_seconds += time.perf_counter() - t0
        result.losses.append(loss)
        result.steps += 1
        if log is not None and tcfg.log_every and (step + 1) % tcfg.log_every == 0:
            log(step + 1, loss, lr)
    return result


def evaluate_loss(model, pairs: np.ndarray, batch_size: int = 500) -> float:
    """Mean answer-token loss over ``pairs``, in fixed order with no randomness."""
    tokens = encode_pairs(pairs)
    if len(tokens) == 0:
        raise ValueError("no pairs to evaluate")
    mask = answer_mask(tokens.shape[1] - 1)
    total = 0.0
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        total += model.loss(chunk[:, :-1], chunk[:, 1:], mask) * len(chunk)
    return total / len(tokens)


def greedy_answers(model, prompts: np.ndarray) -> np.ndarray:
    """Write ANSWER_LEN characters after each prompt, always taking the top logit.

    ``model`` only needs a ``logits(idx)`` method returning (B, T, V).
    """
    cur = np.asarray(prompts, dtype=np.int64)
    for _ in range(ANSWER_LEN):
        nxt = model.logits(cur)[:, -1, :].argmax(axis=-1)
        cur = np.concatenate([cur, nxt[:, None].astype(np.int64)], axis=1)
    return cur[:, PROMPT_LEN:]


def exact_match_accuracy(model, pairs: np.ndarray, batch_size: int = 500) -> float:
    """Fraction of pairs whose whole answer is written correctly by greedy decoding."""
    tokens = encode_pairs(pairs)
    if len(tokens) == 0:
        raise ValueError("no pairs to evaluate")
    correct = 0
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        guess = greedy_answers(model, chunk[:, :PROMPT_LEN])
        correct += int(np.all(guess == chunk[:, PROMPT_LEN:SEQ_LEN], axis=1).sum())
    return correct / len(tokens)
