"""A seeded toy language: two-digit sums written as text.

Every example is exactly nine characters, for instance ``07+35=240``. The two
operands are written in full (two digits each). The answer is the sum written
as three digits and then REVERSED, so ``42`` becomes ``042`` and then ``240``.

Why reversed? A model writes left to right. Adding by hand starts at the ones
digit and carries leftwards, so writing the ones digit first means every answer
digit depends only on digits already on the page, plus a carry the model has
just seen itself write. That makes the task learnable by a very small model.

The 5050 unordered operand pairs are split into train and held-out sets, and
both orderings of a pair stay on the same side. A held-out sum, in either
order, is therefore never seen in training, and its accuracy is a real test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHARS = "0123456789+="
STOI = {c: i for i, c in enumerate(CHARS)}
ITOS = {i: c for c, i in STOI.items()}
VOCAB_SIZE = len(CHARS)
PLUS_ID = STOI["+"]
EQ_ID = STOI["="]
PROMPT_LEN = 6       # "07+35="
ANSWER_LEN = 3       # three reversed digits
SEQ_LEN = PROMPT_LEN + ANSWER_LEN
MAX_OPERAND = 99


def format_sum(a: int, b: int) -> str:
    """Write a + b as text, for example format_sum(7, 35) == '07+35=240'."""
    if not (0 <= a <= MAX_OPERAND and 0 <= b <= MAX_OPERAND):
        raise ValueError("operands must be between 0 and 99")
    return f"{a:02d}+{b:02d}=" + f"{a + b:03d}"[::-1]


def parse_answer(digits: str) -> int:
    """Turn three reversed answer digits back into a number ('240' -> 42)."""
    if len(digits) != ANSWER_LEN or not digits.isdigit():
        raise ValueError("answer must be three digits")
    return int(digits[::-1])


def encode(text: str) -> np.ndarray:
    """Characters to integer ids."""
    return np.array([STOI[c] for c in text], dtype=np.int64)


def decode(ids) -> str:
    """Integer ids to characters."""
    return "".join(ITOS[int(i)] for i in ids)


def answer_mask(length: int = SEQ_LEN - 1) -> np.ndarray:
    """Loss mask over the model's ``length`` target positions.

    Targets are the text shifted left by one, so target position ``i`` is
    character ``i + 1``. The answer starts at character ``PROMPT_LEN``, so the
    mask is 1 from target position ``PROMPT_LEN - 1`` onward and 0 on the
    prompt. The model is trained to answer, not to copy the question.
    """
    if length < PROMPT_LEN:
        raise ValueError("length must cover the prompt")
    mask = np.zeros(length, dtype=np.float64)
    mask[PROMPT_LEN - 1:] = 1.0
    return mask


@dataclass(eq=False)
class Dataset:
    """Ordered (a, b) operand pairs, split so no unordered pair is in both."""

    train_pairs: np.ndarray
    heldout_pairs: np.ndarray


def make_dataset(seed: int = 0, heldout_fraction: float = 0.2) -> Dataset:
    """Split all operand pairs into train and held-out sets, seeded."""
    if not 0.0 < heldout_fraction < 1.0:
        raise ValueError("heldout_fraction must be between 0 and 1")
    unordered = [(a, b) for a in range(MAX_OPERAND + 1) for b in range(a, MAX_OPERAND + 1)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unordered))
    n_held = int(round(heldout_fraction * len(unordered)))
    held_ids = set(order[:n_held].tolist())
    train: list = []
    held: list = []
    for i, (a, b) in enumerate(unordered):
        side = held if i in held_ids else train
        side.append((a, b))
        if a != b:
            side.append((b, a))
    return Dataset(
        np.array(train, dtype=np.int64).reshape(-1, 2),
        np.array(held, dtype=np.int64).reshape(-1, 2),
    )


def encode_pairs(pairs: np.ndarray) -> np.ndarray:
    """Vectorised encoding of (n, 2) operand pairs into an (n, SEQ_LEN) id array."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    s = a + b
    cols = [
        a // 10, a % 10, np.full_like(a, PLUS_ID),
        b // 10, b % 10, np.full_like(a, EQ_ID),
        s % 10, (s // 10) % 10, s // 100,
    ]
    return np.stack(cols, axis=1)


def make_batch(tokens: np.ndarray, batch_size: int, rng: np.random.Generator):
    """Draw ``batch_size`` rows with replacement; return (inputs, targets)."""
    rows = tokens[rng.integers(0, len(tokens), size=batch_size)]
    return rows[:, :-1], rows[:, 1:]
