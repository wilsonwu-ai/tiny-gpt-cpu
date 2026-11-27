"""Save and load a model as a single .npz file (no pickle involved)."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from .model import GPT, GPTConfig

_CONFIG_KEY = "_config"


def save_model(model: GPT, path: str) -> None:
    """Write parameters and shape to ``path`` (use a name ending in .npz)."""
    arrays = {name: model.params[name] for name in sorted(model.params)}
    config = json.dumps(asdict(model.cfg), sort_keys=True)
    np.savez(path, **{_CONFIG_KEY: np.array(config)}, **arrays)


def load_model(path: str) -> GPT:
    """Rebuild a model saved by ``save_model``."""
    with np.load(path, allow_pickle=False) as z:
        cfg = GPTConfig(**json.loads(str(z[_CONFIG_KEY])))
        params = {k: z[k] for k in z.files if k != _CONFIG_KEY}
    first = next(iter(params.values()))
    model = GPT(cfg, seed=0, dtype=first.dtype)
    if set(params) != set(model.params):
        raise ValueError("checkpoint does not match its own config")
    for name, value in params.items():
        model.params[name][...] = value
    return model
