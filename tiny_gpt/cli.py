"""Command line: train, sample, gradcheck, flops."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import __version__
from .checkpoint import load_model, save_model
from .data import (PROMPT_LEN, SEQ_LEN, VOCAB_SIZE, answer_mask, decode, encode_pairs,
                   make_dataset, parse_answer)
from .flops import (FORMULA, count_params, flops_per_token, measure_training_speed,
                    model_matmul_rate, speed_report)
from .gradcheck import TOLERANCE, check_model, randomize
from .model import GPT, GPTConfig
from .train import (TrainConfig, evaluate_loss, exact_match_accuracy, greedy_answers, train)


def _add_shape_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--width", type=int, default=64, help="model width (d_model)")
    p.add_argument("--layers", type=int, default=2, help="number of transformer blocks")
    p.add_argument("--heads", type=int, default=4, help="attention heads (must divide the width)")
    p.add_argument("--seed", type=int, default=0, help="seed for init, data split and batches")


def _config(args: argparse.Namespace) -> GPTConfig:
    return GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=args.width,
                     n_layers=args.layers, n_heads=args.heads)


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _config(args)
    model = GPT(cfg, seed=args.seed)
    data = make_dataset(args.seed)
    every = args.log_every if args.log_every > 0 else max(1, args.steps // 10)
    print(f"tiny-gpt-cpu train: width={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads} "
          f"params={model.n_params()} steps={args.steps} batch={args.batch}")
    print(f"train sums: {len(data.train_pairs)}  held-out sums: {len(data.heldout_pairs)}")

    def log(step: int, loss: float, lr: float) -> None:
        print(f"step {step}/{args.steps}  loss {loss:.4f}  lr {lr:.5f}")

    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch, lr=args.lr,
                       seed=args.seed, log_every=every)
    result = train(model, data, tcfg, log=log)
    print(f"train loss (answer digits, 2000 train sums): "
          f"{evaluate_loss(model, data.train_pairs[:2000]):.4f}")
    print(f"held-out loss: {evaluate_loss(model, data.heldout_pairs):.4f}")
    acc = exact_match_accuracy(model, data.heldout_pairs)
    print(f"held-out exact match: {acc * 100:.1f}% of {len(data.heldout_pairs)} unseen sums")
    rate = model_matmul_rate(cfg, args.batch, trials=3)
    rep = speed_report(cfg, result.tokens_per_second, rate)
    print(f"speed: predicted {rep['predicted_tps']:.0f} tokens/s, "
          f"measured {rep['measured_tps']:.0f} tokens/s, measured/predicted {rep['ratio']:.3f}")
    if args.save:
        save_model(model, args.save)
        print(f"saved model to {args.save}")
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    if args.load:
        model = load_model(args.load)
        data = make_dataset(args.seed)
    else:
        cfg = _config(args)
        model = GPT(cfg, seed=args.seed)
        data = make_dataset(args.seed)
        train(model, data, TrainConfig(steps=args.steps, seed=args.seed))
    pairs = data.heldout_pairs[:args.n]
    tokens = encode_pairs(pairs)
    guess = greedy_answers(model, tokens[:, :PROMPT_LEN])
    right = 0
    for row, ans in zip(tokens, guess):
        prompt = decode(row[:PROMPT_LEN])
        written = decode(ans)
        a, b = int(prompt[0:2]), int(prompt[3:5])
        ok = written == decode(row[PROMPT_LEN:])
        right += ok
        shown = parse_answer(written) if written.isdigit() else "?"
        print(f"{prompt}{written}  reads as {a}+{b}={shown}  expected {a + b}  "
              f"{'ok' if ok else 'wrong'}")
    print(f"{right} of {len(tokens)} held-out sums correct")
    return 0


def _cmd_gradcheck(args: argparse.Namespace) -> int:
    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=args.width,
                    n_layers=args.layers, n_heads=args.heads)
    model = GPT(cfg, seed=args.seed, dtype=np.float64, init_std=0.3)
    randomize(model, seed=args.seed + 1)
    data = make_dataset(args.seed)
    tokens = encode_pairs(data.train_pairs[:2])
    errors = check_model(model, tokens[:, :-1], tokens[:, 1:], answer_mask(SEQ_LEN - 1),
                         seed=args.seed, max_entries=args.max_entries)
    worst = 0.0
    for name in sorted(errors):
        flag = "ok" if errors[name] < TOLERANCE else "FAIL"
        print(f"{name:<16} relative error {errors[name]:.2e}  {flag}")
        worst = max(worst, errors[name])
    verdict = "PASS" if worst < TOLERANCE else "FAIL"
    print(f"worst relative error {worst:.2e} (limit {TOLERANCE:.0e}): {verdict}")
    return 0 if worst < TOLERANCE else 1


def _cmd_flops(args: argparse.Namespace) -> int:
    cfg = _config(args)
    fpt = flops_per_token(cfg)
    print(f"width={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads} "
          f"params={count_params(cfg)}")
    print(f"formula: {FORMULA}")
    print(f"FLOPs per training token: {fpt}")
    rate = model_matmul_rate(cfg, args.batch)
    print(f"measured matmul rate on this machine: {rate / 1e9:.2f} GFLOP/s")
    measured = measure_training_speed(cfg, args.batch, steps=args.steps, seed=args.seed)
    rep = speed_report(cfg, measured, rate)
    print(f"predicted tokens/s: {rep['predicted_tps']:.0f}")
    print(f"measured tokens/s:  {rep['measured_tps']:.0f}")
    print(f"measured / predicted: {rep['ratio']:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-gpt-cpu",
        description="A small GPT in NumPy that trains on a laptop CPU, checks its own gradients, "
                    "and prints predicted vs measured speed.")
    parser.add_argument("--version", action="version", version=f"tiny-gpt-cpu {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train on two-digit sums, then report accuracy and speed")
    p.add_argument("--steps", type=int, required=True, help="number of optimiser steps")
    _add_shape_args(p)
    p.add_argument("--batch", type=int, default=64, help="sequences per step")
    p.add_argument("--lr", type=float, default=3e-3, help="peak learning rate")
    p.add_argument("--log-every", type=int, default=0, help="print every N steps (0 = ten times)")
    p.add_argument("--save", default="", help="write the trained model to this .npz file")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("sample", help="let a model answer held-out sums")
    p.add_argument("--load", default="",
                   help="a .npz file written by train --save (pass the same --seed as training)")
    p.add_argument("--steps", type=int, default=300,
                   help="without --load, train this many steps first")
    _add_shape_args(p)
    p.add_argument("-n", type=int, default=8, help="how many held-out sums to show")
    p.set_defaults(func=_cmd_sample)

    p = sub.add_parser("gradcheck", help="compare hand-written gradients with finite differences")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-entries", type=int, default=20,
                   help="entries tested per parameter tensor")
    p.set_defaults(func=_cmd_gradcheck)

    p = sub.add_parser("flops", help="predicted vs measured training speed on this machine")
    _add_shape_args(p)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=20, help="timed training steps")
    p.set_defaults(func=_cmd_flops)
    return parser


def main(argv=None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
