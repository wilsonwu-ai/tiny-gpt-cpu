"""Bench: train the default tiny GPT, then print accuracy and predicted vs measured speed.

Run from the repo root:  python3 bench/run_bench.py   (add --quick for a few seconds)

Prints only a markdown block. Everything is seeded, so only the timings change
between runs. The speed numbers describe the machine this ran on and no other.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import math
import os
import platform

from tiny_gpt.data import SEQ_LEN, VOCAB_SIZE, make_dataset
from tiny_gpt.flops import measure_training_speed, model_matmul_rate, speed_report
from tiny_gpt.model import GPT, GPTConfig
from tiny_gpt.train import TrainConfig, evaluate_loss, exact_match_accuracy, train

WIDTH, LAYERS, HEADS, BATCH, SEED = 64, 2, 4, 64, 0
FULL_STEPS, QUICK_STEPS = 5000, 40
FULL_PROBE, QUICK_PROBE = 30, 5


def make_cfg(width: int) -> GPTConfig:
    return GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=width,
                     n_layers=LAYERS, n_heads=HEADS)


def collect(quick: bool) -> dict:
    """Run everything and return the raw measured numbers."""
    steps = QUICK_STEPS if quick else FULL_STEPS
    probe_steps = QUICK_PROBE if quick else FULL_PROBE
    rate_kwargs = {"min_seconds": 0.01, "trials": 3} if quick else {}
    cfg = make_cfg(WIDTH)
    data = make_dataset(SEED)
    model = GPT(cfg, seed=SEED)
    start_loss = evaluate_loss(model, data.heldout_pairs)
    result = train(model, data, TrainConfig(steps=steps, batch_size=BATCH, seed=SEED))
    res = {
        "quick": quick, "steps": steps, "batch": BATCH, "seeds": 1,
        "n_train": len(data.train_pairs), "n_held": len(data.heldout_pairs),
        "uniform_loss": math.log(VOCAB_SIZE), "start_loss": start_loss,
        "train_loss": evaluate_loss(model, data.train_pairs[:2000]),
        "held_loss": evaluate_loss(model, data.heldout_pairs),
        "accuracy": exact_match_accuracy(model, data.heldout_pairs),
        "step_seconds": result.step_seconds,
        "cpus": os.cpu_count() or 1,
        "probe_steps": probe_steps,
    }
    rate = model_matmul_rate(cfg, BATCH, **rate_kwargs)
    res["main"] = speed_report(cfg, result.tokens_per_second, rate)
    res["sweep"] = []
    for width in (WIDTH, 2 * WIDTH):
        c = make_cfg(width)
        r = model_matmul_rate(c, BATCH, **rate_kwargs)
        tps = measure_training_speed(c, BATCH, steps=probe_steps, seed=SEED)
        row = speed_report(c, tps, r)
        row["width"] = width
        res["sweep"].append(row)
    return res


def render(res: dict) -> str:
    """Turn the numbers into the markdown block. Each value is formatted once and reused."""
    m = res["main"]
    lo, hi = res["sweep"]
    s = {
        "params": f"{m['params']:,}", "steps": f"{res['steps']:,}", "batch": str(res["batch"]),
        "n_train": f"{res['n_train']:,}", "n_held": f"{res['n_held']:,}",
        "uniform": f"{res['uniform_loss']:.4f}", "start": f"{res['start_loss']:.4f}",
        "train_loss": f"{res['train_loss']:.4f}", "held_loss": f"{res['held_loss']:.4f}",
        "acc": f"{res['accuracy'] * 100:.1f}%", "secs": f"{res['step_seconds']:.1f}",
        "fpt": f"{m['flops_per_token']:,}", "rate": f"{m['matmul_rate'] / 1e9:.2f}",
        "pred": f"{m['predicted_tps']:,.0f}", "meas": f"{m['measured_tps']:,.0f}",
        "ratio": f"{m['ratio']:.3f}", "cpus": str(res["cpus"]),
        "w1": str(lo["width"]), "w2": str(hi["width"]), "probe": str(res["probe_steps"]),
    }
    pred_factor = hi["predicted_tps"] / lo["predicted_tps"]
    meas_factor = hi["measured_tps"] / lo["measured_tps"]
    s["pf"], s["mf"] = f"{pred_factor:.2f}", f"{meas_factor:.2f}"
    if pred_factor < 1.0 and meas_factor < 1.0:
        direction = "both fell"
    elif pred_factor > 1.0 and meas_factor > 1.0:
        direction = "both rose"
    else:
        direction = "they moved in opposite directions"

    lines = []
    if res["quick"]:
        lines += ["_Quick run: too few steps to learn the task, so the accuracy below is not "
                  "the default bench result._", ""]
    lines += [
        "| Model and training | Value |", "|---|---|",
        f"| Parameters | {s['params']} |",
        f"| Training steps (batch of {s['batch']} sums) | {s['steps']} |",
        f"| Seeds | {res['seeds']} |",
        f"| Loss before training (held-out, answer digits) | {s['start']} |",
        f"| Uniform-guess loss, ln(vocabulary size) | {s['uniform']} |",
        f"| Train loss after training | {s['train_loss']} |",
        f"| Held-out loss after training | {s['held_loss']} |",
        f"| Held-out exact-match accuracy ({s['n_held']} unseen sums) | {s['acc']} |",
        "", "| Speed on this machine | Value |", "|---|---|",
        f"| FLOPs per training token | {s['fpt']} |",
        f"| Measured matmul rate (GFLOP/s) | {s['rate']} |",
        f"| Predicted tokens/s | {s['pred']} |",
        f"| Measured tokens/s | {s['meas']} |",
        f"| Measured / predicted | {s['ratio']} |",
        f"| Time inside training steps (s) | {s['secs']} |",
        "", f"Width check, each width timed over {s['probe']} steps:", "",
        "| Width | Parameters | FLOPs per token | Predicted tokens/s | Measured tokens/s "
        "| Measured / predicted |",
        "|---|---|---|---|---|---|",
    ]
    for row in (lo, hi):
        lines.append(f"| {row['width']} | {row['params']:,} | {row['flops_per_token']:,} "
                     f"| {row['predicted_tps']:,.0f} | {row['measured_tps']:,.0f} "
                     f"| {row['ratio']:.3f} |")
    lines += [
        "",
        f"A GPT with {s['params']} parameters, trained for {s['steps']} steps on "
        f"{s['n_train']} two-digit sums with one seed, wrote the whole answer correctly for "
        f"{s['acc']} of {s['n_held']} sums it never saw in training, starting from a loss of "
        f"{s['start']} against {s['uniform']} for a uniform guess.",
        f"On this machine ({s['cpus']} logical CPUs) the FLOPs math predicted {s['pred']} tokens "
        f"per second and training measured {s['meas']}, so the measured speed was {s['ratio']} "
        f"times the prediction.",
        f"Doubling the width from {s['w1']} to {s['w2']} multiplied the predicted speed by "
        f"{s['pf']} and the measured speed by {s['mf']}, so {direction}.",
        "",
        f"Measured with python3 bench/run_bench.py, Python {platform.python_version()}, "
        f"{platform.machine()}.",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="a few dozen steps, runs in seconds")
    args = parser.parse_args(argv)
    print(render(collect(args.quick)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
