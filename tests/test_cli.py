import contextlib
import io
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tiny_gpt import cli
from tiny_gpt.checkpoint import load_model, save_model
from tiny_gpt.flops import flops_per_token
from tiny_gpt.model import GPT, GPTConfig

ROOT = pathlib.Path(__file__).resolve().parent.parent
SMALL_ARGS = ["--width", "16", "--layers", "1", "--heads", "2"]


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class HelpTests(unittest.TestCase):
    def test_help_lists_every_subcommand(self):
        text = cli.build_parser().format_help()
        for name in ("train", "sample", "gradcheck", "flops"):
            self.assertIn(name, text)

    def test_module_entry_point_runs(self):
        proc = subprocess.run([sys.executable, "-m", "tiny_gpt", "--help"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for name in ("train", "sample", "gradcheck", "flops"):
            self.assertIn(name, proc.stdout)

    def test_missing_steps_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cli.main(["train"])
        self.assertEqual(ctx.exception.code, 2)


class TrainTests(unittest.TestCase):
    ARGS = ["train", "--steps", "12", "--batch", "8", "--log-every", "6"] + SMALL_ARGS

    def test_train_prints_accuracy_and_both_speeds(self):
        code, out, _ = run(self.ARGS)
        self.assertEqual(code, 0)
        self.assertIn("step 6/12", out)
        self.assertIn("step 12/12", out)
        self.assertRegex(out, r"held-out exact match: \d+\.\d% of \d+ unseen sums")
        m = re.search(r"predicted (\d+) tokens/s, measured (\d+) tokens/s, "
                      r"measured/predicted ([0-9.]+)", out)
        self.assertIsNotNone(m, out)
        predicted, measured, ratio = int(m.group(1)), int(m.group(2)), float(m.group(3))
        self.assertGreater(predicted, 0)
        self.assertGreater(measured, 0)
        self.assertAlmostEqual(ratio, measured / predicted, delta=0.02 * ratio + 0.002)

    def test_everything_except_timing_is_deterministic(self):
        def stable(text):
            return [ln for ln in text.splitlines() if not ln.startswith("speed:")]

        self.assertEqual(stable(run(self.ARGS)[1]), stable(run(self.ARGS)[1]))
        other = ["train", "--steps", "12", "--batch", "8", "--log-every", "6", "--seed", "1"] \
            + SMALL_ARGS
        self.assertNotEqual(stable(run(self.ARGS)[1]), stable(run(other)[1]))

    def test_save_then_sample_from_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.npz")
            code, out, _ = run(self.ARGS + ["--save", path])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(path))
            code, out, _ = run(["sample", "--load", path, "-n", "3"])
            self.assertEqual(code, 0)
            self.assertEqual(out.count("reads as"), 3)
            self.assertIn("of 3 held-out sums correct", out)

    def test_bad_width_and_heads_exit_with_code_two(self):
        code, out, err = run(["train", "--steps", "2", "--width", "10", "--heads", "4"])
        self.assertEqual(code, 2)
        self.assertIn("error", err)
        self.assertEqual(out, "")

    def test_zero_steps_exits_with_code_two(self):
        code, _, err = run(["train", "--steps", "0"] + SMALL_ARGS)
        self.assertEqual(code, 2)
        self.assertIn("error", err)


class SampleTests(unittest.TestCase):
    def test_sample_without_a_file_trains_briefly_and_prints_lines(self):
        code, out, _ = run(["sample", "--steps", "3", "-n", "4"] + SMALL_ARGS)
        self.assertEqual(code, 0)
        self.assertEqual(out.count("reads as"), 4)
        self.assertRegex(out, r"\d of 4 held-out sums correct")

    def test_missing_file_exits_with_code_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run(["sample", "--load", os.path.join(tmp, "nope.npz")])
        self.assertEqual(code, 2)
        self.assertIn("error", err)


class GradcheckTests(unittest.TestCase):
    def test_default_gradcheck_passes(self):
        code, out, _ = run(["gradcheck"])
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)
        self.assertIn("tok_emb", out)
        self.assertIn("l1.attn.Wqkv", out)

    def test_a_bad_gradient_makes_the_command_fail(self):
        with mock.patch.object(cli, "check_model", return_value={"w": 0.5}):
            code, out, _ = run(["gradcheck"])
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)


class FlopsTests(unittest.TestCase):
    def test_flops_prints_formula_and_both_speeds(self):
        code, out, _ = run(["flops", "--batch", "8", "--steps", "3"] + SMALL_ARGS)
        self.assertEqual(code, 0)
        cfg = GPTConfig(d_model=16, n_layers=1, n_heads=2)
        self.assertIn(f"FLOPs per training token: {flops_per_token(cfg)}", out)
        self.assertIn("formula:", out)
        self.assertRegex(out, r"predicted tokens/s: \d+")
        self.assertRegex(out, r"measured tokens/s:\s+\d+")
        self.assertRegex(out, r"measured / predicted: [0-9.]+")

    def test_doubling_width_raises_the_printed_flops_per_token(self):
        def printed(width):
            _, out, _ = run(["flops", "--width", str(width), "--layers", "1", "--heads", "2",
                             "--batch", "8", "--steps", "2"])
            return int(re.search(r"FLOPs per training token: (\d+)", out).group(1))

        self.assertGreater(printed(32), printed(16))


class CheckpointTests(unittest.TestCase):
    def test_round_trip_keeps_every_parameter_and_the_logits(self):
        cfg = GPTConfig(d_model=16, n_layers=2, n_heads=2)
        model = GPT(cfg, seed=5)
        idx = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.npz")
            save_model(model, path)
            loaded = load_model(path)
        self.assertEqual(loaded.cfg, cfg)
        self.assertEqual(set(loaded.params), set(model.params))
        for name in model.params:
            self.assertTrue(np.array_equal(loaded.params[name], model.params[name]), name)
            self.assertEqual(loaded.params[name].dtype, model.params[name].dtype)
        self.assertTrue(np.array_equal(loaded.logits(idx), model.logits(idx)))


if __name__ == "__main__":
    unittest.main()
