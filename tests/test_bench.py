import contextlib
import importlib.util
import io
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_bench():
    spec = importlib.util.spec_from_file_location("run_bench", ROOT / "bench" / "run_bench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(measured_big):
    def row(width, predicted, measured, ratio):
        return {"width": width, "params": 1000 * width, "flops_per_token": 5000 * width,
                "matmul_rate": 5e9, "predicted_tps": predicted, "measured_tps": measured,
                "ratio": ratio}

    return {
        "quick": False, "steps": 100, "batch": 64, "seeds": 1, "n_train": 8000, "n_held": 2000,
        "uniform_loss": math.log(12), "start_loss": 2.5, "train_loss": 0.1, "held_loss": 0.2,
        "accuracy": 0.9, "step_seconds": 12.0, "cpus": 8, "probe_steps": 5,
        "main": row(64, 1.0e6, 2.0e5, 0.2),
        "sweep": [row(64, 1.0e6, 1.0e5, 0.1), row(128, 2.5e5, measured_big, 0.16)],
    }


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.bench = load_bench()

    def test_factors_and_direction_come_from_the_inputs(self):
        text = self.bench.render(synthetic(4.0e4))
        # Predicted: 2.5e5 / 1.0e6 = 0.25. Measured: 4.0e4 / 1.0e5 = 0.40.
        self.assertIn("multiplied the predicted speed by 0.25 and the measured speed by 0.40", text)
        self.assertIn("both fell", text)

    def test_opposite_directions_are_reported(self):
        text = self.bench.render(synthetic(2.0e5))
        self.assertIn("by 0.25 and the measured speed by 2.00", text)
        self.assertIn("they moved in opposite directions", text)

    def test_table_and_sentence_use_the_same_precision(self):
        text = self.bench.render(synthetic(4.0e4))
        self.assertGreaterEqual(text.count("90.0%"), 2)      # table row and sentence
        self.assertGreaterEqual(text.count("0.200"), 2)      # ratio in table and sentence
        self.assertGreaterEqual(text.count("1,000,000"), 2)  # predicted tokens/s
        self.assertNotIn("90%", text.replace("90.0%", ""))   # no differently rounded accuracy

    def test_last_line_and_no_paths(self):
        text = self.bench.render(synthetic(4.0e4))
        last = text.splitlines()[-1]
        self.assertTrue(last.startswith("Measured with python3 bench/run_bench.py, Python "), last)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn("/Users", text)


class QuickRunTests(unittest.TestCase):
    def test_quick_bench_prints_only_markdown(self):
        bench = load_bench()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.main(["--quick"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("| Model and training | Value |", text)
        self.assertIn("| Speed on this machine | Value |", text)
        self.assertIn("| Width | Parameters |", text)
        self.assertIn("Quick run", text)
        rows = text.splitlines()
        self.assertEqual(len([r for r in rows if r.startswith("| 64 | ")]), 1)
        self.assertEqual(len([r for r in rows if r.startswith("| 128 | ")]), 1)
        self.assertTrue(text.strip().splitlines()[-1].startswith("Measured with python3"))
        self.assertNotIn(str(ROOT), text)


if __name__ == "__main__":
    unittest.main()
