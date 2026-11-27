import math
import unittest

import numpy as np

from tiny_gpt import flops
from tiny_gpt.model import GPT, GPTConfig


class CountTests(unittest.TestCase):
    def test_hand_worked_flops_per_token(self):
        cfg = GPTConfig(vocab_size=5, block_size=4, d_model=8, n_layers=1, n_heads=2)
        # Weights inside matmuls: qkv 8*24 = 192, output 8*8 = 64,
        # MLP 8*32 + 32*8 = 512, head 8*5 = 40. Total 808.
        self.assertEqual(flops.linear_weight_params(cfg), 808)
        # 6 * 808 = 4848, attention 12 * 1 layer * 4 positions * 8 width = 384.
        self.assertEqual(flops.flops_per_token(cfg), 4848 + 384)

    def test_matmul_weight_count_agrees_with_the_real_parameter_arrays(self):
        for cfg in (GPTConfig(d_model=16, n_layers=3, n_heads=2),
                    GPTConfig(d_model=24, n_layers=1, n_heads=4, d_mlp=50)):
            params = GPT(cfg).params
            matrices = sum(p.size for k, p in params.items()
                           if p.ndim == 2 and k not in ("tok_emb", "pos_emb"))
            self.assertEqual(flops.linear_weight_params(cfg), matrices)

    def test_total_params_agree_with_the_real_model(self):
        cfg = GPTConfig(d_model=32, n_layers=2, n_heads=4)
        self.assertEqual(flops.count_params(cfg), GPT(cfg).n_params())

    def test_sequence_length_only_moves_the_attention_term(self):
        cfg = GPTConfig(d_model=16, n_layers=2, n_heads=2)
        short = flops.flops_per_token(cfg, seq_len=4)
        long = flops.flops_per_token(cfg, seq_len=8)
        self.assertEqual(long - short, 12 * cfg.n_layers * 4 * cfg.d_model)

    def test_doubling_width_roughly_quadruples_the_cost(self):
        small = flops.flops_per_token(GPTConfig(d_model=64, n_layers=2, n_heads=4))
        big = flops.flops_per_token(GPTConfig(d_model=128, n_layers=2, n_heads=4))
        self.assertGreater(big / small, 3.0)
        self.assertLess(big / small, 4.0 + 1e-9)


class SpeedTests(unittest.TestCase):
    def test_matmul_rate_is_positive_and_finite(self):
        rate = flops.measure_matmul_rate(32, 16, 32, min_seconds=0.002, trials=2)
        self.assertGreater(rate, 0.0)
        self.assertTrue(math.isfinite(rate))

    def test_repeated_rate_measurements_are_on_the_same_scale(self):
        # Two calls may differ in speed, but both must report FLOPs on the same scale.
        a = flops.measure_matmul_rate(64, 32, 64, min_seconds=0.002, trials=2)
        b = flops.measure_matmul_rate(64, 32, 64, min_seconds=0.002, trials=2)
        self.assertLess(max(a, b) / min(a, b), 50.0)

    def test_predicted_speed_is_rate_over_flops(self):
        self.assertEqual(flops.predicted_tokens_per_second(6.0e9, 3.0e6), 2000.0)

    def test_report_ties_the_numbers_together(self):
        cfg = GPTConfig(d_model=16, n_layers=1, n_heads=2)
        rep = flops.speed_report(cfg, measured_tps=1234.0, rate_flops=5.0e9)
        self.assertEqual(rep["params"], flops.count_params(cfg))
        self.assertEqual(rep["flops_per_token"], flops.flops_per_token(cfg))
        self.assertAlmostEqual(rep["predicted_tps"] * rep["flops_per_token"], 5.0e9, delta=1e-3)
        self.assertAlmostEqual(rep["ratio"] * rep["predicted_tps"], 1234.0, places=6)
        self.assertEqual(rep["measured_tps"], 1234.0)

    def test_measured_training_speed_is_positive(self):
        cfg = GPTConfig(d_model=16, n_layers=1, n_heads=2)
        tps = flops.measure_training_speed(cfg, batch_size=8, steps=3, warmup_steps=1)
        self.assertGreater(tps, 0.0)
        self.assertTrue(math.isfinite(tps))

    def test_bigger_model_is_slower_per_token(self):
        small = GPTConfig(d_model=16, n_layers=1, n_heads=2)
        big = GPTConfig(d_model=96, n_layers=3, n_heads=4)
        a = flops.measure_training_speed(small, batch_size=16, steps=6, warmup_steps=2)
        b = flops.measure_training_speed(big, batch_size=16, steps=6, warmup_steps=2)
        self.assertGreater(a, b)


if __name__ == "__main__":
    unittest.main()
