import math
import unittest

import numpy as np

from tiny_gpt.optim import AdamW, clip_grad_norm, cosine_lr, global_grad_norm


def hand_adamw(p, grads, lr, b1, b2, eps, wd):
    """Plain-Python AdamW on one scalar, written from the textbook recipe."""
    m = v = 0.0
    for t, g in enumerate(grads, start=1):
        p = p * (1.0 - lr * wd)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        p = p - lr * m_hat / (math.sqrt(v_hat) + eps)
    return p


class AdamWTests(unittest.TestCase):
    def test_single_step_matches_a_hand_computation(self):
        params = {"w": np.array([[1.0]]), "b": np.array([2.0])}
        grads = {"w": np.array([[0.5]]), "b": np.array([-0.25])}
        opt = AdamW(params, lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
        opt.step(grads)
        # Step 1: m_hat = g and v_hat = g*g, so the update is g / (|g| + eps), about sign(g).
        # w is a matrix, so it also decays: 1.0 * (1 - 0.1 * 0.1) = 0.99.
        want_w = 1.0 * (1 - 0.1 * 0.1) - 0.1 * 0.5 / (0.5 + 1e-8)
        # b is a vector, so it does not decay.
        want_b = 2.0 - 0.1 * (-0.25) / (0.25 + 1e-8)
        self.assertAlmostEqual(float(params["w"][0, 0]), want_w, places=12)
        self.assertAlmostEqual(float(params["b"][0]), want_b, places=12)

    def test_three_steps_match_the_scalar_recipe(self):
        lr, b1, b2, eps, wd = 0.05, 0.9, 0.999, 1e-8, 0.2
        gs = [0.3, -0.7, 0.1]
        params = {"w": np.array([[1.5]])}
        opt = AdamW(params, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
        for g in gs:
            opt.step({"w": np.array([[g]])})
        want = hand_adamw(1.5, gs, lr, b1, b2, eps, wd)
        self.assertAlmostEqual(float(params["w"][0, 0]), want, places=12)

    def test_step_changes_the_original_arrays_in_place(self):
        w = np.ones((2, 2))
        params = {"w": w}
        AdamW(params, lr=0.1).step({"w": np.ones((2, 2))})
        self.assertTrue((w < 1.0).all())

    def test_weight_decay_alone_shrinks_matrices_but_not_vectors(self):
        params = {"W": np.ones((2, 2)), "b": np.ones(3)}
        opt = AdamW(params, lr=0.1, weight_decay=0.5)
        opt.step({"W": np.zeros((2, 2)), "b": np.zeros(3)})
        # Zero gradient: Adam's own update is 0 / (0 + eps) = 0, only the decay acts.
        self.assertTrue(np.allclose(params["W"], 1.0 - 0.1 * 0.5))
        self.assertTrue(np.array_equal(params["b"], np.ones(3)))

    def test_minimises_a_quadratic(self):
        params = {"w": np.array([[3.0, -2.0]])}
        opt = AdamW(params, lr=0.1, weight_decay=0.0)
        for _ in range(500):
            opt.step({"w": 2.0 * params["w"]})  # gradient of sum(w^2)
        self.assertLess(float(np.abs(params["w"]).max()), 0.05)

    def test_float32_state_stays_float32(self):
        params = {"w": np.ones((2, 2), dtype=np.float32)}
        opt = AdamW(params, lr=0.1)
        opt.step({"w": np.ones((2, 2), dtype=np.float32)})
        self.assertEqual(params["w"].dtype, np.float32)
        self.assertEqual(opt.m["w"].dtype, np.float32)


class ClipTests(unittest.TestCase):
    def test_global_norm_of_a_three_four_five_triangle(self):
        grads = {"a": np.array([3.0]), "b": np.array([[4.0]])}
        self.assertAlmostEqual(global_grad_norm(grads), 5.0, places=12)

    def test_clipping_scales_to_the_limit_and_reports_the_old_norm(self):
        grads = {"a": np.array([3.0]), "b": np.array([[4.0]])}
        before = clip_grad_norm(grads, 1.0)
        self.assertAlmostEqual(before, 5.0, places=12)
        self.assertAlmostEqual(global_grad_norm(grads), 1.0, places=12)
        # Direction is kept: 3 : 4 stays 3 : 4.
        self.assertAlmostEqual(float(grads["a"][0] / grads["b"][0, 0]), 0.75, places=12)

    def test_small_gradients_are_left_alone(self):
        grads = {"a": np.array([0.3]), "b": np.array([0.4])}
        clip_grad_norm(grads, 1.0)
        self.assertEqual(float(grads["a"][0]), 0.3)
        self.assertEqual(float(grads["b"][0]), 0.4)


class ScheduleTests(unittest.TestCase):
    def test_warmup_is_linear(self):
        # warmup of 10 steps to a peak of 1.0: step 0 gives 0.1, step 4 gives 0.5.
        self.assertAlmostEqual(cosine_lr(0, 110, 1.0, 10), 0.1, places=12)
        self.assertAlmostEqual(cosine_lr(4, 110, 1.0, 10), 0.5, places=12)

    def test_peak_midpoint_and_floor(self):
        self.assertAlmostEqual(cosine_lr(10, 110, 1.0, 10), 1.0, places=12)
        # Halfway through the decay cos(pi / 2) = 0, so lr = floor + (1 - floor) / 2.
        self.assertAlmostEqual(cosine_lr(60, 110, 1.0, 10, min_ratio=0.1), 0.55, places=12)
        self.assertAlmostEqual(cosine_lr(110, 110, 1.0, 10, min_ratio=0.1), 0.1, places=12)

    def test_never_rises_after_the_peak(self):
        values = [cosine_lr(s, 200, 1.0, 20) for s in range(20, 201)]
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(values, values[1:])))


if __name__ == "__main__":
    unittest.main()
