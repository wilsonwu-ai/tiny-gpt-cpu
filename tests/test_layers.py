import math
import unittest

import numpy as np

from tiny_gpt import layers as L
from tiny_gpt.gradcheck import check_layer, numeric_grad, rel_error, sample_positions

LIMIT = 1e-5


def rand(rng, *shape, scale=1.0):
    return scale * rng.standard_normal(shape)


class LayerGradientTests(unittest.TestCase):
    """Each layer's backward against finite differences, in float64."""

    def assert_small(self, errors):
        for name, err in errors.items():
            self.assertLess(err, LIMIT, f"{name}: relative error {err}")

    def test_linear(self):
        rng = np.random.default_rng(0)
        inputs = {"x": rand(rng, 2, 3, 5), "W": rand(rng, 5, 4), "b": rand(rng, 4)}
        errs = check_layer(L.linear_forward, L.linear_backward, inputs, seed=1)
        self.assertEqual(set(errs), {"x", "W", "b"})
        self.assert_small(errs)

    def test_layernorm(self):
        rng = np.random.default_rng(1)
        inputs = {"x": rand(rng, 2, 3, 6), "g": 1.0 + rand(rng, 6, scale=0.3),
                  "b": rand(rng, 6, scale=0.3)}
        self.assert_small(check_layer(L.layernorm_forward, L.layernorm_backward, inputs, seed=2))

    def test_gelu(self):
        rng = np.random.default_rng(2)
        inputs = {"x": rand(rng, 3, 4, scale=2.0)}
        self.assert_small(check_layer(L.gelu_forward, L.gelu_backward, inputs, seed=3))

    def test_attention(self):
        rng = np.random.default_rng(3)
        D = 8
        inputs = {"x": rand(rng, 2, 5, D), "Wqkv": rand(rng, D, 3 * D, scale=0.5),
                  "bqkv": rand(rng, 3 * D, scale=0.2), "Wo": rand(rng, D, D, scale=0.5),
                  "bo": rand(rng, D, scale=0.2)}

        def fwd(x, Wqkv, bqkv, Wo, bo):
            return L.attention_forward(x, Wqkv, bqkv, Wo, bo, 2)

        errs = check_layer(fwd, L.attention_backward, inputs, seed=4)
        self.assertEqual(len(errs), 5)
        self.assert_small(errs)

    def test_mlp(self):
        rng = np.random.default_rng(4)
        inputs = {"x": rand(rng, 2, 3, 4), "W1": rand(rng, 4, 9, scale=0.6),
                  "b1": rand(rng, 9, scale=0.3), "W2": rand(rng, 9, 4, scale=0.6),
                  "b2": rand(rng, 4, scale=0.3)}
        self.assert_small(check_layer(L.mlp_forward, L.mlp_backward, inputs, seed=5))

    def test_embedding(self):
        rng = np.random.default_rng(5)
        idx = np.array([[0, 2, 2, 4], [1, 2, 0, 0]])
        inputs = {"table": rand(rng, 5, 3)}

        def fwd(table):
            return L.embedding_forward(idx, table)

        self.assert_small(check_layer(fwd, L.embedding_backward, inputs, seed=6, max_entries=100))

    def test_cross_entropy_with_mask(self):
        rng = np.random.default_rng(6)
        logits = rand(rng, 2, 4, 5)
        targets = rng.integers(0, 5, size=(2, 4))
        mask = np.array([0.0, 0.0, 1.0, 1.0])
        _, cache = L.cross_entropy_forward(logits, targets, mask)
        analytic = L.cross_entropy_backward(cache)

        def f():
            return L.cross_entropy_forward(logits, targets, mask)[0]

        positions = sample_positions(logits.shape, 40, np.random.default_rng(0))
        numeric = numeric_grad(f, logits, positions, 1e-6)
        self.assertLess(rel_error(np.array([analytic[p] for p in positions]), numeric), LIMIT)

    def test_checker_catches_a_wrong_backward(self):
        rng = np.random.default_rng(7)
        inputs = {"x": rand(rng, 2, 3, 5), "W": rand(rng, 5, 4), "b": rand(rng, 4)}

        def wrong_backward(dy, cache):
            dx, dW, db = L.linear_backward(dy, cache)
            return dx, dW * 1.01, db  # a one percent error in the weight gradient

        errs = check_layer(L.linear_forward, wrong_backward, inputs, seed=1)
        self.assertGreater(errs["W"], 1e-3)
        self.assertLess(errs["x"], LIMIT)


class LayerBehaviourTests(unittest.TestCase):
    def test_linear_matches_plain_matmul_on_a_worked_example(self):
        x = np.array([[1.0, 2.0]])
        W = np.array([[3.0, 0.0, 1.0], [0.0, 4.0, 1.0]])
        b = np.array([10.0, 20.0, 30.0])
        y, _ = L.linear_forward(x, W, b)
        # 1*3 + 2*0 + 10 = 13; 1*0 + 2*4 + 20 = 28; 1*1 + 2*1 + 30 = 33
        self.assertTrue(np.array_equal(y, np.array([[13.0, 28.0, 33.0]])))

    def test_layernorm_output_has_zero_mean_and_unit_variance(self):
        rng = np.random.default_rng(0)
        x = rand(rng, 4, 7, 16, scale=3.0) + 5.0
        y, _ = L.layernorm_forward(x, np.ones(16), np.zeros(16))
        self.assertTrue(np.allclose(y.mean(axis=-1), 0.0, atol=1e-9))
        self.assertTrue(np.allclose(y.var(axis=-1), 1.0, atol=1e-3))

    def test_gelu_known_values(self):
        y, _ = L.gelu_forward(np.array([0.0, 10.0, -10.0]))
        self.assertAlmostEqual(float(y[0]), 0.0, places=12)
        self.assertAlmostEqual(float(y[1]), 10.0, places=6)
        self.assertAlmostEqual(float(y[2]), 0.0, places=6)
        # Independent evaluation of the tanh formula at x = 1.
        want = 0.5 * (1.0 + math.tanh(math.sqrt(2 / math.pi) * (1.0 + 0.044715)))
        got, _ = L.gelu_forward(np.array([1.0]))
        self.assertAlmostEqual(float(got[0]), want, places=12)

    def test_softmax_rows_sum_to_one_and_survive_huge_inputs(self):
        x = np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]])
        p = L.softmax(x)
        self.assertTrue(np.allclose(p.sum(axis=-1), 1.0))
        self.assertTrue(np.allclose(p[1], 1.0 / 3.0))
        self.assertTrue(np.all(np.isfinite(p)))

    def test_attention_weights_are_lower_triangular(self):
        rng = np.random.default_rng(1)
        D = 8
        x = rand(rng, 2, 6, D)
        _, cache = L.attention_forward(
            x, rand(rng, D, 3 * D, scale=0.5), np.zeros(3 * D),
            rand(rng, D, D, scale=0.5), np.zeros(D), 2)
        p = cache[4]
        upper = np.triu(np.ones((6, 6), dtype=bool), k=1)
        self.assertEqual(float(np.abs(p[..., upper]).max()), 0.0)
        self.assertTrue(np.allclose(p.sum(axis=-1), 1.0))

    def test_cross_entropy_of_equal_logits_is_log_of_vocab(self):
        logits = np.zeros((2, 3, 7))
        targets = np.zeros((2, 3), dtype=np.int64)
        loss, _ = L.cross_entropy_forward(logits, targets, np.ones(3))
        self.assertAlmostEqual(loss, math.log(7), places=12)

    def test_masked_positions_get_zero_gradient_and_no_loss(self):
        rng = np.random.default_rng(2)
        logits = rand(rng, 2, 4, 5)
        targets = rng.integers(0, 5, size=(2, 4))
        mask = np.array([0.0, 1.0, 0.0, 1.0])
        loss, cache = L.cross_entropy_forward(logits, targets, mask)
        d = L.cross_entropy_backward(cache)
        self.assertEqual(float(np.abs(d[:, [0, 2], :]).max()), 0.0)
        # Changing a masked target leaves the loss untouched.
        other = targets.copy()
        other[:, 0] = (other[:, 0] + 1) % 5
        self.assertEqual(L.cross_entropy_forward(logits, other, mask)[0], loss)

    def test_empty_mask_raises(self):
        with self.assertRaises(ValueError):
            L.cross_entropy_forward(np.zeros((1, 2, 3)), np.zeros((1, 2), dtype=np.int64),
                                    np.zeros(2))

    def test_float32_stays_float32(self):
        rng = np.random.default_rng(3)
        D = 8
        x = rand(rng, 2, 4, D).astype(np.float32)
        h, _ = L.layernorm_forward(x, np.ones(D, np.float32), np.zeros(D, np.float32))
        a, cache = L.attention_forward(
            h, rand(rng, D, 3 * D).astype(np.float32), np.zeros(3 * D, np.float32),
            rand(rng, D, D).astype(np.float32), np.zeros(D, np.float32), 2)
        g, _ = L.gelu_forward(a)
        self.assertEqual(h.dtype, np.float32)
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(g.dtype, np.float32)
        self.assertEqual(L.attention_backward(np.ones_like(a), cache)[0].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
