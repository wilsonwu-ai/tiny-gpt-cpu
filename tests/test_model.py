import math
import unittest

import numpy as np

from tiny_gpt.data import SEQ_LEN, VOCAB_SIZE, answer_mask, encode_pairs, make_dataset
from tiny_gpt.flops import count_params
from tiny_gpt.gradcheck import check_model, randomize
from tiny_gpt.model import GPT, GPTConfig

TINY = GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=8, n_layers=2, n_heads=2)


def tiny_batch(n=3, seed=0):
    pairs = make_dataset(seed).train_pairs[:n]
    tokens = encode_pairs(pairs)
    return tokens[:, :-1], tokens[:, 1:]


def float64_model(cfg=TINY, seed=0):
    model = GPT(cfg, seed=seed, dtype=np.float64, init_std=0.3)
    randomize(model, seed=seed + 1)
    return model


class WholeModelGradientTests(unittest.TestCase):
    def test_every_parameter_matches_finite_differences(self):
        model = float64_model()
        x, y = tiny_batch(2)
        errors = check_model(model, x, y, answer_mask(SEQ_LEN - 1), seed=0, max_entries=30)
        self.assertEqual(set(errors), set(model.params))
        for name, err in errors.items():
            self.assertLess(err, 1e-5, f"{name}: relative error {err}")

    def test_single_layer_single_head_model_also_checks_out(self):
        cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=6, n_layers=1,
                        n_heads=1)
        model = float64_model(cfg, seed=4)
        x, y = tiny_batch(2, seed=1)
        errors = check_model(model, x, y, answer_mask(SEQ_LEN - 1), seed=2)
        self.assertLess(max(errors.values()), 1e-5)

    def test_check_model_refuses_float32(self):
        model = GPT(TINY, seed=0)
        x, y = tiny_batch(1)
        with self.assertRaises(ValueError):
            check_model(model, x, y, answer_mask(SEQ_LEN - 1))

    def test_grads_have_the_shape_and_dtype_of_params(self):
        model = GPT(TINY, seed=0)
        x, y = tiny_batch(2)
        _, grads = model.loss_and_grads(x, y, answer_mask(SEQ_LEN - 1))
        self.assertEqual(set(grads), set(model.params))
        for name, p in model.params.items():
            self.assertEqual(grads[name].shape, p.shape, name)
            self.assertEqual(grads[name].dtype, p.dtype, name)


class CausalMaskTests(unittest.TestCase):
    def test_a_later_token_never_changes_earlier_logits(self):
        model = float64_model()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, VOCAB_SIZE, size=(3, SEQ_LEN - 1))
        base = model.logits(idx)
        for k in range(1, SEQ_LEN - 1):
            changed = idx.copy()
            changed[:, k:] = (changed[:, k:] + 1 + rng.integers(0, 5, size=changed[:, k:].shape)) \
                % VOCAB_SIZE
            self.assertTrue((changed[:, k:] != idx[:, k:]).all())
            out = model.logits(changed)
            self.assertTrue(np.allclose(out[:, :k], base[:, :k], atol=1e-12, rtol=0),
                            f"logits before position {k} moved")
            # The check can fail the other way too: later positions must react.
            self.assertGreater(float(np.abs(out[:, k:] - base[:, k:]).max()), 1e-6)

    def test_the_gradient_from_an_early_loss_does_not_reach_later_tokens(self):
        # Put the loss on position 2 only. Embedding rows for tokens that occur
        # only after position 2 must receive exactly zero gradient.
        model = float64_model()
        idx = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        targets = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        mask = np.zeros(SEQ_LEN - 1)
        mask[2] = 1.0
        _, grads = model.loss_and_grads(idx, targets, mask)
        pos_grad = grads["pos_emb"]
        self.assertGreater(float(np.abs(pos_grad[:3]).max()), 0.0)
        self.assertEqual(float(np.abs(pos_grad[3:]).max()), 0.0)
        later_token_rows = grads["tok_emb"][3:8]
        self.assertEqual(float(np.abs(later_token_rows).max()), 0.0)


class InitAndShapeTests(unittest.TestCase):
    def test_logits_shape(self):
        model = GPT(TINY, seed=0)
        x, _ = tiny_batch(4)
        self.assertEqual(model.logits(x).shape, (4, SEQ_LEN - 1, VOCAB_SIZE))

    def test_shorter_sequences_work_and_longer_ones_raise(self):
        model = GPT(TINY, seed=0)
        self.assertEqual(model.logits(np.zeros((1, 3), dtype=np.int64)).shape, (1, 3, VOCAB_SIZE))
        with self.assertRaises(ValueError):
            model.logits(np.zeros((1, SEQ_LEN), dtype=np.int64))
        with self.assertRaises(ValueError):
            model.logits(np.zeros(5, dtype=np.int64))

    def test_param_count_matches_the_closed_form(self):
        for cfg in (TINY,
                    GPTConfig(vocab_size=12, block_size=8, d_model=16, n_layers=1, n_heads=4),
                    GPTConfig(vocab_size=12, block_size=8, d_model=24, n_layers=3, n_heads=3,
                              d_mlp=40)):
            self.assertEqual(GPT(cfg).n_params(), count_params(cfg))

    def test_same_seed_same_parameters_different_seed_different(self):
        a, b, c = GPT(TINY, seed=1), GPT(TINY, seed=1), GPT(TINY, seed=2)
        for name in a.params:
            self.assertTrue(np.array_equal(a.params[name], b.params[name]), name)
        self.assertFalse(np.array_equal(a.params["tok_emb"], c.params["tok_emb"]))

    def test_default_dtype_is_float32_and_float64_is_available(self):
        self.assertEqual(GPT(TINY).params["head.W"].dtype, np.float32)
        self.assertEqual(GPT(TINY, dtype=np.float64).params["head.W"].dtype, np.float64)
        x, _ = tiny_batch(1)
        self.assertEqual(GPT(TINY).logits(x).dtype, np.float32)

    def test_untrained_loss_is_near_the_uniform_guess(self):
        # A model that knows nothing should guess every character equally,
        # so its loss should sit near log(vocabulary size).
        model = GPT(GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1), seed=0)
        pairs = make_dataset(0).train_pairs[:256]
        tokens = encode_pairs(pairs)
        loss = model.loss(tokens[:, :-1], tokens[:, 1:], answer_mask(SEQ_LEN - 1))
        self.assertAlmostEqual(loss, math.log(VOCAB_SIZE), delta=0.1)

    def test_bad_config_raises(self):
        with self.assertRaises(ValueError):
            GPTConfig(d_model=10, n_heads=4)
        with self.assertRaises(ValueError):
            GPTConfig(n_layers=0)


if __name__ == "__main__":
    unittest.main()
