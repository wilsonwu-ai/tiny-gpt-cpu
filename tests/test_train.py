import unittest

import numpy as np

from tiny_gpt.data import (PROMPT_LEN, SEQ_LEN, STOI, VOCAB_SIZE, answer_mask, decode, encode_pairs,
                           format_sum, make_dataset)
from tiny_gpt.model import GPT, GPTConfig
from tiny_gpt.optim import AdamW, clip_grad_norm
from tiny_gpt.train import (TrainConfig, TrainResult, evaluate_loss, exact_match_accuracy,
                            greedy_answers, train)

SMALL = GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=16, n_layers=1, n_heads=2)


class Oracle:
    """A fake model that always writes the right next character."""

    def __init__(self, wrong_last: bool = False):
        self.wrong_last = wrong_last

    def logits(self, idx):
        B, length = idx.shape
        out = np.zeros((B, length, VOCAB_SIZE))
        for i in range(B):
            text = decode(idx[i])
            a, b = int(text[0:2]), int(text[3:5])
            answer = format_sum(a, b)[PROMPT_LEN:]
            nxt = answer[length - PROMPT_LEN]
            if self.wrong_last and length == SEQ_LEN - 1:
                nxt = "0"
            out[i, length - 1, STOI[nxt]] = 10.0
        return out


class AlwaysZero:
    def logits(self, idx):
        out = np.zeros(idx.shape + (VOCAB_SIZE,))
        out[..., STOI["0"]] = 1.0
        return out


class OverfitTests(unittest.TestCase):
    def test_one_small_batch_is_memorised(self):
        pairs = np.array([[7, 35], [58, 64], [99, 1], [12, 12]])
        tokens = encode_pairs(pairs)
        x, y = tokens[:, :-1], tokens[:, 1:]
        mask = answer_mask(SEQ_LEN - 1)
        model = GPT(SMALL, seed=0)
        opt = AdamW(model.params, lr=1e-2, weight_decay=0.0)
        first = model.loss(x, y, mask)
        for _ in range(500):
            loss, grads = model.loss_and_grads(x, y, mask)
            clip_grad_norm(grads, 1.0)
            opt.step(grads)
        final = model.loss(x, y, mask)
        self.assertGreater(first, 2.0)
        self.assertLess(final, 0.15)
        # A low loss should also mean the greedy answers come out right.
        self.assertGreaterEqual(exact_match_accuracy(model, pairs), 0.75)


class TrainLoopTests(unittest.TestCase):
    def test_same_seed_gives_the_same_losses_different_seed_does_not(self):
        data = make_dataset(0)
        tcfg = TrainConfig(steps=6, batch_size=8, seed=3)

        def run(model_seed, train_seed):
            model = GPT(SMALL, seed=model_seed)
            return train(model, data, TrainConfig(steps=6, batch_size=8, seed=train_seed)).losses

        self.assertEqual(run(1, 3), run(1, 3))
        self.assertNotEqual(run(1, 3), run(1, 4))
        self.assertNotEqual(run(1, 3), run(2, 3))
        self.assertEqual(len(run(1, tcfg.seed)), 6)

    def test_training_lowers_held_out_loss(self):
        data = make_dataset(0)
        model = GPT(GPTConfig(vocab_size=VOCAB_SIZE, block_size=SEQ_LEN - 1, d_model=32,
                              n_layers=1, n_heads=2), seed=0)
        probe = data.heldout_pairs[:300]
        before = evaluate_loss(model, probe)
        train(model, data, TrainConfig(steps=80, batch_size=32, lr=1e-2, seed=0))
        after = evaluate_loss(model, probe)
        self.assertLess(after, before - 0.1)

    def test_log_callback_fires_on_schedule(self):
        seen = []
        train(GPT(SMALL, seed=0), make_dataset(0),
              TrainConfig(steps=10, batch_size=4, log_every=5),
              log=lambda step, loss, lr: seen.append(step))
        self.assertEqual(seen, [5, 10])

    def test_result_counts_tokens_and_time_only_for_steps(self):
        result = train(GPT(SMALL, seed=0), make_dataset(0), TrainConfig(steps=4, batch_size=8))
        self.assertEqual(result.steps, 4)
        self.assertEqual(result.tokens_per_step, 8 * (SEQ_LEN - 1))
        self.assertEqual(len(result.losses), 4)
        self.assertGreater(result.step_seconds, 0.0)
        self.assertGreater(result.tokens_per_second, 0.0)

    def test_tokens_per_second_arithmetic(self):
        self.assertEqual(TrainResult(step_seconds=2.0, tokens_per_step=100, steps=10)
                         .tokens_per_second, 500.0)
        self.assertEqual(TrainResult().tokens_per_second, 0.0)

    def test_zero_steps_raises(self):
        with self.assertRaises(ValueError):
            train(GPT(SMALL), make_dataset(0), TrainConfig(steps=0))

    def test_loss_ignores_the_prompt_targets(self):
        model = GPT(SMALL, seed=0)
        tokens = encode_pairs(make_dataset(0).train_pairs[:5])
        x, y = tokens[:, :-1], tokens[:, 1:].copy()
        mask = answer_mask(SEQ_LEN - 1)
        base = model.loss(x, y, mask)
        y[:, : PROMPT_LEN - 1] = (y[:, : PROMPT_LEN - 1] + 1) % VOCAB_SIZE
        self.assertEqual(model.loss(x, y, mask), base)
        y[:, -1] = (y[:, -1] + 1) % VOCAB_SIZE   # an answer target does matter
        self.assertNotEqual(model.loss(x, y, mask), base)


class EvaluationTests(unittest.TestCase):
    def test_oracle_scores_perfectly(self):
        pairs = make_dataset(0).heldout_pairs[:300]
        self.assertEqual(exact_match_accuracy(Oracle(), pairs, batch_size=64), 1.0)

    def test_greedy_answers_returns_the_three_reversed_digits(self):
        pairs = np.array([[7, 35], [99, 99]])
        tokens = encode_pairs(pairs)
        guess = greedy_answers(Oracle(), tokens[:, :PROMPT_LEN])
        self.assertEqual([decode(g) for g in guess], ["240", "891"])

    def test_one_wrong_digit_makes_the_whole_answer_wrong(self):
        pairs = make_dataset(0).heldout_pairs[:400]
        want = float(np.mean(pairs.sum(axis=1) < 100))   # third digit is already '0'
        got = exact_match_accuracy(Oracle(wrong_last=True), pairs)
        self.assertAlmostEqual(got, want, places=12)
        self.assertLess(got, 1.0)

    def test_a_constant_guess_only_solves_zero_plus_zero(self):
        pairs = np.array([[0, 0], [0, 1], [5, 5], [99, 99]])
        self.assertEqual(exact_match_accuracy(AlwaysZero(), pairs), 0.25)

    def test_evaluate_loss_does_not_depend_on_chunking(self):
        model = GPT(SMALL, seed=2, dtype=np.float64)
        pairs = make_dataset(0).heldout_pairs[:50]
        self.assertAlmostEqual(evaluate_loss(model, pairs, batch_size=7),
                               evaluate_loss(model, pairs, batch_size=500), places=10)

    def test_empty_pairs_raise(self):
        empty = np.zeros((0, 2), dtype=np.int64)
        with self.assertRaises(ValueError):
            evaluate_loss(GPT(SMALL), empty)
        with self.assertRaises(ValueError):
            exact_match_accuracy(GPT(SMALL), empty)


if __name__ == "__main__":
    unittest.main()
