import unittest

import numpy as np

from tiny_gpt import data


class FormatTests(unittest.TestCase):
    def test_hand_worked_examples(self):
        # 7 + 35 = 42, written as 042, reversed to 240.
        self.assertEqual(data.format_sum(7, 35), "07+35=240")
        # 99 + 99 = 198, written as 198, reversed to 891.
        self.assertEqual(data.format_sum(99, 99), "99+99=891")
        self.assertEqual(data.format_sum(0, 0), "00+00=000")
        # 50 + 50 = 100, written as 100, reversed to 001.
        self.assertEqual(data.format_sum(50, 50), "50+50=001")

    def test_every_example_is_nine_known_characters(self):
        for a in range(0, 100, 7):
            for b in range(0, 100, 11):
                text = data.format_sum(a, b)
                self.assertEqual(len(text), data.SEQ_LEN)
                self.assertTrue(set(text) <= set(data.CHARS))

    def test_parse_answer_round_trip_for_all_pairs(self):
        for a in range(100):
            for b in range(100):
                answer = data.format_sum(a, b)[data.PROMPT_LEN:]
                self.assertEqual(data.parse_answer(answer), a + b)

    def test_bad_operands_and_answers_raise(self):
        with self.assertRaises(ValueError):
            data.format_sum(100, 1)
        with self.assertRaises(ValueError):
            data.format_sum(-1, 1)
        with self.assertRaises(ValueError):
            data.parse_answer("12")
        with self.assertRaises(ValueError):
            data.parse_answer("1+2")

    def test_encode_decode_round_trip(self):
        text = data.format_sum(12, 34)
        ids = data.encode(text)
        self.assertEqual(data.decode(ids), text)
        self.assertEqual(int(ids.max()) < data.VOCAB_SIZE, True)
        self.assertEqual(data.VOCAB_SIZE, 12)


class EncodePairsTests(unittest.TestCase):
    def test_vectorised_encoding_matches_text_encoding(self):
        pairs = np.array([(a, b) for a in range(0, 100, 3) for b in range(0, 100, 5)])
        fast = data.encode_pairs(pairs)
        slow = np.stack([data.encode(data.format_sum(int(a), int(b))) for a, b in pairs])
        self.assertEqual(fast.shape, slow.shape)
        self.assertTrue(np.array_equal(fast, slow))

    def test_answer_mask_marks_only_answer_targets(self):
        mask = data.answer_mask(data.SEQ_LEN - 1)
        row = data.encode(data.format_sum(7, 35))
        targets = row[1:]
        selected = "".join(data.decode([t]) for t, m in zip(targets, mask) if m == 1.0)
        # The selected targets are exactly the three reversed answer digits.
        self.assertEqual(selected, "240")
        self.assertEqual(float(mask.sum()), float(data.ANSWER_LEN))

    def test_answer_mask_rejects_short_length(self):
        with self.assertRaises(ValueError):
            data.answer_mask(3)


class SplitTests(unittest.TestCase):
    def test_no_pair_in_both_splits_in_either_order(self):
        ds = data.make_dataset(seed=3)
        train = {(int(a), int(b)) for a, b in ds.train_pairs}
        held = {(int(a), int(b)) for a, b in ds.heldout_pairs}
        self.assertEqual(train & held, set())
        # Swapping the operands of a held-out pair must not land in train either.
        self.assertEqual({(b, a) for a, b in held} & train, set())

    def test_splits_cover_all_ten_thousand_pairs_once(self):
        ds = data.make_dataset(seed=0)
        allpairs = [(int(a), int(b)) for a, b in np.concatenate([ds.train_pairs, ds.heldout_pairs])]
        self.assertEqual(len(allpairs), 100 * 100)
        self.assertEqual(len(set(allpairs)), 100 * 100)

    def test_heldout_fraction_is_close_to_request(self):
        ds = data.make_dataset(seed=0, heldout_fraction=0.2)
        frac = len(ds.heldout_pairs) / 10000
        self.assertAlmostEqual(frac, 0.2, delta=0.03)

    def test_same_seed_same_split_different_seed_different_split(self):
        a = data.make_dataset(seed=5)
        b = data.make_dataset(seed=5)
        c = data.make_dataset(seed=6)
        self.assertTrue(np.array_equal(a.heldout_pairs, b.heldout_pairs))
        self.assertFalse(np.array_equal(a.heldout_pairs, c.heldout_pairs))

    def test_bad_fraction_raises(self):
        for frac in (0.0, 1.0, -0.2):
            with self.assertRaises(ValueError):
                data.make_dataset(0, frac)


class BatchTests(unittest.TestCase):
    def test_targets_are_inputs_shifted_by_one(self):
        ds = data.make_dataset(0)
        tokens = data.encode_pairs(ds.train_pairs)
        x, y = data.make_batch(tokens, 16, np.random.default_rng(0))
        self.assertEqual(x.shape, (16, data.SEQ_LEN - 1))
        self.assertEqual(y.shape, (16, data.SEQ_LEN - 1))
        self.assertTrue(np.array_equal(x[:, 1:], y[:, :-1]))

    def test_batches_are_seeded(self):
        tokens = data.encode_pairs(data.make_dataset(0).train_pairs)
        x1, _ = data.make_batch(tokens, 8, np.random.default_rng(4))
        x2, _ = data.make_batch(tokens, 8, np.random.default_rng(4))
        x3, _ = data.make_batch(tokens, 8, np.random.default_rng(5))
        self.assertTrue(np.array_equal(x1, x2))
        self.assertFalse(np.array_equal(x1, x3))


if __name__ == "__main__":
    unittest.main()
