import itertools
import math
import re
import unittest
from pathlib import Path

import torch

from src.data.validate import load_jsonl
from src.models.boundary_seqxgpt import Example, SeqXGPTBoundary, collate_examples, token_sentence_index
from src.models.smoothing import moving_average, step_decode, threshold_decode


class DecodingTest(unittest.TestCase):
    def test_boundaries(self):
        for probs, expected in (([], 0), ([0, 0, 0], 3), ([1, 1, 1], 0), ([0.1, 0.2, 0.8, 0.9], 2)):
            with self.subTest(probs=probs):
                self.assertEqual(step_decode(probs), expected)
                self.assertEqual(threshold_decode(probs), expected)
        self.assertEqual(step_decode([0.5, 0.5]), 0)

    def test_step_decode_maximizes_joint_score(self):
        for probs in itertools.product((0.1, 0.35, 0.7, 0.95), repeat=4):
            scores = [sum(math.log(1 - p if j < b else p) for j, p in enumerate(probs)) for b in range(5)]
            self.assertAlmostEqual(scores[step_decode(probs)], max(scores))

    def test_moving_average_and_threshold(self):
        probs = [0, 0, 1, 0, 0, 1, 1]
        self.assertEqual(threshold_decode(probs), 2)
        self.assertEqual(threshold_decode(moving_average(probs)), 5)
        self.assertEqual(moving_average([0, 1]), [0.5, 0.5])


class AlignmentTest(unittest.TestCase):
    def test_crossing_and_separator_tokens(self):
        self.assertEqual(token_sentence_index([(2, 7), (4, 6), (5, 7), (9, 10)], [(0, 4), (5, 9)]), [0, 1, 1, 1])

    def test_all_debug_sentence_spans(self):
        rows = load_jsonl(Path(__file__).resolve().parents[1] / "data/sample_debug.jsonl")
        self.assertEqual(len(rows), 20)
        for row in rows:
            with self.subTest(sample_id=row["sample_id"]):
                offsets, expected = [], []
                for j, ((start, end), sentence) in enumerate(zip(row["sentence_char_spans"], row["sentences"])):
                    self.assertEqual(row["full_text"][start:end], sentence)
                    for token in re.finditer(r"\S+", sentence):
                        offsets.append((start + token.start(), start + token.end()))
                        expected.append(j)
                self.assertEqual(token_sentence_index(offsets, row["sentence_char_spans"]), expected)

    def test_batch_padding_and_truncated_tail(self):
        model = SeqXGPTBoundary().eval()
        short = Example("short", torch.ones(2, 7), torch.tensor([0, 1]), torch.ones(3))
        long = Example("long", torch.ones(4, 7), torch.tensor([0, 0, 1, 2]), torch.ones(3))
        with torch.inference_mode():
            _, features, indices, labels = collate_examples([short])
            single, _, _ = model(features, indices, labels.size(1))
            _, features, indices, labels = collate_examples([short, long])
            batch, observed, lengths = model(features, indices, labels.size(1))
        torch.testing.assert_close(single[0, :2], batch[0, :2])
        self.assertEqual(observed.tolist(), [[True, True, False], [True, True, True]])
        self.assertEqual(lengths.tolist(), [2, 3])


if __name__ == "__main__":
    unittest.main()
