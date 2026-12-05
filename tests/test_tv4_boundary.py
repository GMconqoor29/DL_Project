import hashlib
import itertools
import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.data.probes import load_jsonl
from src.models.boundary_seqxgpt import Example, SeqXGPTBoundary, collate_examples, load_examples, token_sentence_index
from src.models.smoothing import moving_average, step_decode, threshold_decode


ROOT = Path(__file__).resolve().parents[1]
DEBUG_DATA = ROOT / "data/sample_debug.jsonl"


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
        rows = load_jsonl(DEBUG_DATA)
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
        model = SeqXGPTBoundary((torch.full((7,), 2.0), torch.ones(7))).eval()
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


class BoundaryCLITest(unittest.TestCase):
    def test_train_checkpoint_and_export_debug_predictions(self):
        rows = load_jsonl(DEBUG_DATA)
        self.assertEqual(len(rows), 20)
        entries = {}
        for row in rows:
            spans = row["sentence_char_spans"]
            n = len(spans)
            logp = torch.full((n,), -1 if row["split"] == "train" else -20, dtype=torch.float16)
            logp[0] = -10000
            entries[row["sample_id"]] = dict(
                text_sha1=hashlib.sha1(row["full_text"].encode("utf-8")).hexdigest(),
                char_offsets=torch.tensor(spans, dtype=torch.int32),
                n_tokens_full=n,
                truncated=False,
                logp_M1=logp,
                logp_M2=logp,
                xent_12=torch.full_like(logp, 200),
                ent_1=torch.ones_like(logp),
                ent_2=torch.ones_like(logp),
                var_1=torch.full_like(logp, 500),
                rank_M2=torch.ones(n, dtype=torch.int32),
            )

        with TemporaryDirectory() as directory:
            out = Path(directory)
            cache, checkpoint = out / "sample_debug.pt", out / "seqxgpt.pt"
            torch.save({"meta": {"contract": "C2-v1", "pair": "fake"}, "samples": entries}, cache)
            with self.assertRaises(FileNotFoundError):
                load_examples(out / "missing.jsonl", cache)
            cli = [sys.executable, "-m", "src.models.boundary_seqxgpt"]
            options = ["--checkpoint", str(checkpoint), "--device", "cpu"]
            env = dict(os.environ, OMP_NUM_THREADS="2")
            subprocess.run([
                *cli, "train", *options, "--train", str(DEBUG_DATA), "--val", str(DEBUG_DATA),
                "--train-cache", str(cache), "--val-cache", str(cache), "--epochs", "1",
            ], cwd=ROOT, env=env, check=True, timeout=60)
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            mean, std = state["feature_stats"]
            train_rows = [row for row in rows if row["split"] == "train"]
            p = len(train_rows) / sum(len(row["sentences"]) for row in train_rows)
            expected_mean = torch.tensor([-1 - 29 * p, -1 - 29 * p, 100, 1, 1, 100, 0])
            expected_std = torch.tensor([29 * math.sqrt(p * (1 - p))] * 2 + [1.0] * 5)
            torch.testing.assert_close(mean, expected_mean)
            torch.testing.assert_close(std, expected_std)

            subprocess.run([
                *cli, "predict", *options, "--data", str(DEBUG_DATA), "--cache", str(cache),
                "--output-dir", str(out),
            ], cwd=ROOT, env=env, check=True, timeout=60)
            _, examples = load_examples(DEBUG_DATA, cache)
            model = SeqXGPTBoundary((mean, std)).eval()
            model.load_state_dict(state["model"])
            _, features, indices, labels = collate_examples(examples[:1])
            with torch.inference_mode():
                logits, _, _ = model(features, indices, labels.size(1))
            raw = load_jsonl(out / "seqxgpt_raw_sample_debug.jsonl")
            torch.testing.assert_close(torch.tensor(raw[0]["sent_probs"]), logits[0].sigmoid())
            for name in ("raw", "step", "moving_avg"):
                predictions = load_jsonl(out / f"seqxgpt_{name}_sample_debug.jsonl")
                for row, pred in zip(rows, predictions, strict=True):
                    self.assertEqual(set(pred), {"sample_id", "doc_score", "sent_probs", "b_hat"})
                    self.assertEqual(pred["sample_id"], row["sample_id"])
                    self.assertIsNone(pred["doc_score"])
                    self.assertEqual(len(pred["sent_probs"]), len(row["sentences"]))
                    self.assertTrue(all(0 <= p <= 1 for p in pred["sent_probs"]))
                    self.assertIn(pred["b_hat"], range(len(row["sentences"]) + 1))


if __name__ == "__main__":
    unittest.main()
