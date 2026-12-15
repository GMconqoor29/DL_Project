"""Real Fast smoke test. Run with: python -m unittest tests.test_tv6_fast_real_smoke -v.

This file never substitutes mock predictions for a missing Fast model.
"""

import json
import math
import time
import unittest
from collections import Counter
from pathlib import Path

import psutil

from app import inference_pipeline as pipeline
from app.main import _result_view
from src.models.smoothing import step_decode


DATA = Path(__file__).resolve().parents[1] / "data" / "sample_debug.jsonl"


def _rows():
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


class FastDatasetContractTest(unittest.TestCase):
    def test_debug_dataset_schema_and_coverage(self):
        rows = _rows()
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row["sample_id"] for row in rows}), 20)
        self.assertEqual(Counter(row["doc_type"] for row in rows),
                         {"human": 7, "ai": 5, "mixed_human_ai": 8})
        for row in rows:
            with self.subTest(sample_id=row["sample_id"]):
                self.assertIsInstance(row["full_text"], str)
                self.assertGreaterEqual(len(row["full_text"].split()), 50)
                self.assertGreaterEqual(len(row["sentences"]), 3)
                self.assertEqual(len(row["sentence_labels"]), len(row["sentences"]))
                self.assertEqual(len(row["sentence_char_spans"]), len(row["sentences"]))
                self.assertTrue(0 <= row["boundary_sentence_idx"] <= len(row["sentences"]))
                self.assertTrue(all(row["full_text"][start:end] == sentence
                                    for (start, end), sentence in zip(row["sentence_char_spans"], row["sentences"])))
                self.assertTrue(all(label == int(index >= row["boundary_sentence_idx"])
                                    for index, label in enumerate(row["sentence_labels"])))
                self.assertEqual(row["doc_label"], int(row["doc_type"] != "human"))


class FastRealSmokeTest(unittest.TestCase):
    def test_all_20_real_inferences_and_repeated_prediction(self):
        process = psutil.Process()
        rss_at_start = process.memory_info().rss
        start = time.perf_counter()
        modes = pipeline.available_modes()
        startup_seconds = time.perf_counter() - start
        if "fast" not in modes:
            self.skipTest("Fast is unavailable: pinned checkpoints, dependencies, or sufficient RAM are missing")

        predictor = pipeline._predictors["fast"]
        if not isinstance(predictor, pipeline.FastPredictor):
            self.fail("Registered Fast predictor is not the real FastPredictor adapter")

        started = time.perf_counter()
        doc_model = predictor._get_doc_model()
        doc_load_seconds = time.perf_counter() - started
        rss_before = process.memory_info().rss
        times = []
        rows = _rows()
        self.assertEqual(len(rows), 20)
        first_result = None
        for row in rows:
            with self.subTest(sample_id=row["sample_id"], doc_type=row["doc_type"]):
                started = time.perf_counter()
                result = pipeline.predict(row["full_text"], "fast")
                times.append(time.perf_counter() - started)
                if first_result is None:
                    first_result = result
                self.assertEqual(set(result), {"doc_score", "doc_threshold", "doc_pred_label", "sent_probs", "sentences", "b_hat"})
                count = len(result["sentences"])
                self.assertGreaterEqual(count, 3)
                self.assertEqual(len(result["sent_probs"]), count)
                self.assertTrue(math.isfinite(result["doc_score"]))
                self.assertTrue(0 <= result["doc_score"] <= 1)
                self.assertTrue(math.isfinite(result["doc_threshold"]))
                self.assertTrue(0 <= result["doc_threshold"] <= 1)
                self.assertEqual(result["doc_threshold"], doc_model.config["val_metrics"]["val_youden_thr"])
                self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in result["sent_probs"]))
                self.assertTrue(0 <= result["b_hat"] <= count)
                self.assertEqual(result["b_hat"], step_decode(result["sent_probs"]))
                self.assertIn(result["doc_pred_label"], ("Người", "AI", "Lai"))
                self.assertEqual(result["doc_pred_label"], pipeline._classify_document(
                    result["doc_score"], result["doc_threshold"], result["b_hat"], count))
                prepared = pipeline._prepare_text(row["full_text"])
                self.assertEqual(result["sentences"], prepared.sentences)
                self.assertEqual(len(prepared.sentence_char_spans), count)
                self.assertTrue(all(prepared.text[start:end] == sentence
                                    for (start, end), sentence in zip(prepared.sentence_char_spans, prepared.sentences)))
                _, _, _, highlights, boundary_text = _result_view(result, mock=False)
                self.assertEqual(len(highlights), count)
                expected = (("Không xác định" if result["doc_pred_label"] == "AI" else "Không phát hiện")
                            if result["b_hat"] == count else f"Câu thứ {result['b_hat'] + 1}")
                self.assertIn(expected, boundary_text)

        doc_model = predictor._doc_model
        boundary_model = predictor.boundary_model
        rss_after_20 = process.memory_info().rss
        for _ in range(3):
            pipeline.predict(rows[0]["full_text"], "fast")
            self.assertIs(predictor._doc_model, doc_model)
            self.assertIs(predictor.boundary_model, boundary_model)
        rss_after_repeat = process.memory_info().rss
        print("FAST_REAL_METRICS " + json.dumps({
            "startup_discovery_s": round(startup_seconds, 3),
            "doc_model_load_s": round(doc_load_seconds, 3),
            "inference_count": len(times) + 3,
            "inference_first_s": round(times[0], 3),
            "inference_median_s": round(sorted(times)[len(times) // 2], 3),
            "inference_20_total_s": round(sum(times), 3),
            "rss_at_start_mb": round(rss_at_start / 2**20, 1),
            "rss_before_mb": round(rss_before / 2**20, 1),
            "rss_after_20_mb": round(rss_after_20 / 2**20, 1),
            "rss_after_repeat_mb": round(rss_after_repeat / 2**20, 1),
        }), flush=True)


if __name__ == "__main__":
    unittest.main()
