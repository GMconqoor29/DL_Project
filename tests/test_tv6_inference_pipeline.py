"""Unit tests for the TV6 inference contract; no model downloads required."""

import unittest
from unittest.mock import patch

from app import inference_pipeline as pipeline


def sample_text(sentence_count: int = 4, words_per_sentence: int = 15) -> str:
    sentence = " ".join(["Đây"] + ["là"] * (words_per_sentence - 2) + ["bài."])
    return " ".join([sentence] * sentence_count)


class InferencePipelineTest(unittest.TestCase):
    def test_vietnamese_special_characters_and_whitespace(self):
        sentence = "Tiếng Việt có dấu, ngoặc (đúng), ký hiệu @ và nhiều khoảng trắng để kiểm tra phân tích văn bản."
        text = "  \n  ".join([sentence.replace(" ", "   ")] * 4)
        result = pipeline.predict(text, pipeline.MOCK_MODE)
        self.assertEqual(len(result["sentences"]), 4)
        self.assertEqual(len(result["sent_probs"]), 4)
        self.assertTrue(all("   " not in item for item in result["sentences"]))

    def test_rejects_nonfinite_probabilities_and_out_of_range_boundary(self):
        for prediction in (
            pipeline.ModelPrediction(float("nan"), [0.5] * 4, 2),
            pipeline.ModelPrediction(float("inf"), [0.5] * 4, 2),
            pipeline.ModelPrediction(0.5, [0.5, 0.5, float("nan"), 0.5], 2),
            pipeline.ModelPrediction(0.5, [0.5, 0.5, float("inf"), 0.5], 2),
            pipeline.ModelPrediction(0.5, [0.5] * 4, -1),
            pipeline.ModelPrediction(0.5, [0.5] * 4, 5),
        ):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                pipeline._validate_prediction(prediction, 4)

    def test_fast_request_does_not_initialize_other_modes(self):
        class FixedPredictor:
            def predict(self, prepared):
                return pipeline.ModelPrediction(0.5, [0.5] * len(prepared.sentences), 0)

        try:
            pipeline.register_predictor("fast", FixedPredictor())
            with (patch.object(pipeline, "_register_local_lite", side_effect=AssertionError("Lite loaded")),
                  patch.object(pipeline, "_register_local_full", side_effect=AssertionError("Full loaded"))):
                pipeline.predict(sample_text(), "fast")
        finally:
            pipeline._predictors.pop("fast", None)

    def test_empty_input(self):
        for value in ("", " \n  "):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "rỗng"):
                pipeline.predict(value, pipeline.MOCK_MODE)

    def test_under_50_words(self):
        with self.assertRaisesRegex(ValueError, "ít nhất 50 từ"):
            pipeline.predict(sample_text(words_per_sentence=12), pipeline.MOCK_MODE)

    def test_under_3_sentences(self):
        with self.assertRaisesRegex(ValueError, "ít nhất 3 câu"):
            pipeline.predict(sample_text(sentence_count=2, words_per_sentence=30), pipeline.MOCK_MODE)

    def test_output_shape_and_reproducibility(self):
        text = sample_text()
        result = pipeline.predict(text, pipeline.MOCK_MODE)
        self.assertEqual(result, pipeline.predict(text, pipeline.MOCK_MODE))
        self.assertEqual(set(result), {"doc_score", "doc_pred_label", "sent_probs", "sentences", "b_hat"})
        self.assertEqual(len(result["sentences"]), 4)
        self.assertEqual(len(result["sent_probs"]), len(result["sentences"]))
        self.assertTrue(0 <= result["doc_score"] <= 1)
        self.assertTrue(all(0 <= p <= 1 for p in result["sent_probs"]))
        self.assertEqual(result["doc_pred_label"], {0: "AI", 4: "Người"}.get(result["b_hat"], "Lai"))

    def test_boundary_convention_for_all_three_cases(self):
        text = sample_text()
        count = 4

        class FixedPredictor:
            def __init__(self, boundary):
                self.boundary = boundary

            def predict(self, prepared):
                self_count = len(prepared.sentences)
                return pipeline.ModelPrediction(
                    0.1 if self.boundary == self_count else 0.9,
                    [0.1 if i < self.boundary else 0.9 for i in range(self_count)],
                    self.boundary,
                )

        try:
            for boundary, label in ((0, "AI"), (2, "Lai"), (count, "Người")):
                with self.subTest(boundary=boundary):
                    pipeline.register_predictor("fast", FixedPredictor(boundary))
                    result = pipeline.predict(text, "fast")
                    self.assertEqual(result["b_hat"], boundary)
                    self.assertEqual(result["doc_pred_label"], label)
                    self.assertEqual(len(result["sent_probs"]), count)
        finally:
            pipeline._predictors.pop("fast", None)

    def test_no_implicit_mock_or_fallback(self):
        text = sample_text()
        with self.assertRaisesRegex(RuntimeError, "chưa có model"):
            pipeline.predict(text, "lite")

        class BrokenPredictor:
            def predict(self, prepared):
                raise RuntimeError("Inference thất bại")

        try:
            pipeline.register_predictor("fast", BrokenPredictor())
            with self.assertRaisesRegex(RuntimeError, "Inference thất bại"):
                pipeline.predict(text, "fast")
        finally:
            pipeline._predictors.pop("fast", None)


if __name__ == "__main__":
    unittest.main()
