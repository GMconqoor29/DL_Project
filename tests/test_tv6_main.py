"""Smoke tests for the Gradio demo's visible contract."""

import unittest
import math

from app import inference_pipeline as pipeline
from app.main import EXAMPLES, MOCK_LABEL, _display_score, _result_view, analyze, build_demo


class WebDemoTest(unittest.TestCase):
    def test_labeled_examples_are_valid_inputs(self):
        for name, text in EXAMPLES.items():
            with self.subTest(name=name):
                result = pipeline.predict(text, pipeline.MOCK_MODE)
                self.assertGreaterEqual(len(text.split()), 50)
                self.assertGreaterEqual(len(result["sentences"]), 3)

    def test_only_available_modes_are_selectable(self):
        demo = build_demo(dev_mode=True)
        try:
            dropdown = next(component for component in demo.config["components"] if component["type"] == "dropdown")
            choices = [value for _, value in dropdown["props"]["choices"]]
            self.assertEqual(choices, [*(name.title() for name in pipeline.available_modes()), MOCK_LABEL])
        finally:
            demo.close()

    def test_pure_and_mixed_boundaries(self):
        sentences = ["Câu một.", "Câu hai.", "Câu ba."]
        for boundary, label, expected in (
            (0, "AI", "Câu thứ 1"),
            (1, "Lai", "Câu thứ 2"),
            (3, "Người", "Không phát hiện"),
        ):
            with self.subTest(boundary=boundary):
                result = {
                    "doc_score": 0.9 if boundary < 3 else 0.1,
                    "doc_threshold": 0.5,
                    "doc_pred_label": label,
                    "sent_probs": [0.1 if index < boundary else 0.9 for index in range(3)],
                    "sentences": sentences,
                    "b_hat": boundary,
                }
                status, score, conclusion, highlights, boundary_text = _result_view(result, mock=True)
                self.assertIn("mô phỏng", status)
                self.assertIn("score-fill", score)
                self.assertIn(expected, boundary_text)
                self.assertEqual(len(highlights), 3)
                self.assertEqual(sum("▶" in text for text, _ in highlights), int(boundary < 3))
                self.assertIn("Dự đoán cấp câu (Boundary)", boundary_text)
                self.assertTrue(all("AI theo Boundary" in text for text, _ in highlights))
                self.assertIn("Kết luận cấp văn bản", conclusion)
                self.assertIn({"AI": "Do AI viết", "Lai": "Lai Người–AI", "Người": "Do người viết"}[label], conclusion)

    def test_doc_ai_with_boundary_at_end_is_not_labeled_mixed(self):
        result = {
            "doc_score": 0.8,
            "doc_threshold": 0.5,
            "doc_pred_label": "AI",
            "sent_probs": [0.1, 0.2, 0.1],
            "sentences": ["Câu một.", "Câu hai.", "Câu ba."],
            "b_hat": 3,
        }
        status, _, conclusion, highlights, boundary_text = _result_view(result, mock=False)
        self.assertIn("Kết luận cấp văn bản", status)
        self.assertIn("Do AI viết", conclusion)
        self.assertNotIn("Lai", conclusion + boundary_text)
        self.assertIn("Không xác định được điểm chuyển sang AI", boundary_text)
        self.assertEqual(sum("▶" in text for text, _ in highlights), 0)
        self.assertEqual([text.split("AI theo Boundary")[0] for text, _ in highlights],
                         ["Câu 1 · 10.0% ", "Câu 2 · 20.0% ", "Câu 3 · 10.0% "])

    def test_doc_human_with_boundary_signal_explains_disagreement(self):
        result = {
            "doc_score": 0.4,
            "doc_threshold": 0.5,
            "doc_pred_label": "Người",
            "sent_probs": [0.9, 0.9, 0.9],
            "sentences": ["Câu một.", "Câu hai.", "Câu ba."],
            "b_hat": 0,
        }
        _, _, conclusion, highlights, boundary_text = _result_view(result, mock=False)
        self.assertIn("Do người viết", conclusion)
        self.assertIn("Boundary đánh dấu khả năng AI từ Câu thứ 1", boundary_text)
        self.assertIn("Doc kết luận cấp văn bản là do người viết", boundary_text)
        self.assertEqual(sum("▶" in text for text, _ in highlights), 1)

    def test_display_score_uses_model_threshold(self):
        self.assertAlmostEqual(_display_score(0.88, 0.9757), 50 * 0.88 / 0.9757)
        threshold = 0.9757
        for score, expected_side in ((math.nextafter(threshold, 0), "below"),
                                     (threshold, "at"),
                                     (math.nextafter(threshold, 1), "above")):
            with self.subTest(score=score):
                displayed = _display_score(score, threshold)
                self.assertTrue(0 <= displayed <= 100)
                if expected_side == "below":
                    self.assertLess(displayed, 50)
                elif expected_side == "at":
                    self.assertEqual(displayed, 50)
                else:
                    self.assertGreater(displayed, 50)

    def test_display_score_edges_and_invalid_values(self):
        for score, threshold, expected in ((0, 0, 50), (1, 0, 100),
                                           (0, 1, 0), (1, 1, 50),
                                           (0, 0.9757, 0), (1, 0.9757, 100)):
            with self.subTest(score=score, threshold=threshold):
                self.assertEqual(_display_score(score, threshold), expected)
        for score, threshold in ((-0.1, 0.5), (1.1, 0.5), (0.5, -0.1),
                                 (0.5, 1.1), (float("nan"), 0.5),
                                 (0.5, float("inf")), (True, 0.5), (0.5, None)):
            with self.subTest(score=score, threshold=threshold), self.assertRaises(ValueError):
                _display_score(score, threshold)

    def test_result_view_keeps_decision_side_after_rounding(self):
        threshold = 0.9757
        for score, label, expected_score, color in (
            (0.88, "Người", "45.1/100", "#35a36e"),
            (math.nextafter(threshold, 0), "Người", "49.9/100", "#35a36e"),
            (threshold, "AI", "50.0/100", "#e24d4b"),
            (math.nextafter(threshold, 1), "Lai", "50.0/100", "#e24d4b"),
        ):
            with self.subTest(score=score, label=label):
                result = {"doc_score": score, "doc_threshold": threshold,
                          "doc_pred_label": label, "sent_probs": [0.2] * 3,
                          "sentences": ["Câu một.", "Câu hai.", "Câu ba."], "b_hat": 1}
                original = result.copy()
                _, bar, conclusion, _, _ = _result_view(result, mock=False)
                self.assertEqual(result, original)
                self.assertIn(expected_score, bar)
                self.assertIn(f"background:{color}", bar)
                self.assertIn(f"doc_score gốc: {score!r}", bar)
                self.assertIn(f"ngưỡng quyết định: {threshold!r}", bar)
                self.assertIn("không phải xác suất văn bản do AI viết hoặc tỷ lệ câu AI", bar)
                self.assertIn({"Người": "Do người viết", "AI": "Do AI viết",
                               "Lai": "Lai Người–AI"}[label], conclusion)

    def test_short_input_has_vietnamese_error(self):
        result = list(analyze("Đây là câu thứ nhất. Đây là câu thứ hai. Đây là câu thứ ba.", MOCK_LABEL, True))[-1]
        self.assertIn("ít nhất 50 từ", result[0])
        self.assertIn("độ tin cậy", result[0])
        self.assertEqual(result[3], [])


if __name__ == "__main__":
    unittest.main()
