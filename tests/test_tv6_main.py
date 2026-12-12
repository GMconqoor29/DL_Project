"""Smoke tests for the Gradio demo's visible contract."""

import unittest

from app import inference_pipeline as pipeline
from app.main import EXAMPLES, MOCK_LABEL, _result_view, analyze, build_demo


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
                self.assertIn({"AI": "Do AI viết", "Lai": "Lai Người–AI", "Người": "Do người viết"}[label], conclusion)

    def test_short_input_has_vietnamese_error(self):
        result = list(analyze("Đây là câu thứ nhất. Đây là câu thứ hai. Đây là câu thứ ba.", MOCK_LABEL, True))[-1]
        self.assertIn("ít nhất 50 từ", result[0])
        self.assertIn("độ tin cậy", result[0])
        self.assertEqual(result[3], [])


if __name__ == "__main__":
    unittest.main()
