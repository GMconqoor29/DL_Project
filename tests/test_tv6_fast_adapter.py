"""Fast adapter contract tests; TV5 weights and source are not yet available."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from app import inference_pipeline as pipeline


def sample_text():
    sentence = "Đây là một câu tiếng Việt có đủ nhiều từ để kiểm tra việc dự đoán cho từng câu trong bài."
    return " ".join([sentence] * 4)


class FakeDoc:
    mode = "phobert"
    config = {"val_metrics": {"val_youden_thr": 0.8}}

    def __init__(self, score):
        self.score = score
        self.calls = 0
        self.model = torch.nn.Linear(1, 1)

    def predict_text(self, text, normalize):
        assert torch.is_inference_mode_enabled()
        assert not normalize
        assert text
        self.calls += 1
        return self.score


class FakeBoundary(torch.nn.Module):
    def __init__(self, probs, *, mismatch=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.probs = probs
        self.mismatch = mismatch
        self.calls = 0

    def predict_sentences(self, sentences):
        assert torch.is_inference_mode_enabled()
        assert not self.training
        assert self.weight.device.type == "cpu"
        self.calls += 1
        return pipeline.BoundaryPrediction(
            ["Câu không khớp.", *sentences[1:]] if self.mismatch else list(sentences), list(self.probs)
        )


class FastAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.checkpoint = Path(self.temporary.name) / "best_model.pt"
        self.checkpoint.touch()

    def _predictor(self, doc, boundary):
        calls = []

        class Loader:
            @staticmethod
            def from_checkpoint(path, device):
                calls.append((path, device))
                return doc

        module = types.ModuleType("src.models.doc_classifier")
        module.DocClassifierPredictor = Loader
        patcher = patch.dict(sys.modules, {"src.models.doc_classifier": module})
        patcher.start()
        self.addCleanup(patcher.stop)
        return pipeline.FastPredictor(self.checkpoint, boundary), calls

    def test_real_adapter_uses_validation_threshold_step_decode_and_reuses_doc(self):
        doc = FakeDoc(0.9)
        boundary = FakeBoundary([0.1, 0.2, 0.9, 0.9])
        predictor, loads = self._predictor(doc, boundary)
        self.assertNotIn("fast", pipeline.available_modes())
        self.assertFalse(predictor.boundary_model.training)

        prepared = pipeline._prepare_text(sample_text())
        first = predictor.predict(prepared)
        second = predictor.predict(prepared)
        self.assertEqual(first, second)
        self.assertEqual(first.b_hat, 2)
        self.assertEqual(first.doc_pred_label, "Lai")
        self.assertEqual(first.sent_probs, [0.1, 0.2, 0.9, 0.9])
        self.assertEqual(loads, [(self.checkpoint, "cpu")])
        self.assertFalse(doc.model.training)
        self.assertEqual(doc.calls, 2)
        self.assertEqual(boundary.calls, 2)

        try:
            pipeline.register_predictor("fast", predictor)
            result = pipeline.predict(sample_text(), "fast")
            self.assertEqual(result["doc_score"], 0.9)
            self.assertEqual(result["doc_pred_label"], "Lai")
            self.assertEqual(result["b_hat"], 2)
            self.assertEqual(len(result["sentences"]), len(result["sent_probs"]))
            doc.score = 0.79
            self.assertEqual(pipeline.predict(sample_text(), "fast")["doc_pred_label"], "Người")
        finally:
            pipeline._predictors.pop("fast", None)

    def test_rejects_sentence_mismatch_and_invalid_probabilities(self):
        prepared = pipeline._prepare_text(sample_text())
        for boundary in (
            FakeBoundary([0.1, 0.2, 0.9, 0.9], mismatch=True),
            FakeBoundary([0.1, 0.2]),
            FakeBoundary([0.1, float("nan"), 0.9, 0.9]),
        ):
            with self.subTest(probs=boundary.probs, mismatch=boundary.mismatch):
                predictor, _ = self._predictor(FakeDoc(0.9), boundary)
                with self.assertRaises(ValueError):
                    predictor.predict(prepared)

    def test_missing_tv5_or_checkpoint_cannot_enable_fast(self):
        with self.assertRaises(FileNotFoundError):
            pipeline.FastPredictor(self.checkpoint.with_name("missing.pt"), FakeBoundary([0.9] * 4))
        with self.assertRaises(TypeError):
            pipeline.FastPredictor(self.checkpoint, object())
        self.assertNotIn("fast", pipeline.available_modes())

    def test_rejects_doc_checkpoint_without_validation_threshold(self):
        doc = FakeDoc(0.9)
        doc.config = {"val_metrics": {}}
        predictor, _ = self._predictor(doc, FakeBoundary([0.9] * 4))
        with self.assertRaisesRegex(ValueError, "val_youden_thr"):
            predictor.predict(pipeline._prepare_text(sample_text()))


if __name__ == "__main__":
    unittest.main()
