"""Fast adapter contract tests using small deterministic collaborators."""

import sys
import json
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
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
        with patch.object(pipeline, "_local_fast_assets", return_value=(None, None, "checkpoint absent")):
            self.assertNotIn("fast", pipeline.available_modes())
        self.assertFalse(predictor.boundary_model.training)

        prepared = pipeline._prepare_text(sample_text())
        first = predictor.predict(prepared)
        second = predictor.predict(prepared)
        self.assertEqual(first, second)
        self.assertEqual(first.b_hat, 2)
        self.assertEqual(first.doc_pred_label, "Lai")
        self.assertEqual(first.doc_threshold, 0.8)
        self.assertEqual(first.sent_probs, [0.1, 0.2, 0.9, 0.9])
        self.assertEqual(loads, [(self.checkpoint, "cpu")])
        self.assertFalse(doc.model.training)
        self.assertEqual(doc.calls, 2)
        self.assertEqual(boundary.calls, 2)

        try:
            pipeline.register_predictor("fast", predictor)
            result = pipeline.predict(sample_text(), "fast")
            self.assertEqual(result["doc_score"], 0.9)
            self.assertEqual(result["doc_threshold"], 0.8)
            self.assertEqual(result["doc_pred_label"], "Lai")
            self.assertEqual(result["b_hat"], 2)
            self.assertEqual(len(result["sentences"]), len(result["sent_probs"]))
            doc.score = 0.79
            self.assertEqual(pipeline.predict(sample_text(), "fast")["doc_pred_label"], "Người")
        finally:
            pipeline._predictors.pop("fast", None)

    def test_boundary_extremes_and_exact_doc_threshold(self):
        prepared = pipeline._prepare_text(sample_text())
        for score, probabilities, expected_boundary, expected_label in (
            (0.8, [0.9] * 4, 0, "AI"),
            (0.8, [0.1, 0.1, 0.9, 0.9], 2, "Lai"),
            (0.8, [0.1] * 4, 4, "AI"),
            (0.79, [0.9] * 4, 0, "Người"),
        ):
            with self.subTest(score=score, boundary=expected_boundary):
                predictor, _ = self._predictor(FakeDoc(score), FakeBoundary(probabilities))
                result = predictor.predict(prepared)
                self.assertEqual((result.b_hat, result.doc_pred_label),
                                 (expected_boundary, expected_label))
                self.assertEqual(result.sent_probs, probabilities)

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
        with patch.object(pipeline, "_local_fast_assets", return_value=(None, None, "checkpoint absent")):
            self.assertNotIn("fast", pipeline.available_modes())

    def test_registers_pinned_local_fast_assets(self):
        from app import lite_pipeline
        from src.models.boundary_phobert import PhoBERTBoundary

        manifest = json.loads((Path(__file__).resolve().parents[1] / "config" / "weights_manifest.json").read_text(encoding="utf-8"))
        cache = Path(self.temporary.name) / "cache"
        repo = manifest["repo_id"].replace("/", "--")
        assets = {}
        for key in ("phobert_doc", "phobert_boundary"):
            item = manifest["artifacts"][key]
            path = cache / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            assets[key] = path
        backbone = Path(self.temporary.name) / "phobert"
        backbone.mkdir()
        boundary = FakeBoundary([0.9] * 4)
        with (patch.dict(pipeline._predictors, {}, clear=True),
              patch.object(pipeline.importlib.util, "find_spec", return_value=object()),
              patch("psutil.virtual_memory", return_value=SimpleNamespace(available=4 * 2**30)),
              patch.object(lite_pipeline, "CHECKPOINT_CACHE", cache),
              patch.object(lite_pipeline, "_complete_snapshot", return_value=backbone),
              patch.object(PhoBERTBoundary, "from_checkpoint", return_value=boundary) as load,
              patch.object(pipeline, "_checkpoint_sha256", return_value=manifest["artifacts"]["phobert_boundary"]["sha256"]) as verify,
              patch.object(pipeline, "_register_local_lite"),
              patch.object(pipeline, "_register_local_full")):
            self.assertIn("fast", pipeline.available_modes())
            self.assertIsInstance(pipeline._predictors["fast"], pipeline.FastPredictor)
            self.assertEqual(pipeline._predictors["fast"].phobert_backbone, backbone)
            load.assert_called_once_with(assets["phobert_boundary"], device="cpu")
            verify.assert_called_once_with(assets["phobert_boundary"])

    def test_missing_dependency_keeps_fast_unavailable_with_reason(self):
        with (patch.dict(pipeline._predictors, {}, clear=True),
              patch.object(pipeline.importlib.util, "find_spec", side_effect=lambda name: None if name == "pyvi" else object()),
              patch.object(pipeline, "_register_local_lite"),
              patch.object(pipeline, "_register_local_full")):
            self.assertNotIn("fast", pipeline.available_modes())
            with self.assertRaisesRegex(RuntimeError, "Python package: pyvi"):
                pipeline.predict(sample_text(), "fast")

    def test_missing_weights_keeps_fast_unavailable_without_mock(self):
        from app import lite_pipeline

        with (patch.dict(pipeline._predictors, {}, clear=True),
              patch.object(pipeline.importlib.util, "find_spec", return_value=object()),
              patch("psutil.virtual_memory", return_value=SimpleNamespace(available=4 * 2**30)),
              patch.object(lite_pipeline, "CHECKPOINT_CACHE", Path(self.temporary.name) / "missing"),
              patch.object(pipeline, "_register_local_lite"),
              patch.object(pipeline, "_register_local_full")):
            self.assertNotIn("fast", pipeline.available_modes())
            with self.assertRaisesRegex(RuntimeError, "thiếu checkpoint phobert_doc"):
                pipeline.predict(sample_text(), "fast")

    def test_insufficient_ram_keeps_fast_unavailable(self):
        with (patch.dict(pipeline._predictors, {}, clear=True),
              patch.object(pipeline.importlib.util, "find_spec", return_value=object()),
              patch("psutil.virtual_memory", return_value=SimpleNamespace(available=1 * 2**30)),
              patch.object(pipeline, "_register_local_lite"),
              patch.object(pipeline, "_register_local_full")):
            self.assertNotIn("fast", pipeline.available_modes())
            with self.assertRaisesRegex(RuntimeError, "RAM khả dụng dưới 2 GiB"):
                pipeline.predict(sample_text(), "fast")

    def test_bad_boundary_digest_is_not_registered(self):
        from app import lite_pipeline

        manifest = json.loads((Path(__file__).resolve().parents[1] / "config" / "weights_manifest.json").read_text(encoding="utf-8"))
        cache = Path(self.temporary.name) / "cache"
        repo = manifest["repo_id"].replace("/", "--")
        for key in ("phobert_doc", "phobert_boundary"):
            item = manifest["artifacts"][key]
            path = cache / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with (patch.dict(pipeline._predictors, {}, clear=True),
              patch.object(pipeline.importlib.util, "find_spec", return_value=object()),
              patch("psutil.virtual_memory", return_value=SimpleNamespace(available=4 * 2**30)),
              patch.object(lite_pipeline, "CHECKPOINT_CACHE", cache),
              patch.object(lite_pipeline, "_complete_snapshot", return_value=cache),
              patch.object(pipeline, "_register_local_lite"),
              patch.object(pipeline, "_register_local_full")):
            self.assertNotIn("fast", pipeline.available_modes())
            with self.assertRaisesRegex(RuntimeError, "SHA-256 không khớp"):
                pipeline.predict(sample_text(), "fast")

    def test_rejects_doc_checkpoint_without_validation_threshold(self):
        doc = FakeDoc(0.9)
        doc.config = {"val_metrics": {}}
        predictor, _ = self._predictor(doc, FakeBoundary([0.9] * 4))
        with self.assertRaisesRegex(ValueError, "val_youden_thr"):
            predictor.predict(pipeline._prepare_text(sample_text()))


if __name__ == "__main__":
    unittest.main()
