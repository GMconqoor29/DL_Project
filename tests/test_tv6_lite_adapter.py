"""Mode Lite adapter tests with a real TV4 checkpoint and one in-memory C2 entry."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from app import inference_pipeline as pipeline
from app import lite_pipeline
from src.data.text_utils import build_text_and_spans, split_sentences
from src.features.cache import FLOAT_FIELDS, validate_entry
from src.models.boundary_seqxgpt import SeqXGPTBoundary, token_features_from_entry
from src.models.smoothing import step_decode


class StubExtractor:
    def __init__(self):
        self.calls = 0

    def extract_batch(self, texts):
        assert torch.is_inference_mode_enabled()
        self.calls += 1
        text = texts[0]
        sentences = split_sentences(text)
        _, spans = build_text_and_spans(sentences)
        count = len(spans)
        feats = {field: torch.full((count,), 1.0 if field not in ("logp_M1", "logp_M2") else -2.0)
                 for field in FLOAT_FIELDS}
        feats["rank_M2"] = torch.arange(1, count + 1)
        return [dict(feats=feats, offsets=[[start, start + 1] for start, _ in spans],
                     n_tokens_full=count, truncated=False, nonfinite=0)]


class StubDoc:
    config = {"val_metrics": {"val_youden_thr": 0.8}}

    def __init__(self):
        self.calls = 0

    def predict_text(self, text, *, cache_entry, sentence_char_spans, normalize):
        assert torch.is_inference_mode_enabled()
        assert not normalize
        assert not validate_entry(cache_entry, text)
        assert len(sentence_char_spans) > 0
        self.calls += 1
        return 0.9


class LiteAdapterTest(unittest.TestCase):
    def test_missing_assets_keep_lite_out_of_gradio(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(lite_pipeline, "CACHE", Path(directory)),
              patch("psutil.virtual_memory", return_value=types.SimpleNamespace(available=16 * 2**30))):
            self.assertIsNone(lite_pipeline.local_lite_resources())

    def test_single_c2_extraction_feeds_doc_and_real_seqxgpt(self):
        path = (lite_pipeline.CACHE / "models--DLProject05--vi-mixed-ai-weights" / "snapshots"
                / "15a841e0141134efb84090794f3d378b7d827b4e"
                / "seqxgpt_lite_qwen05b" / "best_model.pt")
        if not path.is_file():
            self.skipTest("SeqXGPT Lite checkpoint is not present")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual((checkpoint["pair"], checkpoint["seed"]), ("qwen05b", 42))
        boundary = SeqXGPTBoundary(checkpoint["feature_stats"])
        boundary.load_state_dict(checkpoint["model"], strict=True)
        boundary.eval()

        extractor, doc = StubExtractor(), StubDoc()
        predictor = lite_pipeline.LitePredictor(None)
        predictor._models = (extractor, doc, boundary)
        source = lite_pipeline.ROOT / "data" / "sample_debug.jsonl"
        text = json.loads(source.read_text(encoding="utf-8").splitlines()[0])["full_text"]
        prepared = pipeline._prepare_text(text)
        result = predictor.predict(prepared)
        self.assertEqual(extractor.calls, 1)
        self.assertEqual(doc.calls, 1)
        self.assertEqual(len(result.sent_probs), len(prepared.sentences))
        self.assertEqual(result.b_hat, step_decode(result.sent_probs))
        self.assertEqual(result.doc_score, 0.9)

        try:
            pipeline.register_predictor("lite", predictor)
            output = pipeline.predict(text, "lite")
            self.assertEqual(set(output), {"doc_score", "doc_pred_label", "sent_probs", "sentences", "b_hat"})
            self.assertEqual(output["sentences"], prepared.sentences)
            self.assertEqual(len(output["sent_probs"]), len(output["sentences"]))
        finally:
            pipeline._predictors.pop("lite", None)

    def test_feature_columns_match_training_order(self):
        from src.features.cache import TOKEN_FIELDS

        entry = {field: torch.tensor([2], dtype=torch.int32) if field == "rank_M2"
                 else torch.tensor([index + 1], dtype=torch.float16)
                 for index, field in enumerate(TOKEN_FIELDS)}
        features = token_features_from_entry(entry)
        self.assertEqual(features.shape, (1, 7))
        self.assertEqual(features[0, :6].tolist(), [1, 2, 3, 4, 5, 6])
        self.assertAlmostEqual(features[0, 6].item(), torch.log(torch.tensor(2.0)).item())


if __name__ == "__main__":
    unittest.main()
