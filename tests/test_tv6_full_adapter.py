"""Mode Full hardware gate and interface tests; no PhoGPT load or download."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from app import full_pipeline, inference_pipeline as pipeline
from src.features.cache import FLOAT_FIELDS
from src.models.boundary_seqxgpt import SeqXGPTBoundary


class FullAdapterTest(unittest.TestCase):
    def test_gpu_probe_requires_cuda_and_free_vram(self):
        smi = types.SimpleNamespace(stdout="24576, 21000\n")
        cuda = types.SimpleNamespace(stdout=json.dumps([[21000 * 2**20, 24576 * 2**20]]))
        with (patch.object(full_pipeline.shutil, "which", return_value="nvidia-smi"),
              patch.object(full_pipeline.subprocess, "run", side_effect=[smi, cuda]) as run):
            self.assertEqual(full_pipeline._gpu_device(), "cuda:0")
            self.assertEqual(run.call_count, 2)
        with (patch.object(full_pipeline.shutil, "which", return_value="nvidia-smi"),
              patch.object(full_pipeline.subprocess, "run", return_value=types.SimpleNamespace(stdout="24576, 19000\n")),
              ):
            self.assertIsNone(full_pipeline._gpu_device())
        with patch.object(full_pipeline.shutil, "which", return_value=None):
            self.assertIsNone(full_pipeline._gpu_device())

    def test_missing_checkpoint_hides_full_before_gpu_probe(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(full_pipeline, "CHECKPOINT_CACHE", Path(directory)),
              patch.object(full_pipeline, "_gpu_device", side_effect=AssertionError("GPU probe should not run")),
              patch.object(full_pipeline.importlib.metadata, "version", return_value="4.47.1"),
              patch.object(full_pipeline.importlib.util, "find_spec", return_value=object())):
            self.assertIsNone(full_pipeline.local_full_resources())

    def test_checkpoint_pair_seed_stats_and_shared_interface(self):
        path = (full_pipeline.CHECKPOINT_CACHE / "models--DLProject05--vi-mixed-ai-weights" / "snapshots"
                / "15a841e0141134efb84090794f3d378b7d827b4e"
                / "seqxgpt_phogpt4b" / "best_model.pt")
        if not path.is_file():
            self.skipTest("SeqXGPT PhoGPT checkpoint is not present")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual((checkpoint["pair"], checkpoint["seed"]), ("phogpt4b", 44))
        self.assertEqual(tuple(t.shape for t in checkpoint["feature_stats"]), ((7,), (7,)))
        boundary = SeqXGPTBoundary(checkpoint["feature_stats"]).eval()
        boundary.load_state_dict(checkpoint["model"], strict=True)

        class Extractor:
            calls = 0

            def extract_batch(self, texts):
                self.calls += 1
                text = texts[0]
                spans = pipeline._prepare_text(text).sentence_char_spans
                feats = {name: torch.full((len(spans),), -2.0 if name.startswith("logp") else 1.0)
                         for name in FLOAT_FIELDS}
                feats["rank_M2"] = torch.arange(1, len(spans) + 1)
                return [dict(feats=feats, offsets=[[start, start + 1] for start, _ in spans],
                             n_tokens_full=len(spans), truncated=False, nonfinite=0)]

        class Doc:
            config = {"val_metrics": {"val_youden_thr": 0.5}}
            calls = 0

            def predict_text(self, text, *, cache_entry, sentence_char_spans, normalize):
                self.calls += 1
                self.assertion = (cache_entry["text_sha1"], len(sentence_char_spans), normalize)
                return 0.8

        extractor, doc = Extractor(), Doc()
        predictor = full_pipeline.FullPredictor(None)
        predictor._models = (extractor, doc, boundary)
        source = full_pipeline.CACHE.parents[1] / "data" / "sample_debug.jsonl"
        text = json.loads(source.read_text(encoding="utf-8").splitlines()[0])["full_text"]
        result = predictor.predict(pipeline._prepare_text(text))
        self.assertEqual((extractor.calls, doc.calls), (1, 1))
        self.assertEqual(len(result.sent_probs), len(pipeline._prepare_text(text).sentences))
        self.assertEqual(result.doc_score, 0.8)


if __name__ == "__main__":
    unittest.main()
