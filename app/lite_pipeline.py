"""CPU Mode Lite: one TV2 Qwen C2 extraction feeds TV3 Hybrid and TV4 SeqXGPT."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "weights" / "hf"
CHECKPOINT_CACHE = Path(os.environ.get("TV6_CHECKPOINT_CACHE", str(CACHE)))
MANIFEST = ROOT / "config" / "weights_manifest.json"
QWEN_OBSERVER = "Qwen/Qwen2.5-0.5B"
QWEN_PERFORMER = "Qwen/Qwen2.5-0.5B-Instruct"
PHOBERT = "vinai/phobert-base-v2"
# Two float32 Qwen models, PhoBERT, and two full-vocabulary logits for 1024 tokens.
MIN_AVAILABLE_RAM_BYTES = 8 * 2**30


def _complete_snapshot(repo_id: str) -> Path | None:
    try:
        repo_cache = CACHE / f"models--{repo_id.replace('/', '--')}"
        revision = (repo_cache / "refs" / "main").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            return None
        snapshot = repo_cache / "snapshots" / revision
    except OSError:
        return None
    if not (snapshot / "config.json").is_file():
        return None
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, KeyError, ValueError, TypeError):
            return None
        if not all((snapshot / shard).is_file() for shard in shards):
            return None
    elif not any((snapshot / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        return None
    if repo_id == PHOBERT:
        if not all((snapshot / name).is_file() for name in ("vocab.txt", "bpe.codes")):
            return None
    elif not (snapshot / "tokenizer.json").is_file():
        return None
    return snapshot


def _phobert_boundary_fallback(manifest: dict) -> Path | None:
    """Reuse PhoBERT config/tokenizer embedded in TV5's pinned checkpoint when VinAI's repo is gated."""
    item = manifest.get("artifacts", {}).get("phobert_boundary")
    if not isinstance(item, dict) or not item.get("path") or not item.get("revision"):
        return None
    repo = manifest["repo_id"].replace("/", "--")
    path = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
    if not path.is_file():
        return None
    expected = item.get("sha256")
    if expected:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            return None
    return path


def load_doc_with_phobert(doc_checkpoint: Path, phobert_asset: Path, device: str):
    """Load TV3 Doc/Hybrid from a local PhoBERT snapshot or TV5's embedded PhoBERT config/tokenizer."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from src.models.doc_classifier import DocClassifierPredictor

    if phobert_asset.is_dir():
        tokenizer = AutoTokenizer.from_pretrained(phobert_asset, local_files_only=True)
        return DocClassifierPredictor.from_checkpoint(
            doc_checkpoint, device=device,
            backbone_override=str(phobert_asset), tokenizer_override=tokenizer,
        )
    saved = torch.load(phobert_asset, map_location="cpu", weights_only=True)
    if saved.get("format") != "tv5-boundary-v1" or not saved.get("tokenizer_files"):
        raise ValueError("Checkpoint phobert_boundary không chứa cấu hình/tokenizer PhoBERT hợp lệ.")
    cfg = dict(saved["encoder_config"])
    model_type = cfg.pop("model_type")
    encoder = AutoModel.from_config(AutoConfig.for_model(model_type, **cfg))
    tokenizer_dir = phobert_asset.parent / "tokenizer"
    if not all((tokenizer_dir / name).is_file() for name in saved["tokenizer_files"]):
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        for name, content in saved["tokenizer_files"].items():
            if Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Tên file tokenizer nhúng không hợp lệ.")
            tmp = tokenizer_dir / (name + ".tmp")
            tmp.write_bytes(content)
            tmp.replace(tokenizer_dir / name)
    del saved
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=False, local_files_only=True)
    return DocClassifierPredictor.from_checkpoint(
        doc_checkpoint, device=device,
        backbone_override=encoder, tokenizer_override=tokenizer,
    )


@dataclass(frozen=True)
class LiteResources:
    doc_checkpoint: Path
    boundary_checkpoint: Path
    phobert: Path
    observer: Path
    performer: Path


def local_lite_resources() -> LiteResources | None:
    """Return complete local assets; never download during Gradio startup."""
    for name in ("torch", "transformers", "pyvi", "sklearn", "huggingface_hub", "accelerate", "psutil"):
        if importlib.util.find_spec(name) is None:
            return None
    try:
        import psutil

        if psutil.virtual_memory().available < MIN_AVAILABLE_RAM_BYTES:
            return None
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        artifacts = manifest["artifacts"]
        doc_info, boundary_info = artifacts["hybrid_lite"], artifacts["seqxgpt_lite"]
        if not doc_info["path"] or not boundary_info["path"]:
            return None
        repo = manifest["repo_id"].replace("/", "--")
        doc = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / doc_info["revision"] / doc_info["path"]
        boundary = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / boundary_info["revision"] / boundary_info["path"]
        if not doc.is_file() or not boundary.is_file():
            return None
        phobert = _complete_snapshot(PHOBERT) or _phobert_boundary_fallback(manifest)
        observer = _complete_snapshot(QWEN_OBSERVER)
        performer = _complete_snapshot(QWEN_PERFORMER)
        if not all((phobert, observer, performer)):
            return None
        return LiteResources(doc, boundary, phobert, observer, performer)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def lite_unavailable_reason() -> str:
    """Describe missing local requirements without trying to download models."""
    missing = []
    for name in ("torch", "transformers", "pyvi", "sklearn", "huggingface_hub", "accelerate", "psutil"):
        if importlib.util.find_spec(name) is None:
            missing.append(f"Python package {name}")
    manifest_obj = None
    try:
        manifest_obj = json.loads(MANIFEST.read_text(encoding="utf-8"))
        repo = manifest_obj["repo_id"].replace("/", "--")
        for key in ("hybrid_lite", "seqxgpt_lite"):
            item = manifest_obj["artifacts"][key]
            path = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
            if not path.is_file():
                missing.append(f"checkpoint {key}")
    except (OSError, KeyError, TypeError, ValueError):
        missing.append("manifest checkpoint Lite")
    if importlib.util.find_spec("huggingface_hub") is not None:
        for repo in (PHOBERT, QWEN_OBSERVER, QWEN_PERFORMER):
            has_asset = _complete_snapshot(repo) is not None or (
                repo == PHOBERT and manifest_obj is not None and _phobert_boundary_fallback(manifest_obj) is not None
            )
            if not has_asset:
                missing.append(f"tài nguyên {repo}")
    if importlib.util.find_spec("psutil") is not None:
        import psutil

        if psutil.virtual_memory().available < MIN_AVAILABLE_RAM_BYTES:
            missing.append("RAM khả dụng dưới 8 GiB cho suy luận CPU")
    return ", ".join(missing) or "tài nguyên model chưa hợp lệ"


class LitePredictor:
    """Load trained models once, then extract one C2 entry per request."""

    def __init__(self, resources: LiteResources) -> None:
        self.resources = resources
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._models = None

    def _get_models(self):
        if self._models is None:
            with self._lock:
                if self._models is None:
                    import torch
                    from transformers import AutoTokenizer

                    from src.features.cache import TOKEN_FIELDS
                    from src.features.extractor import PAIRS, PairConfig, PairExtractor
                    from src.models.boundary_seqxgpt import SeqXGPTBoundary
                    from src.models.doc_classifier import DocClassifierPredictor, STAT_FEATURE_NAMES

                    checkpoint = torch.load(self.resources.boundary_checkpoint, map_location="cpu", weights_only=True)
                    if checkpoint.get("pair") != "qwen05b" or checkpoint.get("seed") != 42:
                        raise ValueError("Checkpoint SeqXGPT Lite không khớp cặp qwen05b/seed 42.")
                    stats = checkpoint.get("feature_stats")
                    if (not isinstance(stats, (tuple, list)) or len(stats) != 2
                            or any(not isinstance(v, torch.Tensor) or v.shape != (len(TOKEN_FIELDS),) or not torch.isfinite(v).all()
                                   for v in stats)
                            or not bool((stats[1] > 0).all())):
                        raise ValueError("Checkpoint SeqXGPT Lite thiếu feature_stats 7 chiều hợp lệ.")
                    boundary = SeqXGPTBoundary(stats).to("cpu")
                    boundary.load_state_dict(checkpoint["model"], strict=True)
                    boundary.eval()

                    doc = load_doc_with_phobert(self.resources.doc_checkpoint, self.resources.phobert, device="cpu")
                    if doc.mode != "hybrid" or doc.cache_pair != "qwen05b" or doc.scaler is None:
                        raise ValueError("Checkpoint Hybrid Lite không khớp cache qwen05b.")
                    metrics = doc.config.get("val_metrics", {})
                    threshold = metrics.get("val_youden_thr")
                    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
                        raise ValueError("Checkpoint Hybrid Lite thiếu ngưỡng validation hợp lệ.")
                    if (doc.scaler.cache_pair != "qwen05b" or tuple(doc.scaler.feature_names) != STAT_FEATURE_NAMES
                            or len(doc.scaler.mean) != len(STAT_FEATURE_NAMES)
                            or len(doc.scaler.std) != len(STAT_FEATURE_NAMES)):
                        raise ValueError("Scaler Hybrid Lite không khớp cặp qwen05b hoặc thứ tự đặc trưng.")

                    pair = PAIRS["qwen05b"]
                    local_pair = PairConfig(
                        name=pair.name, observer=str(self.resources.observer), performer=str(self.resources.performer),
                        trust_remote_code=pair.trust_remote_code, prefix_token=pair.prefix_token,
                    )
                    extractor = PairExtractor(local_pair, dtype="float32", max_length=1024,
                                              devices=("cpu", "cpu"), placement="single")
                    self._models = (extractor, doc, boundary)
        return self._models

    def predict(self, prepared):
        import torch

        from app.inference_pipeline import ModelPrediction, _classify_document, _validate_prediction
        from src.features.cache import make_entry, token_sentence_index, validate_entry
        from src.models.boundary_seqxgpt import token_features_from_entry
        from src.models.smoothing import step_decode

        extractor, doc, boundary = self._get_models()
        # One 1024-token pair extraction at a time prevents concurrent logits OOM and stats races.
        with self._request_lock, torch.inference_mode():
            extracted = extractor.extract_batch([prepared.text])[0]
            if extracted["nonfinite"]:
                raise ValueError("Đặc trưng xác suất chứa logit không hữu hạn.")
            entry = make_entry(prepared.text, extracted["feats"], extracted["offsets"],
                               extracted["n_tokens_full"], extracted["truncated"])
            errors = validate_entry(entry, prepared.text)
            if errors:
                raise ValueError("Đặc trưng xác suất không đúng chuẩn C2: " + "; ".join(errors))

            boundary_device = next(boundary.parameters()).device
            features = token_features_from_entry(entry).unsqueeze(0).to(boundary_device)
            indices = torch.from_numpy(token_sentence_index(entry["char_offsets"], prepared.sentence_char_spans)).long().unsqueeze(0).to(boundary_device)
            logits, _, lengths = boundary(features, indices, len(prepared.sentences))
            observed = int(lengths.item())
            if observed < 1 or observed > len(prepared.sentences):
                raise ValueError("Số câu quan sát được từ đặc trưng không hợp lệ.")
            scores = logits.sigmoid().squeeze(0).tolist()
            sent_probs = scores[:observed] + [scores[observed - 1]] * (len(prepared.sentences) - observed)
            doc_score = doc.predict_text(prepared.text, cache_entry=entry,
                                         sentence_char_spans=prepared.sentence_char_spans, normalize=False)

        _validate_prediction(ModelPrediction(doc_score, sent_probs, 0), len(prepared.sentences))
        b_hat = step_decode(sent_probs)
        threshold = float(doc.config["val_metrics"]["val_youden_thr"])
        label = _classify_document(doc_score, threshold, b_hat, len(prepared.sentences))
        return ModelPrediction(doc_score, sent_probs, b_hat, label, threshold)
