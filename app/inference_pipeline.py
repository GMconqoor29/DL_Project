"""Shared inference interface for the TV6 demo.

``mock_test_only`` is deterministic test data. Fast, Lite and Full require an
explicitly registered predictor; inference errors never switch to the mock.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from src.data.text_utils import ABBREV_PATTERN, normalize_text_basic


MOCK_MODE = "mock_test_only"
REAL_MODES = ("fast", "lite", "full")
MIN_FAST_AVAILABLE_RAM_BYTES = 2 * 2**30


@dataclass(frozen=True)
class PreparedText:
    text: str
    sentences: list[str]
    sentence_char_spans: list[list[int]]


@dataclass(frozen=True)
class ModelPrediction:
    doc_score: float
    sent_probs: list[float]
    b_hat: int
    doc_pred_label: str | None = None
    doc_threshold: float | None = None


@dataclass(frozen=True)
class BoundaryPrediction:
    """TV5 adapter output, aligned with the exact sentences it received."""

    sentences: list[str]
    sent_probs: list[float]


class Predictor(Protocol):
    """Adapter contract for a mode's document and boundary models."""

    def predict(self, prepared: PreparedText) -> ModelPrediction: ...


class PredictionResult(TypedDict):
    doc_score: float
    doc_threshold: float
    doc_pred_label: str
    sent_probs: list[float]
    sentences: list[str]
    b_hat: int


def _classify_document(doc_score: float, threshold: float, b_hat: int, count: int) -> str:
    """Combine the Doc decision with Boundary's transition index."""
    if doc_score < threshold:
        return "Người"
    if b_hat == 0 or b_hat == count:
        return "AI"
    return "Lai"


class MockPredictor:
    """Test-only predictor; never represents a trained model's result."""

    def predict(self, prepared: PreparedText) -> ModelPrediction:
        count = len(prepared.sentences)
        digest = hashlib.sha256(prepared.text.encode("utf-8")).digest()
        boundary = int.from_bytes(digest[:8], "big") % (count + 1)
        probabilities = [0.1 if i < boundary else 0.9 for i in range(count)]
        score = 0.1 if boundary == count else 0.9
        return ModelPrediction(
            doc_score=score,
            sent_probs=probabilities,
            b_hat=boundary,
            doc_pred_label=_classify_document(score, 0.5, boundary, count),
            doc_threshold=0.5,
        )


class FastPredictor:
    """Join TV3 Doc and TV5 Boundary predictions using TV4 step decoding.

    TV5 supplies a trained CPU-capable torch module with
    ``predict_sentences(sentences) -> BoundaryPrediction``.
    """

    def __init__(self, doc_checkpoint: Path, boundary_model: object, phobert_backbone: Path | None = None) -> None:
        import torch

        self.doc_checkpoint = Path(doc_checkpoint)
        self.phobert_backbone = Path(phobert_backbone) if phobert_backbone is not None else None
        if not self.doc_checkpoint.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint PhoBERT Doc: {self.doc_checkpoint}")
        if not isinstance(boundary_model, torch.nn.Module) or not callable(
            getattr(boundary_model, "predict_sentences", None)
        ):
            raise TypeError("TV5 phải cung cấp PhoBERT Boundary torch module với predict_sentences(sentences).")
        self.boundary_model = boundary_model.to("cpu").eval()
        self._doc_model = None
        self._doc_lock = threading.Lock()

    def _get_doc_model(self):
        if self._doc_model is None:
            with self._doc_lock:
                if self._doc_model is None:
                    from src.models.doc_classifier import DocClassifierPredictor

                    if (self.phobert_backbone is None
                            and hasattr(self.boundary_model, "encoder")
                            and hasattr(self.boundary_model, "tokenizer")):
                        from transformers import AutoModel

                        # The TV5 handoff embeds the exact PhoBERT config and
                        # tokenizer. TV3 restores all encoder weights from its
                        # own checkpoint, so no Hub backbone is needed here.
                        encoder = AutoModel.from_config(self.boundary_model.encoder.config)
                        model = DocClassifierPredictor.from_checkpoint(
                            self.doc_checkpoint, device="cpu",
                            backbone_override=encoder,
                            tokenizer_override=self.boundary_model.tokenizer,
                        )
                    elif self.phobert_backbone is not None:
                        from transformers import AutoTokenizer

                        tokenizer = AutoTokenizer.from_pretrained(self.phobert_backbone, local_files_only=True)
                        model = DocClassifierPredictor.from_checkpoint(
                            self.doc_checkpoint, device="cpu",
                            backbone_override=str(self.phobert_backbone), tokenizer_override=tokenizer,
                        )
                    else:
                        model = DocClassifierPredictor.from_checkpoint(self.doc_checkpoint, device="cpu")
                    if model.mode != "phobert":
                        raise ValueError("Mode Fast yêu cầu checkpoint PhoBERT Sliding-Window Doc của TV3.")
                    metrics = model.config.get("val_metrics")
                    threshold = metrics.get("val_youden_thr") if isinstance(metrics, dict) else None
                    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
                        raise ValueError("Checkpoint TV3 thiếu ngưỡng val_youden_thr hợp lệ.")
                    model.model.to("cpu").eval()
                    self._doc_model = model
        return self._doc_model

    def predict(self, prepared: PreparedText) -> ModelPrediction:
        import torch

        from src.models.smoothing import step_decode

        doc_model = self._get_doc_model()
        with torch.inference_mode():
            score = doc_model.predict_text(prepared.text, normalize=False)
            boundary = self.boundary_model.predict_sentences(prepared.sentences)
        if not isinstance(boundary, BoundaryPrediction) or boundary.sentences != prepared.sentences:
            raise ValueError("PhoBERT Boundary phải trả lại đúng danh sách câu đã nhận, cùng thứ tự.")
        if len(boundary.sent_probs) != len(prepared.sentences):
            raise ValueError("PhoBERT Boundary phải trả đúng một xác suất cho mỗi câu.")
        _validate_prediction(ModelPrediction(score, boundary.sent_probs, 0), len(prepared.sentences))
        b_hat = step_decode(boundary.sent_probs)
        threshold = float(doc_model.config["val_metrics"]["val_youden_thr"])
        label = _classify_document(score, threshold, b_hat, len(prepared.sentences))
        return ModelPrediction(score, boundary.sent_probs, b_hat, label, threshold)


_predictors: dict[str, Predictor] = {MOCK_MODE: MockPredictor()}
_fast_registration_error: str | None = None


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_fast_assets() -> tuple[dict[str, Path] | None, Path | None, str]:
    """Check local CPU requirements without downloading or loading a model."""
    missing = [name for name in ("torch", "transformers", "pyvi", "huggingface_hub", "psutil")
               if importlib.util.find_spec(name) is None]
    if missing:
        return None, None, "thiếu Python package: " + ", ".join(missing)

    import psutil
    if psutil.virtual_memory().available < MIN_FAST_AVAILABLE_RAM_BYTES:
        return None, None, "RAM khả dụng dưới 2 GiB cho suy luận CPU"

    from app.lite_pipeline import CHECKPOINT_CACHE, PHOBERT, _complete_snapshot

    try:
        manifest = json.loads((Path(__file__).resolve().parents[1] / "config" / "weights_manifest.json").read_text(encoding="utf-8"))
        repo = manifest["repo_id"].replace("/", "--")
        assets = {}
        for key in ("phobert_doc", "phobert_boundary"):
            item = manifest["artifacts"][key]
            if not item["path"] or not item["revision"]:
                return None, None, f"manifest thiếu đường dẫn checkpoint {key}"
            assets[key] = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
            if not assets[key].is_file():
                return None, None, f"thiếu checkpoint {key}: {assets[key]}"
        phobert = _complete_snapshot(PHOBERT)
        expected = manifest["artifacts"]["phobert_boundary"].get("sha256")
        if expected and _checkpoint_sha256(assets["phobert_boundary"]) != expected:
            return None, None, "SHA-256 không khớp cho checkpoint phobert_boundary"
        return assets, phobert, ""
    except (OSError, KeyError, TypeError, ValueError) as error:
        return None, None, f"manifest hoặc checkpoint Fast không hợp lệ: {error}"


def fast_unavailable_reason() -> str:
    """Explain why Fast cannot currently run on this machine."""
    _, _, reason = _local_fast_assets()
    return reason or _fast_registration_error or "adapter PhoBERT Boundary chưa sẵn sàng"


def _register_local_fast() -> None:
    """Register Fast only when its pinned checkpoints and PhoBERT files exist."""
    global _fast_registration_error
    if "fast" in _predictors:
        return
    assets, phobert, reason = _local_fast_assets()
    _fast_registration_error = reason or None
    if assets is None:
        return
    try:
        from src.models.boundary_phobert import PhoBERTBoundary

        boundary = PhoBERTBoundary.from_checkpoint(assets["phobert_boundary"], device="cpu")
        _predictors["fast"] = FastPredictor(assets["phobert_doc"], boundary, phobert)
    except Exception as error:
        _fast_registration_error = f"không nạp được checkpoint PhoBERT Boundary: {error}"


def _register_local_lite() -> None:
    """Expose Lite only when both checkpoints and all three backbone snapshots exist."""
    if "lite" in _predictors:
        return
    from app.lite_pipeline import LitePredictor, local_lite_resources

    resources = local_lite_resources()
    if resources is not None:
        _predictors["lite"] = LitePredictor(resources)


def _register_local_full() -> None:
    """Expose Full only after local assets and CUDA/VRAM checks pass."""
    if "full" in _predictors:
        return
    from app.full_pipeline import FullPredictor, local_full_resources

    resources = local_full_resources()
    if resources is not None:
        _predictors["full"] = FullPredictor(resources)


def available_modes() -> tuple[str, ...]:
    """Return real modes with registered predictors, in display order."""
    _register_local_lite()
    _register_local_full()
    _register_local_fast()
    return tuple(mode for mode in REAL_MODES if mode in _predictors)


def register_predictor(mode: str, predictor: Predictor) -> None:
    """Register a real Fast, Lite or Full adapter when its weights are ready."""
    if mode not in REAL_MODES:
        raise ValueError(f"Chế độ đăng ký không hợp lệ: {mode!r}.")
    if not callable(getattr(predictor, "predict", None)):
        raise TypeError("Predictor phải có phương thức predict(prepared).")
    _predictors[mode] = predictor


def _split_inference_sentence_spans(text: str) -> list[list[int]]:
    """Split normalized demo text without dropping sentences or changing offsets."""
    spans: list[list[int]] = []
    for paragraph_match in re.finditer(r"[^\n]+", text):
        paragraph = paragraph_match.group()
        start = 0
        for match in re.finditer(r"((?:\.\.\.|[.!?])[\"')\]]*)\s+", paragraph):
            end = match.end(1)
            next_start = match.end()
            prefix = paragraph[start:end]
            if paragraph[match.start(1)] == "." and not paragraph[match.start(1):].startswith("..."):
                if ABBREV_PATTERN.search(prefix) or re.search(r"\b[A-ZĐ]\.$", prefix):
                    continue
            if next_start < len(paragraph):
                next_char = paragraph[next_start]
                if not (next_char.isupper() or next_char.isdigit() or next_char in "\"'-("):
                    continue
            sentence_start = start
            while sentence_start < end and paragraph[sentence_start].isspace():
                sentence_start += 1
            if sentence_start < end:
                spans.append([paragraph_match.start() + sentence_start, paragraph_match.start() + end])
            start = next_start

        end = len(paragraph)
        while end > start and paragraph[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append([paragraph_match.start() + start, paragraph_match.start() + end])
    return spans


def _prepare_text(text: str) -> PreparedText:
    if not isinstance(text, str):
        raise ValueError("Văn bản đầu vào phải là chuỗi ký tự.")
    normalized = normalize_text_basic(text)
    if not normalized:
        raise ValueError("Văn bản đầu vào đang rỗng. Vui lòng nhập văn bản tiếng Việt.")

    spans = _split_inference_sentence_spans(normalized)
    sentences = [normalized[start:end] for start, end in spans]
    if len(sentences) < 3:
        raise ValueError("Văn bản cần có ít nhất 3 câu hoàn chỉnh để phân tích.")
    if len(normalized.split()) < 50:
        raise ValueError("Văn bản cần có ít nhất 50 từ để phân tích.")
    return PreparedText(normalized, sentences, spans)


def _validate_prediction(prediction: ModelPrediction, count: int) -> None:
    if not isinstance(prediction, ModelPrediction):
        raise ValueError("Predictor phải trả về ModelPrediction.")
    score = prediction.doc_score
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("doc_score phải là xác suất hữu hạn trong [0, 1].")
    threshold = prediction.doc_threshold
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                  or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("doc_threshold phải là số hữu hạn trong [0, 1].")
    if not isinstance(prediction.sent_probs, list) or len(prediction.sent_probs) != count:
        raise ValueError("sent_probs phải có đúng một xác suất cho mỗi câu.")
    for probability in prediction.sent_probs:
        if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError("Mỗi giá trị sent_probs phải là xác suất hữu hạn trong [0, 1].")
    if isinstance(prediction.b_hat, bool) or not isinstance(prediction.b_hat, int) or not 0 <= prediction.b_hat <= count:
        raise ValueError("b_hat phải là chỉ số nguyên từ 0 đến số câu N.")
    if prediction.doc_pred_label is not None and prediction.doc_pred_label not in ("Người", "AI", "Lai"):
        raise ValueError("doc_pred_label không hợp lệ.")
    if prediction.doc_pred_label == "Lai" and prediction.b_hat in (0, count):
        raise ValueError("Nhãn Lai yêu cầu điểm chuyển nằm giữa 0 và N.")


def predict(text: str, mode: str) -> PredictionResult:
    """Return document and sentence results; boundary 0=all AI, N=no transition.

    The mock runs only when ``mode='mock_test_only'`` is requested explicitly.
    Unavailable modes and predictor failures are reported to the caller.
    """
    if mode not in (*REAL_MODES, MOCK_MODE):
        raise ValueError(f"Chế độ suy luận không hợp lệ: {mode!r}.")
    prepared = _prepare_text(text)
    if mode == "fast":
        _register_local_fast()
    elif mode == "lite":
        _register_local_lite()
    elif mode == "full":
        _register_local_full()
    predictor = _predictors.get(mode)
    if predictor is None:
        if mode == "fast":
            raise RuntimeError("Chế độ fast chưa có model hoặc checkpoint để suy luận: " + fast_unavailable_reason())
        if mode == "lite":
            from app.lite_pipeline import lite_unavailable_reason

            raise RuntimeError("Chế độ lite chưa có model hoặc checkpoint để suy luận: " + lite_unavailable_reason())
        if mode == "full":
            from app.full_pipeline import full_unavailable_reason

            raise RuntimeError("Chế độ full chưa có model hoặc checkpoint để suy luận: " + full_unavailable_reason())
        raise RuntimeError(f"Chế độ {mode} chưa có model hoặc checkpoint để suy luận.")

    prediction = predictor.predict(prepared)
    count = len(prepared.sentences)
    _validate_prediction(prediction, count)
    label = prediction.doc_pred_label
    threshold = 0.5 if label is None or prediction.doc_threshold is None else float(prediction.doc_threshold)
    if label is None:
        # Custom predictors without a checkpoint threshold use the neutral default.
        label = _classify_document(prediction.doc_score, 0.5, prediction.b_hat, count)
    return {
        "doc_score": float(prediction.doc_score),
        "doc_threshold": threshold,
        "doc_pred_label": label,
        "sent_probs": [float(p) for p in prediction.sent_probs],
        "sentences": prepared.sentences,
        "b_hat": prediction.b_hat,
    }
