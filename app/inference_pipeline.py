"""Shared inference interface for the TV6 demo.

``mock_test_only`` is deterministic test data. Fast, Lite and Full require an
explicitly registered predictor; inference errors never switch to the mock.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from src.data.text_utils import build_text_and_spans, normalize_text_basic, split_sentences


MOCK_MODE = "mock_test_only"
REAL_MODES = ("fast", "lite", "full")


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
    doc_pred_label: str
    sent_probs: list[float]
    sentences: list[str]
    b_hat: int


class MockPredictor:
    """Test-only predictor; never represents a trained model's result."""

    def predict(self, prepared: PreparedText) -> ModelPrediction:
        count = len(prepared.sentences)
        digest = hashlib.sha256(prepared.text.encode("utf-8")).digest()
        boundary = int.from_bytes(digest[:8], "big") % (count + 1)
        probabilities = [0.1 if i < boundary else 0.9 for i in range(count)]
        return ModelPrediction(
            doc_score=0.1 if boundary == count else 0.9,
            sent_probs=probabilities,
            b_hat=boundary,
        )


class FastPredictor:
    """Join TV3 Doc and TV5 Boundary predictions using TV4 step decoding.

    TV5 must supply a trained CPU-capable torch module with
    ``predict_sentences(sentences) -> BoundaryPrediction``. This adapter cannot
    instantiate TV5 until its source and checkpoint have been handed over.
    """

    def __init__(self, doc_checkpoint: Path, boundary_model: object) -> None:
        import torch

        self.doc_checkpoint = Path(doc_checkpoint)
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
        label = "Người" if score < threshold else ("AI" if b_hat == 0 else "Lai")
        return ModelPrediction(score, boundary.sent_probs, b_hat, label)


_predictors: dict[str, Predictor] = {MOCK_MODE: MockPredictor()}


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
    return tuple(mode for mode in REAL_MODES if mode in _predictors)


def register_predictor(mode: str, predictor: Predictor) -> None:
    """Register a real Fast, Lite or Full adapter when its weights are ready."""
    if mode not in REAL_MODES:
        raise ValueError(f"Chế độ đăng ký không hợp lệ: {mode!r}.")
    if not callable(getattr(predictor, "predict", None)):
        raise TypeError("Predictor phải có phương thức predict(prepared).")
    _predictors[mode] = predictor


def _prepare_text(text: str) -> PreparedText:
    if not isinstance(text, str):
        raise ValueError("Văn bản đầu vào phải là chuỗi ký tự.")
    normalized = normalize_text_basic(text)
    if not normalized:
        raise ValueError("Văn bản đầu vào đang rỗng. Vui lòng nhập văn bản tiếng Việt.")

    # split_sentences follows the same sentence cleaning rules as the dataset.
    sentences = split_sentences(normalized)
    if len(sentences) < 3:
        raise ValueError("Văn bản cần có ít nhất 3 câu hoàn chỉnh để phân tích.")
    clean_text, spans = build_text_and_spans(sentences)
    if len(clean_text.split()) < 50:
        raise ValueError("Văn bản cần có ít nhất 50 từ để phân tích.")
    return PreparedText(clean_text, sentences, spans)


def _validate_prediction(prediction: ModelPrediction, count: int) -> None:
    if not isinstance(prediction, ModelPrediction):
        raise ValueError("Predictor phải trả về ModelPrediction.")
    score = prediction.doc_score
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("doc_score phải là xác suất hữu hạn trong [0, 1].")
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


def predict(text: str, mode: str) -> PredictionResult:
    """Return document and sentence results; boundary 0=AI, N=Human.

    The mock runs only when ``mode='mock_test_only'`` is requested explicitly.
    Unavailable modes and predictor failures are reported to the caller.
    """
    if mode not in (*REAL_MODES, MOCK_MODE):
        raise ValueError(f"Chế độ suy luận không hợp lệ: {mode!r}.")
    prepared = _prepare_text(text)
    if mode == "lite":
        _register_local_lite()
    elif mode == "full":
        _register_local_full()
    predictor = _predictors.get(mode)
    if predictor is None:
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
    if prediction.doc_pred_label is not None:
        label = prediction.doc_pred_label
    elif prediction.b_hat == count:
        label = "Người"
    elif prediction.b_hat == 0:
        label = "AI"
    else:
        label = "Lai"
    return {
        "doc_score": float(prediction.doc_score),
        "doc_pred_label": label,
        "sent_probs": [float(p) for p in prediction.sent_probs],
        "sentences": prepared.sentences,
        "b_hat": prediction.b_hat,
    }
