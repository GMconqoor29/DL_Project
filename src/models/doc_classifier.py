"""Supervised Document-Level Detectors (TV3 — Issue #7, docs/PROJECT_PLAN.md Mục 5).

Bao gồm đầy đủ 3 nhánh mô hình phân loại cấp độ toàn văn bản (0 = Human, 1 = AI + Mixed):
  1. `phobert`: PhoBERT Sliding-Window (`max_len=256`, `stride=128`, `max_windows=6`) +
     Masked Attention Pooling chuẩn hóa theo số cửa sổ thực tế.
  2. `hybrid`: Hybrid End-to-End `sigma(MLP([LayerNorm(h_doc) || f_stat]))` cập nhật đồng thời
     PhoBERT + MLP từ `vinai/phobert-base-v2` pretrain gốc, dùng đặc trưng thống kê bất biến độ dài
     trích từ cache chuẩn C2-v1 (`phogpt4b` hoặc `qwen05b` cho bản Hybrid Lite).
  3. `ablation-stat`: Nhánh chỉ dùng đặc trưng thống kê `f_stat` (`LogisticRegression` & `LightGBM`).

Chạy từ thư mục gốc repo:
    python -m src.models.doc_classifier train --help
    python -m src.models.doc_classifier predict --help
    python -m src.models.doc_classifier ablation-stat --help
    python -m src.models.doc_classifier upload-weights --help
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import random
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from pyvi import ViTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.data.text_utils import build_text_and_spans, normalize_text_basic, split_sentences

PROJECT_ROOT = Path(__file__).resolve().parents[2]

C2_CONTRACT_VERSION = "C2-v1"
C2_FLOAT_FIELDS = ("logp_M1", "logp_M2", "xent_12", "ent_1", "ent_2", "var_1")
C2_REQUIRED_FIELDS = (
    "text_sha1",
    *C2_FLOAT_FIELDS,
    "rank_M2",
    "char_offsets",
    "n_tokens_full",
    "truncated",
)

# Toàn bộ đặc trưng trong f_stat đều bất biến theo độ dài văn bản (không chứa num_tokens,
# num_sentences, char_len hay tổng chưa chia cho L).
STAT_FEATURE_NAMES: Tuple[str, ...] = (
    "binoculars",
    "fastdetectgpt_norm",
    "sent_logp_m2_mean",
    "sent_logp_m2_std",
    "sent_logp_m2_half_diff",
    "sent_logp_m2_max_drop",
    "sent_logp_m2_max_rise",
    "logp_m2_half_diff",
    "logrank_m2_mean",
    "ent_2_mean",
)

CHECKPOINT_FORMAT = "tv3-doc-v1"
EPS = 1e-6


# ---------------------------------------------------------------------------
# Tiện ích chung (I/O, seed, text & sliding window)
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / path.name
        tmp_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp_file.replace(path)


def atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / path.name
        torch.save(payload, tmp_file)
        # Xác nhận đọc lại an toàn bằng weights_only=True ngay sau khi lưu
        torch.load(tmp_file, map_location="cpu", weights_only=True)
        tmp_file.replace(path)


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def segment_vi_text(text: str, normalize: bool = False) -> str:
    """Chuẩn hóa (khi suy luận văn bản thô) và tách từ tiếng Việt bằng pyvi đồng nhất train/infer."""
    if not text:
        return ""
    if normalize:
        text = normalize_text_basic(text)
    if not text:
        return ""
    return ViTokenizer.tokenize(text)


def chunk_token_ids(
    token_ids: Sequence[int],
    max_len: int = 256,
    stride: int = 128,
    max_windows: int = 6,
    bos_id: int = 0,
    eos_id: int = 2,
) -> List[List[int]]:
    """Chia chuỗi subword ID thành các cửa sổ trượt tối đa `max_len` (gồm BOS/EOS).

    Nếu văn bản dài hơn vùng phủ của `max_windows` cửa sổ (mặc định 254 + 5*128 = 894 subwords),
    giữ `max_windows - 1` cửa sổ đầu và neo cửa sổ cuối vào đúng phần đuôi văn bản để không bao giờ
    mất phần AI cuối bài Mixed.
    """
    if max_len < 3:
        raise ValueError(f"max_len phải >= 3, nhận {max_len}")
    if stride < 1:
        raise ValueError(f"stride phải >= 1, nhận {stride}")
    if max_windows < 1:
        raise ValueError(f"max_windows phải >= 1, nhận {max_windows}")

    content_len = max_len - 2
    n = len(token_ids)
    if n == 0:
        return [[bos_id, eos_id]]
    if n <= content_len:
        return [[bos_id, *token_ids, eos_id]]

    windows: List[List[int]] = []
    start = 0
    while start < n:
        end = min(start + content_len, n)
        windows.append(list(token_ids[start:end]))
        if end >= n:
            break
        start += stride

    if len(windows) > max_windows:
        if max_windows == 1:
            windows = [list(token_ids[-content_len:])]
        else:
            windows = windows[: max_windows - 1] + [list(token_ids[-content_len:])]

    return [[bos_id, *w, eos_id] for w in windows]


def tokenize_to_windows(
    text: str,
    tokenizer: Any,
    max_len: int = 256,
    stride: int = 128,
    max_windows: int = 6,
    normalize: bool = False,
) -> List[List[int]]:
    """Tách từ `pyvi` -> encode toàn bộ không cắt cụt -> chia cửa sổ trượt cho PhoBERT."""
    seg_text = segment_vi_text(text, normalize=normalize)

    # Tạm tắt cảnh báo độ dài vượt model_max_length vì ta chủ động cắt sliding window ngay sau đó.
    hf_logger = logging.getLogger("transformers.tokenization_utils_base")
    prev_level = hf_logger.level
    hf_logger.setLevel(logging.ERROR)
    try:
        encoded = tokenizer(seg_text, add_special_tokens=False, truncation=False)
    finally:
        hf_logger.setLevel(prev_level)

    token_ids = encoded["input_ids"]
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else (tokenizer.cls_token_id or 0)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else (tokenizer.sep_token_id or 2)
    return chunk_token_ids(
        token_ids=token_ids,
        max_len=max_len,
        stride=stride,
        max_windows=max_windows,
        bos_id=int(bos_id),
        eos_id=int(eos_id),
    )


# ---------------------------------------------------------------------------
# Hợp đồng C2-v1: Đọc cache, căn token -> câu và trích f_stat bất biến độ dài
# ---------------------------------------------------------------------------


def load_c2_cache(cache_path: Path) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Đọc và kiểm tra header của cache C2-v1 (tương thích `src/features/cache.py` của TV2)."""
    cache_path = Path(cache_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{cache_path}: cache C2 không hợp lệ (không phải dict)")
    meta = payload.get("meta")
    samples = payload.get("samples")
    if (
        not isinstance(meta, dict)
        or meta.get("contract") != C2_CONTRACT_VERSION
        or not meta.get("pair")
        or not isinstance(samples, dict)
    ):
        raise ValueError(
            f"{cache_path}: yêu cầu cache chuẩn `{C2_CONTRACT_VERSION}` có `meta.pair` và `samples`"
        )
    return str(meta["pair"]), samples


def validate_c2_entry(entry: Mapping[str, Any], full_text: str, sample_id: str) -> None:
    """Kiểm tra tính toàn vẹn một bản ghi cache C2-v1 so với `full_text`."""
    missing = [k for k in C2_REQUIRED_FIELDS if k not in entry]
    if missing:
        raise ValueError(f"Cache sample `{sample_id}` thiếu trường: {missing}")

    expected_sha1 = text_sha1(full_text)
    if entry["text_sha1"] != expected_sha1:
        raise ValueError(
            f"Cache sample `{sample_id}` lệch `text_sha1` (dữ liệu đã thay đổi, cần trích lại cache)"
        )

    offsets = torch.as_tensor(entry["char_offsets"])
    if offsets.ndim != 2 or offsets.shape[1] != 2 or offsets.shape[0] == 0:
        raise ValueError(f"Cache sample `{sample_id}` có `char_offsets` không hợp lệ: {tuple(offsets.shape)}")
    L = int(offsets.shape[0])
    if bool(((offsets[:, 0] < 0) | (offsets[:, 0] > offsets[:, 1]) | (offsets[:, 1] > len(full_text))).any()):
        raise ValueError(f"Cache sample `{sample_id}` có `char_offsets` vượt biên `full_text`")

    for field in C2_FLOAT_FIELDS:
        t = torch.as_tensor(entry[field])
        if tuple(t.shape) != (L,):
            raise ValueError(f"Cache sample `{sample_id}`: `{field}` shape {tuple(t.shape)} != ({L},)")
        if not bool(torch.isfinite(t.float()).all()):
            raise ValueError(f"Cache sample `{sample_id}`: `{field}` chứa NaN/Inf")

    rank = torch.as_tensor(entry["rank_M2"])
    if tuple(rank.shape) != (L,) or bool((rank < 1).any()):
        raise ValueError(f"Cache sample `{sample_id}`: `rank_M2` không hợp lệ")


def token_sentence_index(
    char_offsets: Sequence[Sequence[int]],
    sentence_char_spans: Sequence[Sequence[int]],
) -> List[int]:
    """Ánh xạ mỗi token vào chỉ số câu chứa ký tự đầu tiên của token (khớp quy ước TV2 & TV4)."""
    if not sentence_char_spans:
        raise ValueError("sentence_char_spans không được rỗng")
    ends: List[int] = []
    for start, end in sentence_char_spans:
        if not (0 <= start < end) or (ends and start < ends[-1]):
            raise ValueError(f"sentence_char_spans không hợp lệ (phải tăng dần, không chồng lấn): {sentence_char_spans}")
        ends.append(int(end))
    n_sents = len(ends)
    return [min(bisect_right(ends, int(tok_start)), n_sents - 1) for tok_start, _ in char_offsets]


def extract_doc_stat_features(
    entry: Mapping[str, Any],
    sentence_char_spans: Sequence[Sequence[int]],
) -> Dict[str, float]:
    """Trích vector thống kê mức bài `f_stat` bất biến theo độ dài (TV3 — Issue #7).

    Mọi đại lượng đều là trung bình theo token/câu, độ lệch chuẩn quần thể (`ddof=0`),
    hiệu giữa hai nửa, hoặc biên độ biến thiên giữa 2 câu liền kề — tuyệt đối không phụ thuộc độ dài.
    """
    lp1 = torch.as_tensor(entry["logp_M1"], dtype=torch.float64)
    lp2 = torch.as_tensor(entry["logp_M2"], dtype=torch.float64)
    xent12 = torch.as_tensor(entry["xent_12"], dtype=torch.float64)
    ent1 = torch.as_tensor(entry["ent_1"], dtype=torch.float64)
    ent2 = torch.as_tensor(entry["ent_2"], dtype=torch.float64)
    var1 = torch.as_tensor(entry["var_1"], dtype=torch.float64)
    rank2 = torch.as_tensor(entry["rank_M2"], dtype=torch.float64).clamp_min(1.0)
    offsets = torch.as_tensor(entry["char_offsets"]).tolist()

    L = int(lp2.numel())
    if L == 0:
        raise ValueError("Cache entry có L = 0 token")

    # 1. VietBinoculars gốc: log PPL_M2 / log X-PPL_{M1,M2} (khớp TV2 raw_binoculars)
    log_ppl_m2 = float(-lp2.mean().item())
    log_xppl_12 = float(xent12.mean().clamp_min(EPS).item())
    binoculars = log_ppl_m2 / log_xppl_12

    # 2. Fast-DetectGPT chuẩn hóa độ dài: (1/L) sum(logp_M1 - mu_t) / sqrt((1/L) sum var_1)
    #    với mu_t = -ent_1 (tương đương D / sqrt(L))
    fd_num = float((lp1 + ent1).mean().item())
    fd_den = math.sqrt(max(float(var1.mean().item()), EPS))
    fastdetectgpt_norm = fd_num / fd_den

    # 3-7. Thống kê log_prob (M2) theo câu dùng căn token -> câu
    sent_indices = token_sentence_index(offsets, sentence_char_spans)
    n_sents = len(sentence_char_spans)
    sent_sums = np.zeros(n_sents, dtype=np.float64)
    sent_counts = np.zeros(n_sents, dtype=np.int64)
    lp2_np = lp2.numpy()
    for tok_i, s_idx in enumerate(sent_indices):
        sent_sums[s_idx] += lp2_np[tok_i]
        sent_counts[s_idx] += 1

    valid_mask = sent_counts > 0
    valid_sent_means = sent_sums[valid_mask] / sent_counts[valid_mask]
    m_valid = int(valid_sent_means.size)

    sent_logp_m2_mean = float(valid_sent_means.mean()) if m_valid > 0 else float(lp2_np.mean())
    # Dùng ddof=0 (population std) để bất biến tuyệt đối khi nhân đôi chuỗi câu
    sent_logp_m2_std = float(valid_sent_means.std(ddof=0)) if m_valid > 1 else 0.0

    if m_valid > 1:
        half_s = m_valid // 2
        sent_logp_m2_half_diff = float(valid_sent_means[:half_s].mean() - valid_sent_means[half_s:].mean())
        diffs = valid_sent_means[:-1] - valid_sent_means[1:]  # dương khi log_prob sụt giảm
        sent_logp_m2_max_drop = float(diffs.max())
        sent_logp_m2_max_rise = float((-diffs).max())
    else:
        sent_logp_m2_half_diff = 0.0
        sent_logp_m2_max_drop = 0.0
        sent_logp_m2_max_rise = 0.0

    # 8-10. Các đại lượng trung bình theo token (đồng bộ với TV2 doc_stat_features)
    if L > 1:
        half_t = L // 2
        logp_m2_half_diff = float(lp2[:half_t].mean().item() - lp2[half_t:].mean().item())
    else:
        logp_m2_half_diff = 0.0

    logrank_m2_mean = float(rank2.log().mean().item())
    ent_2_mean = float(ent2.mean().item())

    feats = {
        "binoculars": binoculars,
        "fastdetectgpt_norm": fastdetectgpt_norm,
        "sent_logp_m2_mean": sent_logp_m2_mean,
        "sent_logp_m2_std": sent_logp_m2_std,
        "sent_logp_m2_half_diff": sent_logp_m2_half_diff,
        "sent_logp_m2_max_drop": sent_logp_m2_max_drop,
        "sent_logp_m2_max_rise": sent_logp_m2_max_rise,
        "logp_m2_half_diff": logp_m2_half_diff,
        "logrank_m2_mean": logrank_m2_mean,
        "ent_2_mean": ent_2_mean,
    }
    for k, v in feats.items():
        if not math.isfinite(v):
            raise ValueError(f"Đặc trưng `{k}` không hữu hạn: {v}")
    return feats


def stat_dict_to_vector(feat_dict: Mapping[str, float], feature_names: Sequence[str] = STAT_FEATURE_NAMES) -> np.ndarray:
    return np.asarray([float(feat_dict[name]) for name in feature_names], dtype=np.float32)


@dataclass
class FeatureScaler:
    """StandardScaler thuần NumPy/JSON (không dùng pickle, tương thích `weights_only=True`)."""

    feature_names: List[str]
    mean: List[float]
    std: List[float]
    cache_pair: str

    @classmethod
    def fit(
        cls,
        x_train: np.ndarray,
        cache_pair: str,
        feature_names: Sequence[str] = STAT_FEATURE_NAMES,
    ) -> "FeatureScaler":
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"x_train phải có shape (N, D) với N > 0, nhận {arr.shape}")
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=0)
        std = np.where(std > EPS, std, 1.0)
        return cls(
            feature_names=list(feature_names),
            mean=[float(v) for v in mean],
            std=[float(v) for v in std],
            cache_pair=str(cache_pair),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        return (arr - mean) / std

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": list(self.mean),
            "std": list(self.std),
            "cache_pair": self.cache_pair,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureScaler":
        return cls(
            feature_names=list(data["feature_names"]),
            mean=[float(v) for v in data["mean"]],
            std=[float(v) for v in data["std"]],
            cache_pair=str(data["cache_pair"]),
        )


# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------


@dataclass
class DocSample:
    sample_id: str
    windows: List[List[int]]
    label: Optional[int]
    stat_vec: Optional[np.ndarray]


def load_doc_samples(
    data_path: Path,
    tokenizer: Optional[Any],
    cache_path: Optional[Path] = None,
    max_len: int = 256,
    stride: int = 128,
    max_windows: int = 6,
    require_labels: bool = True,
    tokenize_text: bool = True,
) -> Tuple[Optional[str], List[DocSample]]:
    """Đọc file JSONL C1 (và tùy chọn cache C2-v1), trả về `(cache_pair, samples)`."""
    rows = load_jsonl(data_path)
    if not rows:
        raise ValueError(f"{data_path}: không có mẫu nào")

    cache_pair: Optional[str] = None
    cache_samples: Optional[Dict[str, Dict[str, Any]]] = None
    if cache_path is not None:
        cache_pair, cache_samples = load_c2_cache(cache_path)

    seen_ids = set()
    samples: List[DocSample] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"{data_path}: trùng `sample_id` {sample_id}")
        seen_ids.add(sample_id)

        full_text = row["full_text"]
        label: Optional[int] = None
        if "doc_label" in row and row["doc_label"] is not None:
            label = int(row["doc_label"])
            if label not in (0, 1):
                raise ValueError(f"{data_path}: `doc_label` phải là 0 hoặc 1 ở `{sample_id}`, nhận {label}")
        elif require_labels:
            raise ValueError(f"{data_path}: thiếu `doc_label` ở `{sample_id}`")

        stat_vec: Optional[np.ndarray] = None
        if cache_samples is not None:
            entry = cache_samples.get(sample_id)
            if entry is None:
                raise ValueError(f"{cache_path}: thiếu đặc trưng cho `{sample_id}`")
            validate_c2_entry(entry, full_text, sample_id)
            spans = row.get("sentence_char_spans")
            if not spans:
                sents = split_sentences(full_text) or [full_text]
                _, spans = build_text_and_spans(sents)
            stat_dict = extract_doc_stat_features(entry, spans)
            stat_vec = stat_dict_to_vector(stat_dict)

        windows: List[List[int]] = []
        if tokenize_text:
            if tokenizer is None:
                raise ValueError("Cần `tokenizer` khi `tokenize_text=True`")
            windows = tokenize_to_windows(
                full_text,
                tokenizer=tokenizer,
                max_len=max_len,
                stride=stride,
                max_windows=max_windows,
                normalize=False,
            )

        samples.append(DocSample(sample_id=sample_id, windows=windows, label=label, stat_vec=stat_vec))

    return cache_pair, samples


class DocDataset(Dataset):
    def __init__(self, samples: Sequence[DocSample], scaler: Optional[FeatureScaler] = None) -> None:
        self.samples = list(samples)
        self.scaler = scaler

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        stat = s.stat_vec
        if stat is not None and self.scaler is not None:
            stat = self.scaler.transform(stat)
        return {
            "sample_id": s.sample_id,
            "windows": s.windows,
            "label": s.label,
            "stat_vec": stat,
        }


def make_collate_fn(pad_token_id: int):
    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(batch)
        max_w = max(len(item["windows"]) for item in batch)
        max_l = max(len(w) for item in batch for w in item["windows"])

        input_ids = torch.full((bsz, max_w, max_l), fill_value=pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_w, max_l), dtype=torch.long)
        window_mask = torch.zeros((bsz, max_w), dtype=torch.bool)

        for i, item in enumerate(batch):
            for w_idx, win in enumerate(item["windows"]):
                w_len = len(win)
                input_ids[i, w_idx, :w_len] = torch.tensor(win, dtype=torch.long)
                attention_mask[i, w_idx, :w_len] = 1
                window_mask[i, w_idx] = True

        sample_ids = [item["sample_id"] for item in batch]
        labels = None
        if batch[0]["label"] is not None:
            labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.float32)

        stat_features = None
        if batch[0]["stat_vec"] is not None:
            stat_features = torch.tensor(
                np.stack([item["stat_vec"] for item in batch], axis=0),
                dtype=torch.float32,
            )

        return {
            "sample_ids": sample_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "window_mask": window_mask,
            "labels": labels,
            "stat_features": stat_features,
        }

    return _collate


# ---------------------------------------------------------------------------
# Kiến trúc mô hình: Masked Attention Pooling, PhoBERT Doc, Hybrid End-to-End
# ---------------------------------------------------------------------------


class MaskedWindowAttentionPool(nn.Module):
    """Attention Pooling theo cửa sổ có mask chuẩn hóa (tổng trọng số = 1 trên cửa sổ hợp lệ)."""

    def __init__(self, hidden_size: int, attn_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, window_embs: Tensor, window_mask: Tensor) -> Tuple[Tensor, Tensor]:
        # window_embs: (B, W, H), window_mask: (B, W) bool
        if not bool(window_mask.any(dim=-1).all()):
            raise ValueError("Mỗi văn bản phải có ít nhất 1 cửa sổ hợp lệ")
        raw_logits = self.score(self.dropout(torch.tanh(self.proj(window_embs)))).squeeze(-1)  # (B, W)
        # Softmax trong fp32 với -inf tại cửa sổ pad để loại bỏ tuyệt đối ảnh hưởng từ padding
        masked_logits = raw_logits.float().masked_fill(~window_mask, float("-inf"))
        weights = torch.softmax(masked_logits, dim=-1).to(window_embs.dtype)  # (B, W)
        doc_emb = torch.bmm(weights.unsqueeze(1), window_embs).squeeze(1)  # (B, H)
        return doc_emb, weights


class PhoBERTDocEncoder(nn.Module):
    """Mã hóa tài liệu nhiều cửa sổ bằng PhoBERT + Masked Attention Pooling -> h_doc (768d)."""

    def __init__(
        self,
        backbone: str | nn.Module = "vinai/phobert-base-v2",
        attn_dim: int = 256,
        dropout: float = 0.1,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(backbone, nn.Module):
            self.encoder = backbone
        else:
            self.encoder = AutoModel.from_pretrained(backbone)

        if grad_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        self.hidden_size = int(self.encoder.config.hidden_size)
        self.window_pool = MaskedWindowAttentionPool(
            hidden_size=self.hidden_size,
            attn_dim=attn_dim,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        window_mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        bsz, num_win, seq_len = input_ids.shape
        flat_mask = window_mask.reshape(-1)  # (B*W,)

        # Chỉ đưa các cửa sổ thật (window_mask == True) qua PhoBERT để tiết kiệm VRAM & thời gian
        valid_ids = input_ids.reshape(-1, seq_len)[flat_mask]
        valid_attn = attention_mask.reshape(-1, seq_len)[flat_mask]

        outputs = self.encoder(input_ids=valid_ids, attention_mask=valid_attn)
        hidden = outputs.last_hidden_state  # (N_valid, L, H)

        tok_mask = valid_attn.unsqueeze(-1).to(hidden.dtype)
        win_valid = (hidden * tok_mask).sum(dim=1) / tok_mask.sum(dim=1).clamp_min(1.0)

        win_embs = hidden.new_zeros((bsz * num_win, self.hidden_size))
        win_embs[flat_mask] = win_valid
        win_embs = win_embs.view(bsz, num_win, self.hidden_size)

        return self.window_pool(win_embs, window_mask)


class PhoBERTSlidingWindowClassifier(nn.Module):
    """Mô hình Giai đoạn 1: PhoBERT Sliding-Window Doc-level Classifier."""

    def __init__(
        self,
        backbone: str | nn.Module = "vinai/phobert-base-v2",
        attn_dim: int = 256,
        dropout: float = 0.1,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.doc_encoder = PhoBERTDocEncoder(
            backbone=backbone,
            attn_dim=attn_dim,
            dropout=dropout,
            grad_checkpointing=grad_checkpointing,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.doc_encoder.hidden_size, 1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        window_mask: Tensor,
        stat_features: Optional[Tensor] = None,
    ) -> Tensor:
        h_doc, _ = self.doc_encoder(input_ids, attention_mask, window_mask)
        return self.head(self.dropout(h_doc)).squeeze(-1)


class HybridDocClassifier(nn.Module):
    """Mô hình Giai đoạn 2: Hybrid End-to-End sigma(MLP([LayerNorm(h_doc) || f_stat]))."""

    def __init__(
        self,
        stat_dim: int,
        backbone: str | nn.Module = "vinai/phobert-base-v2",
        attn_dim: int = 256,
        mlp_hidden: int = 256,
        dropout: float = 0.2,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.stat_dim = int(stat_dim)
        self.doc_encoder = PhoBERTDocEncoder(
            backbone=backbone,
            attn_dim=attn_dim,
            dropout=dropout,
            grad_checkpointing=grad_checkpointing,
        )
        self.doc_norm = nn.LayerNorm(self.doc_encoder.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(self.doc_encoder.hidden_size + self.stat_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        window_mask: Tensor,
        stat_features: Optional[Tensor] = None,
    ) -> Tensor:
        if stat_features is None:
            raise ValueError("HybridDocClassifier yêu cầu `stat_features`")
        h_doc, _ = self.doc_encoder(input_ids, attention_mask, window_mask)
        fused = torch.cat([self.doc_norm(h_doc), stat_features.to(h_doc.dtype)], dim=-1)
        return self.mlp(fused).squeeze(-1)


def build_doc_model(
    mode: str,
    backbone: str | nn.Module,
    stat_dim: int = len(STAT_FEATURE_NAMES),
    attn_dim: int = 256,
    mlp_hidden: int = 256,
    dropout: float = 0.1,
    grad_checkpointing: bool = False,
) -> nn.Module:
    if mode == "phobert":
        return PhoBERTSlidingWindowClassifier(
            backbone=backbone,
            attn_dim=attn_dim,
            dropout=dropout,
            grad_checkpointing=grad_checkpointing,
        )
    if mode == "hybrid":
        return HybridDocClassifier(
            stat_dim=stat_dim,
            backbone=backbone,
            attn_dim=attn_dim,
            mlp_hidden=mlp_hidden,
            dropout=dropout,
            grad_checkpointing=grad_checkpointing,
        )
    raise ValueError(f"Chế độ không hợp lệ: `{mode}` (chỉ nhận `phobert` hoặc `hybrid`)")


# ---------------------------------------------------------------------------
# Đánh giá trên Val, Huấn luyện & Xuất dự đoán chuẩn C3
# ---------------------------------------------------------------------------


def compute_val_metrics(y_true: Sequence[int], y_score: Sequence[float], val_loss: float) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        auroc = 0.5
        best_thr = 0.5
    else:
        auroc = float(roc_auc_score(y_t, y_s))
        # Chọn ngưỡng Youden J trên Val (chỉ để báo cáo tham khảo, TV5 tính ngưỡng chính thức)
        order = np.argsort(y_s)[::-1]
        y_sorted = y_t[order]
        s_sorted = y_s[order]
        pos_total = max(int((y_t == 1).sum()), 1)
        neg_total = max(int((y_t == 0).sum()), 1)
        tp = np.cumsum(y_sorted == 1)
        fp = np.cumsum(y_sorted == 0)
        youden = tp / pos_total - fp / neg_total
        best_idx = int(np.argmax(youden))
        best_thr = float(s_sorted[best_idx])

    preds = (y_s >= best_thr).astype(np.int64)
    macro_f1 = float(f1_score(y_t, preds, average="macro", zero_division=0))
    return {
        "val_loss": float(val_loss),
        "val_auroc": float(auroc),
        "val_macro_f1_youden": macro_f1,
        "val_youden_thr": best_thr,
    }


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[List[str], List[float], Dict[str, float]]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    all_ids: List[str] = []
    all_scores: List[float] = []
    all_labels: List[int] = []
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        window_mask = batch["window_mask"].to(device, non_blocking=True)
        stat_features = (
            batch["stat_features"].to(device, non_blocking=True)
            if batch["stat_features"] is not None
            else None
        )
        labels = batch["labels"].to(device, non_blocking=True) if batch["labels"] is not None else None

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(input_ids, attention_mask, window_mask, stat_features=stat_features)
            if labels is not None:
                loss = criterion(logits.float(), labels.float())
                total_loss += float(loss.item()) * len(batch["sample_ids"])
                total_count += len(batch["sample_ids"])

        probs = torch.sigmoid(logits.float()).cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        all_ids.extend(batch["sample_ids"])
        all_scores.extend(float(p) for p in probs)
        if labels is not None:
            all_labels.extend(int(v) for v in batch["labels"].tolist())

    metrics: Dict[str, float] = {}
    if total_count > 0:
        metrics = compute_val_metrics(all_labels, all_scores, total_loss / total_count)
    return all_ids, all_scores, metrics


def write_c3_predictions(
    output_path: Path,
    sample_ids: Sequence[str],
    doc_scores: Sequence[float],
) -> Path:
    """Ghi nguyên tử file dự đoán chuẩn C3 (`preds/<model>_<split>.jsonl`)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / output_path.name
        with tmp_file.open("w", encoding="utf-8") as handle:
            for sid, score in zip(sample_ids, doc_scores):
                val = float(score)
                if not math.isfinite(val):
                    raise ValueError(f"doc_score không hữu hạn cho `{sid}`: {val}")
                record = {
                    "sample_id": str(sid),
                    "doc_score": round(val, 6),
                    "sent_probs": None,
                    "b_hat": None,
                }
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        tmp_file.replace(output_path)
    return output_path


def train_single_seed(
    *,
    mode: str,
    train_samples: Sequence[DocSample],
    val_samples: Sequence[DocSample],
    pad_token_id: int,
    backbone: str | nn.Module,
    backbone_name: str,
    cache_pair: Optional[str],
    scaler: Optional[FeatureScaler],
    seed: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    warmup_ratio: float,
    patience: int,
    max_len: int,
    stride: int,
    max_windows: int,
    attn_dim: int,
    mlp_hidden: int,
    dropout: float,
    grad_checkpointing: bool,
    fp16: bool,
    pos_weight: Optional[float],
    device: torch.device,
    output_dir: Path,
) -> Dict[str, Any]:
    set_seed(seed)

    # Khởi tạo model mới hoàn toàn từ pretrain (Hybrid tuyệt đối không tái dùng PhoBERT đã fine-tune)
    backbone_instance = copy.deepcopy(backbone) if isinstance(backbone, nn.Module) else backbone
    stat_dim = len(scaler.feature_names) if scaler is not None else len(STAT_FEATURE_NAMES)
    model = build_doc_model(
        mode=mode,
        backbone=backbone_instance,
        stat_dim=stat_dim,
        attn_dim=attn_dim,
        mlp_hidden=mlp_hidden,
        dropout=dropout,
        grad_checkpointing=grad_checkpointing,
    ).to(device)

    collate_fn = make_collate_fn(pad_token_id=pad_token_id)
    train_ds = DocDataset(train_samples, scaler=scaler)
    val_ds = DocDataset(val_samples, scaler=scaler)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(batch_size, 4),
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Differential learning rate: backbone thấp hơn pooling & head/MLP
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    backbone_decay, backbone_no_decay, head_decay, head_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = name.startswith("doc_encoder.encoder.")
        is_no_decay = any(nd in name for nd in no_decay)
        if is_backbone and not is_no_decay:
            backbone_decay.append(param)
        elif is_backbone and is_no_decay:
            backbone_no_decay.append(param)
        elif not is_backbone and not is_no_decay:
            head_decay.append(param)
        else:
            head_no_decay.append(param)

    param_groups = [
        {"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    param_groups = [pg for pg in param_groups if pg["params"]]

    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(math.ceil(len(train_loader) / grad_accum), 1)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    pw_tensor = torch.tensor([pos_weight], device=device) if pos_weight is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
    use_amp = bool(fp16 and device.type == "cuda")
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = seed_dir / "best_model.pt"

    best_auroc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics: Dict[str, float] = {}
    history: List[Dict[str, float]] = []
    no_improve = 0

    for epoch_idx in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            window_mask = batch["window_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            stat_features = (
                batch["stat_features"].to(device, non_blocking=True)
                if batch["stat_features"] is not None
                else None
            )

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids, attention_mask, window_mask, stat_features=stat_features)
                raw_loss = criterion(logits.float(), labels.float())
                loss = raw_loss / grad_accum

            grad_scaler.scale(loss).backward()
            running_loss += float(raw_loss.item()) * len(batch["sample_ids"])
            n_seen += len(batch["sample_ids"])

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(n_seen, 1)
        _, _, val_metrics = evaluate_model(model, val_loader, device=device, use_amp=use_amp)
        row_log = {"epoch": epoch_idx, "train_loss": train_loss, **val_metrics}
        history.append(row_log)
        print(
            f"[seed={seed} epoch={epoch_idx}/{epochs}] "
            f"train_loss={train_loss:.5f} val_loss={val_metrics['val_loss']:.5f} "
            f"val_auroc={val_metrics['val_auroc']:.5f} val_f1={val_metrics['val_macro_f1_youden']:.5f}",
            flush=True,
        )

        # Ưu tiên Val AUROC cao hơn; nếu hòa thì ưu tiên Val loss thấp hơn
        improved = (val_metrics["val_auroc"] > best_auroc + 1e-6) or (
            abs(val_metrics["val_auroc"] - best_auroc) <= 1e-6
            and val_metrics["val_loss"] < best_val_loss - 1e-6
        )
        if improved:
            best_auroc = val_metrics["val_auroc"]
            best_val_loss = val_metrics["val_loss"]
            best_epoch = epoch_idx
            best_metrics = dict(val_metrics)
            no_improve = 0

            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            payload = {
                "format": CHECKPOINT_FORMAT,
                "mode": mode,
                "backbone": backbone_name,
                "max_len": int(max_len),
                "stride": int(stride),
                "max_windows": int(max_windows),
                "attn_dim": int(attn_dim),
                "mlp_hidden": int(mlp_hidden),
                "dropout": float(dropout),
                "seed": int(seed),
                "cache_pair": cache_pair,
                "scaler": scaler.to_dict() if scaler is not None else None,
                "best_epoch": int(best_epoch),
                "val_metrics": best_metrics,
                "model_state_dict": cpu_state,
            }
            atomic_torch_save(ckpt_path, payload)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"[seed={seed}] Early stopping tại epoch {epoch_idx} (patience={patience})", flush=True)
                break

    config_meta = {
        "format": CHECKPOINT_FORMAT,
        "mode": mode,
        "backbone": backbone_name,
        "max_len": int(max_len),
        "stride": int(stride),
        "max_windows": int(max_windows),
        "attn_dim": int(attn_dim),
        "mlp_hidden": int(mlp_hidden),
        "dropout": float(dropout),
        "seed": int(seed),
        "cache_pair": cache_pair,
        "best_epoch": int(best_epoch),
    }
    atomic_write_json(seed_dir / "config.json", config_meta)
    atomic_write_json(seed_dir / "metrics_val.json", {"best": best_metrics, "history": history})
    if scaler is not None:
        atomic_write_json(seed_dir / "scaler.json", scaler.to_dict())

    return {
        "seed": seed,
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        **best_metrics,
    }


# ---------------------------------------------------------------------------
# Ablation Stat-Only: Logistic Regression & LightGBM (không phụ thuộc độ dài)
# ---------------------------------------------------------------------------


def run_stat_ablation(
    *,
    train_path: Path,
    train_cache: Path,
    val_path: Path,
    val_cache: Path,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    import lightgbm as lgb

    train_pair, train_samples = load_doc_samples(
        train_path, tokenizer=None, cache_path=train_cache, require_labels=True, tokenize_text=False
    )
    val_pair, val_samples = load_doc_samples(
        val_path, tokenizer=None, cache_path=val_cache, require_labels=True, tokenize_text=False
    )
    if train_pair != val_pair:
        raise ValueError(f"Train cache pair (`{train_pair}`) != Val cache pair (`{val_pair}`)")
    if {s.sample_id for s in train_samples} & {s.sample_id for s in val_samples}:
        if train_path.resolve() != val_path.resolve():
            raise ValueError("Phát hiện trùng sample_id giữa train và val")

    x_train_raw = np.stack([s.stat_vec for s in train_samples], axis=0)
    y_train = np.asarray([int(s.label) for s in train_samples], dtype=np.int64)
    x_val_raw = np.stack([s.stat_vec for s in val_samples], axis=0)
    y_val = np.asarray([int(s.label) for s in val_samples], dtype=np.int64)

    scaler = FeatureScaler.fit(x_train_raw, cache_pair=str(train_pair))
    x_train = scaler.transform(x_train_raw)
    x_val = scaler.transform(x_val_raw)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "scaler.json", scaler.to_dict())

    # 1. Logistic Regression (L2, chọn C trên Val core)
    best_lr_model: Optional[LogisticRegression] = None
    best_lr_c = 1.0
    best_lr_metrics: Dict[str, float] = {"val_auroc": -1.0}
    for c_val in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        clf.fit(x_train, y_train)
        val_probs = clf.predict_proba(x_val)[:, 1]
        val_bce = float(
            -np.mean(
                y_val * np.log(np.clip(val_probs, EPS, 1.0 - EPS))
                + (1 - y_val) * np.log(np.clip(1.0 - val_probs, EPS, 1.0 - EPS))
            )
        )
        m = compute_val_metrics(y_val.tolist(), val_probs.tolist(), val_bce)
        if m["val_auroc"] > best_lr_metrics["val_auroc"]:
            best_lr_model = clf
            best_lr_c = c_val
            best_lr_metrics = m

    assert best_lr_model is not None
    logreg_payload = {
        "format": "tv3-stat-logreg-v1",
        "cache_pair": str(train_pair),
        "C": best_lr_c,
        "seed": int(seed),
        "coef": [float(v) for v in best_lr_model.coef_[0].tolist()],
        "intercept": float(best_lr_model.intercept_[0]),
        "scaler": scaler.to_dict(),
        "val_metrics": best_lr_metrics,
    }
    atomic_write_json(output_dir / "logreg_model.json", logreg_payload)

    # 2. LightGBM (cây nông chống overfit, chọn cấu hình trên Val core)
    min_child = min(20, max(2, len(y_train) // 5))
    best_lgb_model: Optional[lgb.LGBMClassifier] = None
    best_lgb_cfg: Dict[str, Any] = {}
    best_lgb_metrics: Dict[str, float] = {"val_auroc": -1.0}

    for max_depth, num_leaves in ((3, 7), (4, 15)):
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=400,
            learning_rate=0.05,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            verbosity=-1,
        )
        clf.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        val_probs = clf.predict_proba(x_val)[:, 1]
        val_bce = float(
            -np.mean(
                y_val * np.log(np.clip(val_probs, EPS, 1.0 - EPS))
                + (1 - y_val) * np.log(np.clip(1.0 - val_probs, EPS, 1.0 - EPS))
            )
        )
        m = compute_val_metrics(y_val.tolist(), val_probs.tolist(), val_bce)
        if m["val_auroc"] > best_lgb_metrics["val_auroc"]:
            best_lgb_model = clf
            best_lgb_cfg = {
                "max_depth": max_depth,
                "num_leaves": num_leaves,
                "min_child_samples": min_child,
                "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
            }
            best_lgb_metrics = m

    assert best_lgb_model is not None
    lgb_txt_path = output_dir / "lgbm_model.txt"
    best_lgb_model.booster_.save_model(str(lgb_txt_path))
    lgb_meta = {
        "format": "tv3-stat-lgbm-v1",
        "cache_pair": str(train_pair),
        "seed": int(seed),
        "model_file": lgb_txt_path.name,
        "hyperparams": best_lgb_cfg,
        "scaler": scaler.to_dict(),
        "val_metrics": best_lgb_metrics,
    }
    atomic_write_json(output_dir / "lgbm_meta.json", lgb_meta)

    summary = {
        "cache_pair": str(train_pair),
        "feature_names": list(STAT_FEATURE_NAMES),
        "logreg": {"C": best_lr_c, **best_lr_metrics},
        "lightgbm": {**best_lgb_cfg, **best_lgb_metrics},
    }
    atomic_write_json(output_dir / "ablation_val_metrics.json", summary)
    print(
        f"[ablation-stat pair={train_pair}] "
        f"LogReg(C={best_lr_c}) val_auroc={best_lr_metrics['val_auroc']:.5f} | "
        f"LightGBM val_auroc={best_lgb_metrics['val_auroc']:.5f}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Interface suy luận dùng chung (CLI `predict` và TV6 Web Demo `inference_pipeline.py`)
# ---------------------------------------------------------------------------


class DocClassifierPredictor:
    """Wrapper gọn cho TV6 Demo (`Mode Fast` / `Mode Lite` / `Mode Full`)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: Mapping[str, Any],
        device: torch.device,
        scaler: Optional[FeatureScaler] = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.config = dict(config)
        self.device = device
        self.scaler = scaler
        self.mode = str(config["mode"])
        self.cache_pair = config.get("cache_pair")
        self.pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: str | torch.device = "cpu",
        backbone_override: Optional[nn.Module] = None,
        tokenizer_override: Optional[Any] = None,
    ) -> "DocClassifierPredictor":
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{checkpoint_path}: không đúng định dạng checkpoint `{CHECKPOINT_FORMAT}`")

        scaler = FeatureScaler.from_dict(ckpt["scaler"]) if ckpt.get("scaler") else None
        stat_dim = len(scaler.feature_names) if scaler is not None else len(STAT_FEATURE_NAMES)
        backbone = backbone_override if backbone_override is not None else ckpt["backbone"]
        tokenizer = tokenizer_override if tokenizer_override is not None else AutoTokenizer.from_pretrained(ckpt["backbone"])

        model = build_doc_model(
            mode=ckpt["mode"],
            backbone=backbone,
            stat_dim=stat_dim,
            attn_dim=int(ckpt["attn_dim"]),
            mlp_hidden=int(ckpt["mlp_hidden"]),
            dropout=float(ckpt["dropout"]),
            grad_checkpointing=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model=model,
            tokenizer=tokenizer,
            config=ckpt,
            device=torch.device(device),
            scaler=scaler,
        )

    @torch.inference_mode()
    def predict_text(
        self,
        text: str,
        cache_entry: Optional[Mapping[str, Any]] = None,
        sentence_char_spans: Optional[Sequence[Sequence[int]]] = None,
        normalize: bool = True,
    ) -> float:
        """Dự đoán `doc_score` (xác suất AI trong [0, 1]) cho một văn bản đơn lẻ (dùng cho Demo TV6)."""
        norm_text = normalize_text_basic(text) if normalize else text
        windows = tokenize_to_windows(
            norm_text,
            tokenizer=self.tokenizer,
            max_len=int(self.config["max_len"]),
            stride=int(self.config["stride"]),
            max_windows=int(self.config["max_windows"]),
            normalize=False,
        )
        stat_tensor: Optional[Tensor] = None
        if self.mode == "hybrid":
            if cache_entry is None or self.scaler is None:
                raise ValueError("Chế độ `hybrid` yêu cầu `cache_entry` và `scaler`")
            spans = sentence_char_spans
            if not spans:
                sents = split_sentences(norm_text) or [norm_text]
                _, spans = build_text_and_spans(sents)
            stat_dict = extract_doc_stat_features(cache_entry, spans)
            stat_norm = self.scaler.transform(stat_dict_to_vector(stat_dict, self.scaler.feature_names))
            stat_tensor = torch.tensor(stat_norm, dtype=torch.float32, device=self.device).unsqueeze(0)

        max_l = max(len(w) for w in windows)
        input_ids = torch.full((1, len(windows), max_l), self.pad_token_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((1, len(windows), max_l), dtype=torch.long, device=self.device)
        window_mask = torch.ones((1, len(windows)), dtype=torch.bool, device=self.device)
        for w_idx, win in enumerate(windows):
            input_ids[0, w_idx, : len(win)] = torch.tensor(win, dtype=torch.long, device=self.device)
            attention_mask[0, w_idx, : len(win)] = 1

        logit = self.model(input_ids, attention_mask, window_mask, stat_features=stat_tensor)
        return float(torch.sigmoid(logit.float()).item())


def predict_from_checkpoint(
    *,
    checkpoint_path: Path,
    data_path: Path,
    output_dir: Path,
    model_name: str,
    cache_path: Optional[Path] = None,
    batch_size: int = 8,
    device_str: str = "cpu",
    backbone_override: Optional[nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
) -> Path:
    """Xuất file dự đoán chuẩn C3 cho cả checkpoint PyTorch (`.pt`) và Stat-only (`.json`)."""
    checkpoint_path = Path(checkpoint_path)
    out_file = Path(output_dir) / f"{model_name}_{Path(data_path).stem}.jsonl"

    # Nhánh Stat-only (LogReg / LightGBM)
    if checkpoint_path.suffix == ".json":
        meta = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        fmt = meta.get("format")
        if cache_path is None:
            raise ValueError("Dự đoán Stat-only bắt buộc phải truyền `--cache`")
        pair, samples = load_doc_samples(
            data_path, tokenizer=None, cache_path=cache_path, require_labels=False, tokenize_text=False
        )
        if pair != meta["cache_pair"]:
            raise ValueError(f"Checkpoint yêu cầu cache pair `{meta['cache_pair']}`, nhận `{pair}`")
        scaler = FeatureScaler.from_dict(meta["scaler"])
        x_scaled = scaler.transform(np.stack([s.stat_vec for s in samples], axis=0))

        if fmt == "tv3-stat-logreg-v1":
            coef = np.asarray(meta["coef"], dtype=np.float64)
            intercept = float(meta["intercept"])
            logits = x_scaled.astype(np.float64) @ coef + intercept
            scores = (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).tolist()
        elif fmt == "tv3-stat-lgbm-v1":
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(checkpoint_path.parent / meta["model_file"]))
            scores = booster.predict(x_scaled).tolist()
        else:
            raise ValueError(f"Không nhận diện được định dạng model JSON: `{fmt}`")

        return write_c3_predictions(out_file, [s.sample_id for s in samples], scores)

    # Nhánh PyTorch (PhoBERT Sliding-Window Doc / Hybrid End-to-End)
    predictor = DocClassifierPredictor.from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device_str,
        backbone_override=backbone_override,
        tokenizer_override=tokenizer_override,
    )
    if predictor.mode == "hybrid" and cache_path is None:
        raise ValueError("Checkpoint chế độ `hybrid` bắt buộc phải truyền `--cache`")

    pair, samples = load_doc_samples(
        data_path=data_path,
        tokenizer=predictor.tokenizer,
        cache_path=cache_path if predictor.mode == "hybrid" else None,
        max_len=int(predictor.config["max_len"]),
        stride=int(predictor.config["stride"]),
        max_windows=int(predictor.config["max_windows"]),
        require_labels=False,
        tokenize_text=True,
    )
    if predictor.mode == "hybrid" and pair != predictor.cache_pair:
        raise ValueError(f"Checkpoint yêu cầu cache pair `{predictor.cache_pair}`, nhận `{pair}`")

    dataset = DocDataset(samples, scaler=predictor.scaler)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(predictor.pad_token_id),
    )
    sample_ids, scores, _ = evaluate_model(
        predictor.model,
        loader,
        device=predictor.device,
        use_amp=(predictor.device.type == "cuda"),
    )
    return write_c3_predictions(out_file, sample_ids, scores)


# ---------------------------------------------------------------------------
# Upload weights lên Hugging Face Model Repo cho TV6
# ---------------------------------------------------------------------------


def _load_dotenv(env_path: Path) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        loaded[k.strip()] = v.strip().strip('"').strip("'")
    return loaded


def upload_weights_to_hf(
    local_dir: Path,
    path_in_repo: str,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
) -> None:
    from huggingface_hub import HfApi

    env_defaults = _load_dotenv(PROJECT_ROOT / ".env.example")
    env_local = _load_dotenv(PROJECT_ROOT / ".env")
    merged = {**env_defaults, **env_local}

    resolved_repo = repo_id or os.environ.get("HF_MODEL_REPO") or merged.get("HF_MODEL_REPO") or "DLProject05/vi-mixed-ai-weights"
    resolved_token = token or os.environ.get("HF_TOKEN") or merged.get("HF_TOKEN") or None

    api = HfApi(token=resolved_token)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=path_in_repo.strip("/"),
        repo_id=resolved_repo,
        repo_type="model",
        commit_message=commit_message or f"Upload TV3 weights: {path_in_repo}",
    )
    print(f"Đã upload `{local_dir}` -> `https://huggingface.co/{resolved_repo}/tree/main/{path_in_repo.strip('/')}`")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. train
    p_train = sub.add_parser("train", help="Huấn luyện PhoBERT Sliding-Window Doc hoặc Hybrid End-to-End")
    p_train.add_argument("--mode", choices=("phobert", "hybrid"), required=True)
    p_train.add_argument("--train", type=Path, required=True, help="File JSONL tập train")
    p_train.add_argument("--val", type=Path, required=True, help="File JSONL tập val")
    p_train.add_argument("--train-cache", type=Path, default=None, help="Cache C2-v1 tập train (bắt buộc cho hybrid)")
    p_train.add_argument("--val-cache", type=Path, default=None, help="Cache C2-v1 tập val (bắt buộc cho hybrid)")
    p_train.add_argument("--output-dir", type=Path, required=True, help="Thư mục lưu checkpoint và log")
    p_train.add_argument("--backbone", default="vinai/phobert-base-v2")
    p_train.add_argument("--seeds", type=int, nargs="+", default=[42], help="VD: --seeds 42 43 44")
    p_train.add_argument("--epochs", type=int, default=6)
    p_train.add_argument("--patience", type=int, default=2)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--grad-accum", type=int, default=4)
    p_train.add_argument("--backbone-lr", type=float, default=2e-5)
    p_train.add_argument("--head-lr", type=float, default=1e-4)
    p_train.add_argument("--weight-decay", type=float, default=0.01)
    p_train.add_argument("--warmup-ratio", type=float, default=0.1)
    p_train.add_argument("--max-len", type=int, default=256)
    p_train.add_argument("--stride", type=int, default=128)
    p_train.add_argument("--max-windows", type=int, default=6)
    p_train.add_argument("--attn-dim", type=int, default=256)
    p_train.add_argument("--mlp-hidden", type=int, default=256)
    p_train.add_argument("--dropout", type=float, default=0.15)
    p_train.add_argument("--pos-weight", type=float, default=None)
    p_train.add_argument("--fp16", action="store_true", help="Bật AMP fp16 khi chạy trên CUDA")
    p_train.add_argument("--grad-checkpointing", action="store_true", help="Giảm VRAM cho GPU nhỏ")
    p_train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # 2. predict
    p_pred = sub.add_parser("predict", help="Xuất file dự đoán chuẩn C3 (preds/<model>_<split>.jsonl)")
    p_pred.add_argument("--checkpoint", type=Path, required=True, help="File best_model.pt hoặc logreg_model.json / lgbm_meta.json")
    p_pred.add_argument("--data", type=Path, required=True, help="File JSONL cần dự đoán")
    p_pred.add_argument("--cache", type=Path, default=None, help="Cache C2-v1 (bắt buộc cho hybrid/stat)")
    p_pred.add_argument("--output-dir", type=Path, default=Path("preds"))
    p_pred.add_argument("--model-name", required=True, help="Tiền tố tên file C3, VD: phobert_doc, hybrid, hybrid_lite")
    p_pred.add_argument("--batch-size", type=int, default=8)
    p_pred.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # 3. ablation-stat
    p_abl = sub.add_parser("ablation-stat", help="Chạy Ablation chỉ dùng nhánh thống kê f_stat (LogReg & LightGBM)")
    p_abl.add_argument("--train", type=Path, required=True)
    p_abl.add_argument("--train-cache", type=Path, required=True)
    p_abl.add_argument("--val", type=Path, required=True)
    p_abl.add_argument("--val-cache", type=Path, required=True)
    p_abl.add_argument("--output-dir", type=Path, required=True)
    p_abl.add_argument("--seed", type=int, default=42)

    # 4. upload-weights
    p_up = sub.add_parser("upload-weights", help="Đẩy checkpoint tốt nhất + scaler lên HF Model Repo")
    p_up.add_argument("--local-dir", type=Path, required=True)
    p_up.add_argument("--path-in-repo", required=True, help="VD: phobert_doc hoặc hybrid_phogpt4b")
    p_up.add_argument("--repo-id", default=None)
    p_up.add_argument("--token", default=None)
    p_up.add_argument("--commit-message", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ablation-stat":
        run_stat_ablation(
            train_path=args.train,
            train_cache=args.train_cache,
            val_path=args.val,
            val_cache=args.val_cache,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        return

    if args.command == "upload-weights":
        upload_weights_to_hf(
            local_dir=args.local_dir,
            path_in_repo=args.path_in_repo,
            repo_id=args.repo_id,
            token=args.token,
            commit_message=args.commit_message,
        )
        return

    if args.command == "predict":
        out_path = predict_from_checkpoint(
            checkpoint_path=args.checkpoint,
            data_path=args.data,
            output_dir=args.output_dir,
            model_name=args.model_name,
            cache_path=args.cache,
            batch_size=args.batch_size,
            device_str=args.device,
        )
        print(f"Đã xuất dự đoán C3 -> {out_path}", flush=True)
        return

    # command == "train"
    if args.mode == "hybrid" and (args.train_cache is None or args.val_cache is None):
        parser.error("Chế độ `hybrid` bắt buộc phải truyền `--train-cache` và `--val-cache`")
    if args.batch_size < 1 or args.grad_accum < 1 or args.epochs < 1:
        parser.error("batch-size, grad-accum và epochs phải >= 1")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)

    train_pair, train_samples = load_doc_samples(
        data_path=args.train,
        tokenizer=tokenizer,
        cache_path=args.train_cache if args.mode == "hybrid" else None,
        max_len=args.max_len,
        stride=args.stride,
        max_windows=args.max_windows,
        require_labels=True,
        tokenize_text=True,
    )
    val_pair, val_samples = load_doc_samples(
        data_path=args.val,
        tokenizer=tokenizer,
        cache_path=args.val_cache if args.mode == "hybrid" else None,
        max_len=args.max_len,
        stride=args.stride,
        max_windows=args.max_windows,
        require_labels=True,
        tokenize_text=True,
    )

    if args.mode == "hybrid" and train_pair != val_pair:
        parser.error(f"Train cache pair (`{train_pair}`) != Val cache pair (`{val_pair}`)")
    if args.train.resolve() != args.val.resolve():
        overlap = {s.sample_id for s in train_samples} & {s.sample_id for s in val_samples}
        if overlap:
            parser.error(f"Trùng sample_id giữa train và val: {len(overlap)} mẫu")

    avg_win = float(np.mean([len(s.windows) for s in train_samples]))
    print(
        f"[TV3 train] mode={args.mode} backbone={args.backbone} "
        f"train={len(train_samples)} (avg_windows={avg_win:.2f}) val={len(val_samples)} "
        f"seeds={args.seeds} device={args.device}",
        flush=True,
    )

    scaler: Optional[FeatureScaler] = None
    if args.mode == "hybrid":
        x_train_raw = np.stack([s.stat_vec for s in train_samples], axis=0)
        scaler = FeatureScaler.fit(x_train_raw, cache_pair=str(train_pair))

    device = torch.device(args.device)
    seed_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        res = train_single_seed(
            mode=args.mode,
            train_samples=train_samples,
            val_samples=val_samples,
            pad_token_id=pad_token_id,
            backbone=args.backbone,
            backbone_name=args.backbone,
            cache_pair=train_pair if args.mode == "hybrid" else None,
            scaler=scaler,
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            patience=args.patience,
            max_len=args.max_len,
            stride=args.stride,
            max_windows=args.max_windows,
            attn_dim=args.attn_dim,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            grad_checkpointing=args.grad_checkpointing,
            fp16=args.fp16,
            pos_weight=args.pos_weight,
            device=device,
            output_dir=args.output_dir,
        )
        seed_results.append(res)

    aurocs = [r["val_auroc"] for r in seed_results]
    f1s = [r["val_macro_f1_youden"] for r in seed_results]
    best_run = max(seed_results, key=lambda r: (r["val_auroc"], -r["val_loss"]))
    summary = {
        "mode": args.mode,
        "backbone": args.backbone,
        "cache_pair": train_pair if args.mode == "hybrid" else None,
        "seeds": args.seeds,
        "val_auroc_mean": float(np.mean(aurocs)),
        "val_auroc_std": float(np.std(aurocs, ddof=0)),
        "val_macro_f1_mean": float(np.mean(f1s)),
        "val_macro_f1_std": float(np.std(f1s, ddof=0)),
        "best_seed": best_run["seed"],
        "best_checkpoint": best_run["checkpoint"],
        "runs": seed_results,
    }
    atomic_write_json(args.output_dir / "summary_3seeds.json", summary)
    print(
        f"[TV3 summary mode={args.mode}] "
        f"val_auroc={summary['val_auroc_mean']:.5f} ± {summary['val_auroc_std']:.5f} | "
        f"val_macro_f1={summary['val_macro_f1_mean']:.5f} ± {summary['val_macro_f1_std']:.5f} | "
        f"best_seed={summary['best_seed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
