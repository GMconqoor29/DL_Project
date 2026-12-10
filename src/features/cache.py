"""Hợp đồng C2 — định dạng cache đặc trưng token (TV2 sở hữu; docs/PROJECT_PLAN.md mục 3.9).

Một file `.pt` cho mỗi tập dữ liệu: `features_cache/<pair>/<split>.pt`, trong đó `<split>` là tên file jsonl
gốc (train, val, test, val_calib, test_calib, test_vtp_domain, ...). Nội dung file:

    {
      "meta": {"contract": "C2-v1", "pair": "phogpt4b", "observer": "...", "performer": "...",
               "dtype": "float16", "max_length": 1024, "prefix_token": "<s>", ...},
      "samples": {
        "<sample_id>": {
          "text_sha1":    str,                    # sha1(full_text) — khác => phải trích lại
          "logp_M1":      float16 (L,)            # log p_M1(x_t | x_<t)   observer
          "logp_M2":      float16 (L,)            # log p_M2(x_t | x_<t)   performer
          "xent_12":      float16 (L,)            # -sum_v p_M1(v) log p_M2(v)
          "ent_1":        float16 (L,)            # entropy của M1
          "ent_2":        float16 (L,)            # entropy của M2
          "var_1":        float16 (L,)            # sum_v p_M1(v) (log p_M1(v) - mu_t)^2, mu_t = -ent_1
          "rank_M2":      int32   (L,)            # hạng của token thật theo M2 (1 = xác suất cao nhất)
          "char_offsets": int32   (L, 2)          # [start, end) của token trên full_text
          "n_tokens_full": int                    # số token của cả văn bản trước khi cắt
          "truncated":    bool                    # True nếu văn bản dài hơn max_length và bị cắt đuôi
        }, ...
      }
    }

Quy ước:
- L = số token được CHẤM ĐIỂM. Mỗi token của văn bản được chấm (một token mở đầu `prefix_token` được thêm
  vào trước văn bản và không nằm trong cache). Không padding: mỗi bài có L riêng.
- Văn bản dài hơn `max_length` bị cắt đuôi; `truncated` ghi lại điều đó.
- Token -> câu: dùng `char_offsets` với `sentence_char_spans` của C1 (token vắt qua 2 câu thuộc câu chứa
  ký tự đầu tiên của token) — xem `token_sentence_index()`.
- Đọc: `load_cache(path)` -> dict như trên (tensor torch). Chỉ dùng `torch.load(weights_only=True)`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import torch

CONTRACT_VERSION = "C2-v1"

FLOAT_FIELDS = ("logp_M1", "logp_M2", "xent_12", "ent_1", "ent_2", "var_1")
INT_FIELDS = ("rank_M2",)
TOKEN_FIELDS = FLOAT_FIELDS + INT_FIELDS
REQUIRED_FIELDS = ("text_sha1",) + TOKEN_FIELDS + ("char_offsets", "n_tokens_full", "truncated")


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_entry(
    text: str,
    feats: Mapping[str, Any],
    char_offsets: Any,
    n_tokens_full: int,
    truncated: bool,
) -> Dict[str, Any]:
    """Đóng gói một bài theo đúng dtype của C2 (float16 / int32)."""
    entry: Dict[str, Any] = {"text_sha1": text_sha1(text)}
    for k in FLOAT_FIELDS:
        entry[k] = torch.as_tensor(feats[k]).detach().to("cpu", torch.float32).to(torch.float16).contiguous()
    entry["rank_M2"] = torch.as_tensor(feats["rank_M2"]).detach().to("cpu", torch.int32).contiguous()
    entry["char_offsets"] = torch.as_tensor(char_offsets).detach().to("cpu", torch.int32).reshape(-1, 2).contiguous()
    entry["n_tokens_full"] = int(n_tokens_full)
    entry["truncated"] = bool(truncated)
    return entry


def validate_entry(entry: Mapping[str, Any], text: Optional[str] = None) -> List[str]:
    """Trả về danh sách lỗi (rỗng nếu hợp lệ)."""
    errors: List[str] = []
    for k in REQUIRED_FIELDS:
        if k not in entry:
            errors.append(f"thiếu trường `{k}`")
    if errors:
        return errors
    if entry["logp_M1"].ndim != 1:
        return ["`logp_M1` phải là tensor 1 chiều"]
    L = int(entry["logp_M1"].shape[0])
    for k in FLOAT_FIELDS:
        t = entry[k]
        if t.dtype != torch.float16 or tuple(t.shape) != (L,):
            errors.append(f"`{k}` phải là float16 ({L},), nhận {t.dtype} {tuple(t.shape)}")
    r = entry["rank_M2"]
    if r.dtype != torch.int32 or tuple(r.shape) != (L,):
        errors.append(f"`rank_M2` phải là int32 ({L},)")
    elif L and int(r.min()) < 1:
        errors.append("`rank_M2` phải >= 1")
    if L == 0:
        errors.append("L = 0 token")
    for k in FLOAT_FIELDS:
        t = entry[k]
        if t.dtype == torch.float16 and not bool(torch.isfinite(t).all()):
            errors.append(f"`{k}` có NaN/Inf")
    off = entry["char_offsets"]
    if off.dtype != torch.int32 or tuple(off.shape) != (L, 2):
        errors.append(f"`char_offsets` phải là int32 ({L}, 2)")
    elif L:
        if bool(((off[:, 0] < 0) | (off[:, 1] < off[:, 0])).any()):
            errors.append("`char_offsets` phải có 0 <= start <= end")
        if text is not None and int(off[:, 1].max()) > len(text):
            errors.append("`char_offsets` vượt độ dài full_text")
    if text is not None and entry["text_sha1"] != text_sha1(text):
        errors.append("`text_sha1` không khớp full_text")
    return errors


def save_cache(path: Path, samples: Mapping[str, Mapping[str, Any]], meta: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": {"contract": CONTRACT_VERSION, **dict(meta)}, "samples": dict(samples)}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    # đọc thử đúng cách người dùng sẽ đọc (weights_only=True): kiểu dữ liệu lạ trong meta lộ ra ngay lúc ghi
    torch.load(tmp, map_location="cpu", weights_only=True)
    tmp.replace(path)  # ghi nguyên tử: không để lại file hỏng nếu session bị ngắt


def load_cache(path: Path) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "samples" not in payload:
        raise ValueError(f"{path}: không đúng định dạng C2")
    return payload


def token_sentence_index(char_offsets: Any, sentence_char_spans: Iterable[Iterable[int]]) -> np.ndarray:
    """Gán mỗi token vào chỉ số câu chứa ký tự đầu tiên của token.

    Token rơi vào khoảng trắng giữa hai câu (ví dụ token " Câu" của BPE có dấu cách đầu) được gán cho câu
    ngay sau khoảng trắng. Token nằm sau câu cuối gán cho câu cuối.
    """
    off = np.asarray(char_offsets, dtype=np.int64).reshape(-1, 2)
    spans = np.asarray(list(sentence_char_spans), dtype=np.int64).reshape(-1, 2)
    # số câu có end <= start: start nằm trong câu j => j; nằm trong khoảng trắng sau câu j => j + 1
    idx = np.searchsorted(spans[:, 1], off[:, 0], side="right")
    return np.clip(idx, 0, len(spans) - 1)
