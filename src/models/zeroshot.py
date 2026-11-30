"""Detector zero-shot tính từ cache đặc trưng C2 (TV2; docs/PROJECT_PLAN.md mục 5 — TV2).

Mọi hàm nhận một entry của cache (dict tensor (L,)) và trả về một số thực. Quy ước hướng điểm thống nhất
cho file dự đoán C3: **`doc_score` càng cao càng giống AI**. Hàm `raw_*` trả về giá trị gốc theo paper,
`DETECTORS` đã đổi dấu khi cần.

Công thức (observer M1 = PhoGPT-4B, performer M2 = PhoGPT-4B-Chat; L = số token được chấm):
- VietBinoculars:  B = log PPL_M2 / log X-PPL_{M1,M2}
                   log PPL_M2   = -(1/L) sum_t logp_M2[t]
                   log X-PPL    =  (1/L) sum_t xent_12[t]           (thấp => AI, nên doc_score = -B)
- Fast-DetectGPT (analytic, sampling = scoring = M1):
                   D = sum_t (logp_M1[t] - mu_t) / sqrt(sum_t var_1[t]),  mu_t = -ent_1[t]   (cao => AI)
  Bản chuẩn hóa độ dài cho Hybrid (plan TV3): D / sqrt(L)  (= (1/L) sum(...) / sqrt((1/L) sum var))
- Likelihood:      (1/L) sum_t logp_M2[t]                     (cao => AI)
- LogRank:         -(1/L) sum_t log rank_M2[t]                 (cao => AI)
- Entropy:         -(1/L) sum_t ent_2[t]                       (entropy thấp => AI)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping

import torch

EPS = 1e-6


def _f(entry: Mapping[str, Any], key: str) -> torch.Tensor:
    return torch.as_tensor(entry[key]).to(torch.float64)


def raw_binoculars(entry: Mapping[str, Any]) -> float:
    log_ppl = -_f(entry, "logp_M2").mean()
    log_xppl = _f(entry, "xent_12").mean()
    return float(log_ppl / log_xppl.clamp_min(EPS))


def raw_fast_detectgpt(entry: Mapping[str, Any]) -> float:
    mu = -_f(entry, "ent_1")
    num = (_f(entry, "logp_M1") - mu).sum()
    den = _f(entry, "var_1").sum().clamp_min(EPS).sqrt()
    return float(num / den)


def fast_detectgpt_length_normalized(entry: Mapping[str, Any]) -> float:
    L = max(int(entry["logp_M1"].shape[0]), 1)
    return raw_fast_detectgpt(entry) / math.sqrt(L)


def raw_likelihood(entry: Mapping[str, Any]) -> float:
    return float(_f(entry, "logp_M2").mean())


def raw_logrank(entry: Mapping[str, Any]) -> float:
    return float(-_f(entry, "rank_M2").clamp_min(1).log().mean())


def raw_entropy(entry: Mapping[str, Any]) -> float:
    return float(_f(entry, "ent_2").mean())


# doc_score: càng cao càng giống AI
DETECTORS: Dict[str, Callable[[Mapping[str, Any]], float]] = {
    "binoculars": lambda e: -raw_binoculars(e),
    "fastdetectgpt": raw_fast_detectgpt,
    "likelihood": raw_likelihood,
    "logrank": raw_logrank,
    "entropy": lambda e: -raw_entropy(e),
}


def score_all(entry: Mapping[str, Any]) -> Dict[str, float]:
    return {name: fn(entry) for name, fn in DETECTORS.items()}


def doc_stat_features(entry: Mapping[str, Any]) -> Dict[str, float]:
    """Đặc trưng thống kê mức tài liệu, chỉ gồm đại lượng TRUNG BÌNH theo token (không phụ thuộc độ dài)
    — dùng cho Hybrid (TV3) / Hybrid Lite. Đặc trưng theo câu (mean/std theo câu, độ sụt giữa hai câu)
    cần `sentence_char_spans` nên do code Hybrid tự tính bằng `token_sentence_index`.
    """
    lp2 = _f(entry, "logp_M2")
    half = max(lp2.shape[0] // 2, 1)
    return {
        "binoculars": raw_binoculars(entry),
        "fastdetectgpt_norm": fast_detectgpt_length_normalized(entry),
        "logp_M2_mean": float(lp2.mean()),
        "logp_M2_std": float(lp2.std()) if lp2.shape[0] > 1 else 0.0,
        "logp_M2_half_diff": float(lp2[:half].mean() - lp2[half:].mean()) if lp2.shape[0] > 1 else 0.0,
        "logrank_mean": -raw_logrank(entry),
        "ent_2_mean": raw_entropy(entry),
    }
