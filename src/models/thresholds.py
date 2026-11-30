"""Chọn ngưỡng cho detector điểm liên tục (TV2; plan mục 5 — TV2 "Ngưỡng").

- Youden J và Closest-to-(0,1): chọn trên Val core (có cả hai lớp).
- 1% FPR: chọn trên Val-Calib (chỉ Người) — ngưỡng nhỏ nhất sao cho tỷ lệ Người có điểm >= ngưỡng <= 1%.
Quy ước: dự đoán AI khi `doc_score >= threshold`. Ngưỡng phải đóng băng trước khi chạy Test.

`auroc` ở đây chỉ để kiểm tra nhanh (G1, chọn ngưỡng); số liệu báo cáo chính thức do `src/evaluation/`
(TV5) tính.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """AUROC theo Mann–Whitney (xử lý điểm bằng nhau bằng hạng trung bình)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if not np.isfinite(s).all():
        raise ValueError("auroc: có điểm NaN/Inf")
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_points(scores: Sequence[float], labels: Sequence[int]):
    """Trả về (thresholds, tpr, fpr) với dự đoán dương khi score >= threshold, threshold giảm dần."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if not np.isfinite(s).all():
        raise ValueError("roc_points: có điểm NaN/Inf")
    thr = np.unique(s)[::-1]
    P, N = max(int(y.sum()), 1), max(int((1 - y).sum()), 1)
    tpr = np.array([((s >= t) & (y == 1)).sum() / P for t in thr])
    fpr = np.array([((s >= t) & (y == 0)).sum() / N for t in thr])
    return thr, tpr, fpr


def youden_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    thr, tpr, fpr = roc_points(scores, labels)
    return float(thr[int(np.argmax(tpr - fpr))])


def closest_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    thr, tpr, fpr = roc_points(scores, labels)
    return float(thr[int(np.argmin(fpr**2 + (1 - tpr) ** 2))])


def fpr_threshold(human_scores: Sequence[float], target_fpr: float = 0.01) -> float:
    """Ngưỡng nhỏ nhất để tỷ lệ Người bị gắn AI (score >= t) không vượt target_fpr."""
    h = np.sort(np.asarray(human_scores, dtype=np.float64))[::-1]  # giảm dần
    if len(h) == 0 or not np.isfinite(h).all():
        raise ValueError("fpr_threshold cần điểm hữu hạn, không rỗng")
    k = int(math.floor(target_fpr * len(h)))  # số Người tối đa được phép vượt ngưỡng
    if k >= len(h):
        return float(h[-1])
    # đặt ngưỡng ngay trên điểm của người thứ k+1 (chỉ k người đầu >= ngưỡng)
    return float(np.nextafter(h[k], np.inf))


def threshold_metrics(scores: Sequence[float], labels: Sequence[int], t: float) -> Dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pred = s >= t
    P, N = max(int(y.sum()), 1), max(int((1 - y).sum()), 1)
    return {"tpr": float((pred & (y == 1)).sum() / P), "fpr": float((pred & (y == 0)).sum() / N)}
