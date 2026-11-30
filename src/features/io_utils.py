"""Tiện ích đọc/ghi dùng chung cho phần đặc trưng và zero-shot."""

from __future__ import annotations

import json
import subprocess
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Thứ tự trích đặc trưng theo plan (mục 3.7 / TV2): Core -> Calib -> ST1 -> ST2 -> ST3 (lớn nhất, sau cùng)
DEFAULT_INPUTS = [
    "processed/train.jsonl",
    "processed/val.jsonl",
    "processed/test.jsonl",
    "calib/val_calib.jsonl",
    "calib/test_calib.jsonl",
    "stress_test/test_vtp_domain.jsonl",
    "stress_test/test_iccies_commercial.jsonl",
    "stress_test/test_rewriting_robustness.jsonl",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def split_name(path: Path) -> str:
    """Tên tập = tên file jsonl (train, val_calib, test_vtp_domain, ...)."""
    return Path(path).stem


def shard_of(sample_id: str, num_shards: int) -> int:
    """Chia việc ổn định giữa các tài khoản Kaggle (TV2 = shard 0, TV6 = shard 1)."""
    return zlib.crc32(sample_id.encode("utf-8")) % num_shards


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"
