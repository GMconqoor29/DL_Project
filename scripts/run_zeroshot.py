"""Chấm điểm zero-shot từ cache C2, xuất file dự đoán C3 và chọn/đóng băng ngưỡng (TV2).

    # 1) điểm cho mọi split có trong cache -> preds/zs-<detector>-<pair>_<split>.jsonl
    python scripts/run_zeroshot.py --cache-dir features_cache/phogpt4b

    # 2) chọn ngưỡng trên val (Youden, Closest) và val_calib (1% FPR) rồi ĐÓNG BĂNG
    python scripts/run_zeroshot.py --cache-dir features_cache/phogpt4b --calibrate

File C3: {"sample_id", "doc_score", "sent_probs": null, "b_hat": null}; doc_score càng cao càng giống AI.
Script không tính metric nào trên test / test_calib / stress (việc của TV5, Tuần 5).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import load_cache  # noqa: E402
from src.features.io_utils import git_commit, load_jsonl, write_jsonl  # noqa: E402
from src.models.thresholds import (auroc, closest_threshold, fpr_threshold, threshold_metrics,  # noqa: E402
                                   youden_threshold)
from src.models.zeroshot import DETECTORS  # noqa: E402


def score_split(cache_file: Path) -> Dict[str, Dict[str, float]]:
    """sample_id -> {detector: score}"""
    samples = load_cache(cache_file)["samples"]
    return {sid: {name: fn(e) for name, fn in DETECTORS.items()} for sid, e in samples.items()}


def labels_of(path: Path) -> Dict[str, int]:
    return {r["sample_id"]: int(r["doc_label"]) for r in load_jsonl(path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, required=True, help="Thư mục chứa <split>.pt của một cặp model")
    ap.add_argument("--pair", default=None, help="Tên cặp trong tên file dự đoán (mặc định: tên thư mục cache)")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "preds")
    ap.add_argument("--calibrate", action="store_true", help="Chọn ngưỡng từ val.pt + val_calib.pt và đóng băng")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--calib-split", default="val_calib")
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--force", action="store_true", help="Ghi đè file ngưỡng đã đóng băng")
    args = ap.parse_args()
    pair = args.pair or args.cache_dir.name

    cache_files = sorted(args.cache_dir.glob("*.pt"))
    if not cache_files:
        sys.exit(f"Không có file cache trong {args.cache_dir}")
    all_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    for f in cache_files:
        split = f.stem
        scores = score_split(f)
        all_scores[split] = scores
        for det in DETECTORS:
            rows = [{"sample_id": sid, "doc_score": s[det], "sent_probs": None, "b_hat": None}
                    for sid, s in sorted(scores.items())]
            write_jsonl(args.out_dir / f"zs-{det}-{pair}_{split}.jsonl", rows)
        print(f"[C3] {split}: {len(scores)} bài x {len(DETECTORS)} detector -> {args.out_dir}")

    if not args.calibrate:
        return

    thr_file = args.out_dir / f"thresholds_zs-{pair}.json"
    if thr_file.exists() and not args.force:
        sys.exit(f"{thr_file} đã đóng băng; dùng --force nếu thật sự cần chọn lại (ghi rõ lý do trong báo cáo).")
    if args.val_split not in all_scores or args.calib_split not in all_scores:
        sys.exit(f"Cần cache của {args.val_split} và {args.calib_split} để chọn ngưỡng.")
    val_labels = labels_of(_find_jsonl(args.data_dir, args.val_split))
    calib_labels = labels_of(_find_jsonl(args.data_dir, args.calib_split))
    if any(v != 0 for v in calib_labels.values()):
        sys.exit(f"{args.calib_split} phải chỉ gồm văn bản Người")

    val_ids = [s for s in sorted(all_scores[args.val_split]) if s in val_labels]
    y = [val_labels[s] for s in val_ids]
    out: Dict[str, Dict] = {"pair": pair, "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
                            "commit": git_commit(), "rule": "AI nếu doc_score >= threshold",
                            "n_val": len(val_ids), "n_val_calib": len(all_scores[args.calib_split]), "detectors": {}}
    for det in DETECTORS:
        sc = [all_scores[args.val_split][s][det] for s in val_ids]
        human_calib = [all_scores[args.calib_split][s][det] for s in sorted(all_scores[args.calib_split])]
        t_y, t_c = youden_threshold(sc, y), closest_threshold(sc, y)
        t_f = fpr_threshold(human_calib, args.target_fpr)
        out["detectors"][det] = {
            "val_auroc": auroc(sc, y),
            "youden": {"threshold": t_y, **threshold_metrics(sc, y, t_y)},
            "closest": {"threshold": t_c, **threshold_metrics(sc, y, t_c)},
            f"fpr_{args.target_fpr:g}": {"threshold": t_f, "val_calib_fpr": threshold_metrics(human_calib, [0] * len(human_calib), t_f)["fpr"],
                                         "val_tpr": threshold_metrics(sc, y, t_f)["tpr"]},
        }
        print(f"  {det:14s} val AUROC {out['detectors'][det]['val_auroc']:.4f} | Youden {t_y:+.4f} | "
              f"Closest {t_c:+.4f} | {args.target_fpr:.0%}FPR {t_f:+.4f}")
    thr_file.parent.mkdir(parents=True, exist_ok=True)
    thr_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã đóng băng ngưỡng -> {thr_file}")


def _find_jsonl(data_dir: Path, split: str) -> Path:
    for sub in ("processed", "calib", "stress_test", ""):
        p = data_dir / sub / f"{split}.jsonl"
        if p.exists():
            return p
    sys.exit(f"Không thấy {split}.jsonl trong {data_dir}")


if __name__ == "__main__":
    main()
