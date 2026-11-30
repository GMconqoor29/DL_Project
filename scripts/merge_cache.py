"""Gộp các part (từ mọi shard / mọi máy) thành 1 file cache C2 cho mỗi split và kiểm tra đầy đủ.

    python scripts/merge_cache.py --pair phogpt4b --parts-dir features_cache/phogpt4b/parts \
        --out-dir features_cache/phogpt4b [--push-repo DLProject05/vi-mixed-ai-detection]

Với mỗi split: mọi `sample_id` của file jsonl phải có trong cache với đúng sha1 văn bản; thiếu/lệch thì
báo lỗi (dùng `--allow-missing` khi gộp tạm). Bài có trong nhiều part thì lấy bản trong part mới nhất.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import load_cache, save_cache, text_sha1  # noqa: E402
from src.features.io_utils import DEFAULT_INPUTS, load_jsonl, split_name  # noqa: E402

META_KEYS = ("contract", "pair", "observer", "performer", "dtype", "max_length", "prefix_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--parts-dir", type=Path, required=True, help="Thư mục chứa <split>/s*_p*.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--inputs", nargs="*", default=DEFAULT_INPUTS)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--push-repo", default=None)
    args = ap.parse_args()

    # bài bị bỏ khi trích (NaN/Inf ở fp16, 0 token): chấp nhận thiếu, ghi vào meta để TV5 biết
    skipped: Dict[str, str] = {}
    for f in args.parts_dir.parent.glob("skipped_*.tsv"):
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) >= 4:
                skipped[p[1]] = p[3]

    failed = False
    for rel in args.inputs:
        src = Path(rel) if Path(rel).is_absolute() or Path(rel).exists() else args.data_dir / rel
        split = split_name(src)
        part_files = sorted((args.parts_dir / split).glob("s*_p*.pt"))
        if not part_files:
            print(f"[bỏ qua] {split}: chưa có part nào")
            failed = failed or not args.allow_missing
            continue
        rows = load_jsonl(src)
        want = {r["sample_id"]: text_sha1(r["full_text"]) for r in rows}
        samples: Dict[str, Any] = {}
        meta: Dict[str, Any] = {}
        for f in part_files:
            payload = load_cache(f)
            m = payload["meta"]
            if meta:
                diff = {k: (meta.get(k), m.get(k)) for k in META_KEYS if meta.get(k) != m.get(k)}
                if diff:
                    sys.exit(f"{f}: cấu hình khác các part trước {diff} — không gộp cache lẫn cấu hình.")
            meta = meta or m
            for sid, e in payload["samples"].items():
                # ưu tiên bản có sha1 khớp văn bản hiện tại (không phụ thuộc thứ tự/mtime của file)
                if sid not in samples or (e["text_sha1"] == want.get(sid) and samples[sid]["text_sha1"] != want.get(sid)):
                    samples[sid] = e
        skipped_here = {s: skipped[s] for s in want if s not in samples and s in skipped}
        missing = [s for s in want if s not in samples and s not in skipped_here]
        stale = [s for s in want if s in samples and samples[s]["text_sha1"] != want[s]]
        extra = [s for s in samples if s not in want]
        for s in extra:
            del samples[s]
        n_trunc = sum(bool(samples[s]["truncated"]) for s in samples)
        print(f"[{split}] {len(samples)}/{len(want)} bài | thiếu {len(missing)} | lệch sha1 {len(stale)} | "
              f"thừa (bỏ) {len(extra)} | bị cắt {n_trunc} | bỏ khi trích {len(skipped_here)}")
        if (missing or stale) and not args.allow_missing:
            failed = True
            continue
        for s in stale:
            del samples[s]
        meta = {k: v for k, v in meta.items() if k not in ("shard", "split")}
        meta.update({"split": split, "n_samples": len(samples), "n_truncated": n_trunc,
                     "skipped_ids": skipped_here})
        out = args.out_dir / f"{split}.pt"
        save_cache(out, samples, meta)
        print(f"    -> {out}")
        if args.push_repo:
            from huggingface_hub import HfApi

            HfApi(token=os.environ.get("HF_TOKEN") or None).upload_file(
                path_or_fileobj=str(out), path_in_repo=f"features_cache/{args.pair}/{out.name}",
                repo_id=args.push_repo, repo_type="dataset", commit_message=f"features: {args.pair}/{out.name}")
            print(f"    [push] features_cache/{args.pair}/{out.name}")
    if failed:
        sys.exit("Có split thiếu/lệch — chưa gộp. Chạy lại extract_features.py cho phần còn thiếu.")


if __name__ == "__main__":
    main()
