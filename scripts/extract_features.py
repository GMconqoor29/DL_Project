"""Trích cache đặc trưng token (hợp đồng C2) cho một cặp model — TV2 (chia đôi với TV6).

Ghi theo đợt (`--part-size`, mặc định 500 bài) vào
    <out-dir>/<pair>/parts/<split>/s<k>of<n>_p<idx>.pt
và chạy tiếp được nếu session bị ngắt: bài đã có trong part (cùng sha1 văn bản) được bỏ qua. Sau khi mọi
shard xong, gộp bằng `scripts/merge_cache.py` thành 1 file/split.

Bài bị NaN/Inf (hoặc OOM) ở dtype chính được ghi vào `skipped_<shard>.tsv` rồi, cuối lượt, trích lại ở float32
bằng cách nạp từng model một (`extract_sequential`) và ghi vào một part riêng (meta `fp32_fallback_ids`). Bài
vẫn hỏng ở float32 (NaN/Inf, sai hợp đồng C2) được ghi lý do `fallback_failed` và không thử lại; bài gặp lỗi khi
chạy (OOM, lỗi CUDA, ... có thể tạm thời) không ghi gì, lần chạy sau thử lại. merge_cache.py báo thiếu cả hai.

Ví dụ:
    # chạy thử 20 mẫu trên máy (bắt buộc trước khi lên Kaggle)
    python scripts/extract_features.py --pair qwen05b --inputs data/sample_debug.jsonl --out-dir features_cache_debug

    # Kaggle 2xT4, tài khoản TV2 = shard 0/2, TV6 = shard 1/2
    python scripts/extract_features.py --pair phogpt4b --shard 0/2 --push-repo DLProject05/vi-mixed-ai-detection
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import load_cache, make_entry, save_cache, text_sha1, validate_entry  # noqa: E402
from src.features.extractor import PAIRS, build_extractor, extract_sequential, load_pair_tokenizer  # noqa: E402
from src.features.io_utils import DEFAULT_INPUTS, git_commit, load_jsonl, shard_of, split_name  # noqa: E402


def parse_shard(s: str) -> Tuple[int, int]:
    k, n = (int(x) for x in s.split("/"))
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError("--shard phải có dạng k/n với 0 <= k < n")
    return k, n


def resolve_inputs(data_dir: Path, inputs: List[str]) -> List[Path]:
    paths = []
    for p in inputs:
        q = Path(p)
        if not q.is_absolute() and not q.exists():
            q = data_dir / p
        if not q.exists():
            raise FileNotFoundError(f"Không thấy file dữ liệu: {p} (đã thử {q})")
        paths.append(q)
    return paths


META_KEYS = ("contract", "pair", "observer", "performer", "dtype", "max_length", "prefix_id")
# lý do bỏ qua có thể khắc phục bằng cách trích lại ở float32, từng model một
FALLBACK_REASONS = ("nonfinite", "oom")
FALLBACK_CHUNK = 16  # số bài mỗi vòng nạp M1 -> M2 (giữ logits fp32 của M1 trong RAM; vocab Qwen ~152k)


def check_meta(found: Dict[str, Any], expected: Dict[str, Any], where: Path) -> None:
    diff = {k: (found.get(k), expected.get(k)) for k in META_KEYS if k in expected and found.get(k) != expected.get(k)}
    if diff:
        print(f"{where}: cấu hình khác lần chạy hiện tại {diff}. Dùng --out-dir khác hoặc xóa part cũ.", flush=True)
        sys.exit(2)  # lỗi cấu hình: pipeline không thử lại


def done_ids_in_parts(part_dir: Path, shard_tag: str, expected: Dict[str, Any] = None) -> Tuple[Dict[str, str], int]:
    """sample_id -> sha1 của các bài đã trích trong các part của shard này; và chỉ số part tiếp theo."""
    done: Dict[str, str] = {}
    next_idx = 0
    for f in sorted(part_dir.glob(f"{shard_tag}_p*.pt")):
        payload = load_cache(f)
        if expected:
            check_meta(payload["meta"], expected, f)
        for sid, e in payload["samples"].items():
            done[sid] = e["text_sha1"]
        next_idx = max(next_idx, int(f.stem.split("_p")[-1]) + 1)
    return done, next_idx


def skip_log_path(out_dir: Path, pair: str, shard_tag: str) -> Path:
    return out_dir / pair / f"skipped_{shard_tag}.tsv"


def load_skipped(out_dir: Path, pair: str, shard_tag: str, dtype: str, split: str) -> Dict[str, str]:
    """sample_id -> lý do (dòng cuối thắng), cho các bài của `split` đã bị bỏ (NaN/Inf, OOM, 0 token) ở cùng
    dtype: không trích lại ở dtype đó; lý do trong FALLBACK_REASONS thì được trích lại ở float32. Lọc theo split
    vì cùng một sample_id có thể nằm ở nhiều split (ví dụ bài gốc và bài stress-test)."""
    f = skip_log_path(out_dir, pair, shard_tag)
    out: Dict[str, str] = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 4 and parts[0] == split and parts[2] == dtype:
                out[parts[1]] = parts[3]
    return out


def load_reuse(reuse_dir: Path, split: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    f = reuse_dir / f"{split}.pt"
    if not f.exists():
        return {}
    payload = load_cache(f)
    check_meta(payload["meta"], expected, f)
    return payload["samples"]


def push_file(repo: str, local: Path, path_in_repo: str) -> None:
    try:
        from huggingface_hub import HfApi

        HfApi(token=os.environ.get("HF_TOKEN") or None).upload_file(
            path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=repo, repo_type="dataset",
            commit_message=f"features: {path_in_repo}")
        print(f"    [push] {path_in_repo}", flush=True)
    except Exception as exc:  # không để lỗi mạng làm dừng việc trích
        print(f"    [push LỖI] {path_in_repo}: {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="phogpt4b")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--inputs", nargs="*", default=DEFAULT_INPUTS,
                    help="File jsonl (tuyệt đối, hoặc tương đối so với --data-dir). Mặc định: toàn bộ data-v1 theo thứ tự plan.")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "features_cache")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), help="k/n, ví dụ 0/2 (TV2) và 1/2 (TV6)")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--placement", choices=["auto", "two-gpu", "shared", "single"], default="auto",
                    help="auto: 2 GPU >= 14GB -> two-gpu (Kaggle 2xT4); 2 GPU nhỏ/lệch -> shared; còn lại single")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa",
                    help="Attention của model transformers chuẩn (Qwen); lỗi kernel thì tự chuyển sang eager")
    ap.add_argument("--part-size", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ lấy N bài đầu mỗi file (debug)")
    ap.add_argument("--reuse", type=Path, default=None,
                    help="Thư mục cache đã gộp (<split>.pt); bài có sha1 không đổi được chép lại, không trích lại")
    ap.add_argument("--push-repo", default=None, help="HF dataset repo để đẩy từng part ngay khi ghi xong")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="Dừng an toàn (sau khi ghi part) khi vượt số giờ này — tránh bị Kaggle cắt giữa chừng")
    args = ap.parse_args()

    k, n = args.shard
    shard_tag = f"s{k}of{n}"
    pair = PAIRS[args.pair]
    inputs = resolve_inputs(args.data_dir, args.inputs)
    t_start = time.time()
    # cấu hình dự kiến (không cần nạp model) để kiểm tra part cũ / cache --reuse cùng cấu hình
    from src.features.cache import CONTRACT_VERSION

    expected = {"contract": CONTRACT_VERSION, "pair": pair.name, "observer": pair.observer, "performer": pair.performer,
                "dtype": args.dtype, "max_length": args.max_length}

    # Lập danh sách việc trước khi nạp model (để biết còn gì phải làm)
    plan: List[Tuple[str, Path, List[Dict[str, Any]], Dict[str, Any]]] = []
    fallback: Dict[str, List[Dict[str, Any]]] = {}  # split -> bài cần trích lại ở float32
    for path in inputs:
        split = split_name(path)
        rows = load_jsonl(path)
        if args.limit:
            rows = rows[: args.limit]
        rows = [r for r in rows if shard_of(r["sample_id"], n) == k]
        part_dir = args.out_dir / pair.name / "parts" / split
        done, _ = done_ids_in_parts(part_dir, shard_tag, expected)
        reuse = load_reuse(args.reuse, split, expected) if args.reuse else {}
        skipped = load_skipped(args.out_dir, pair.name, shard_tag, args.dtype, split)
        todo, reused = [], {}
        for r in rows:
            sha = text_sha1(r["full_text"])
            if done.get(r["sample_id"]) == sha:
                continue
            old = reuse.get(r["sample_id"])
            if old is not None and old["text_sha1"] == sha:
                reused[r["sample_id"]] = old
            elif r["sample_id"] in skipped:
                if skipped[r["sample_id"]] in FALLBACK_REASONS:
                    fallback.setdefault(split, []).append(r)
            else:
                todo.append(r)
        print(f"[plan] {split:28s} shard {shard_tag}: {len(rows):5d} bài | đã xong {len(rows) - len(todo) - len(reused):5d} "
              f"| dùng lại {len(reused):5d} | cần trích {len(todo):5d} | trích lại fp32 {len(fallback.get(split, [])):3d}",
              flush=True)
        plan.append((split, part_dir, todo, reused))

    if not fallback and not any(todo or reused for _, _, todo, reused in plan):
        print("Không còn gì phải trích.")
        return
    if any(todo or reused for _, _, todo, reused in plan):
        run_main(args, pair, shard_tag, expected, plan, fallback, t_start)
    if fallback:
        run_fp32_fallback(args, pair, shard_tag, expected, fallback)


def run_main(args: argparse.Namespace, pair: Any, shard_tag: str, expected: Dict[str, Any],
             plan: List[Tuple[str, Path, List[Dict[str, Any]], Dict[str, Any]]],
             fallback: Dict[str, List[Dict[str, Any]]], t_start: float) -> None:
    from src.features.cache import CONTRACT_VERSION

    # nạp + warmup (batch dài nhất) có dự phòng: OOM -> giảm batch; lỗi kernel -> eager; rồi đổi cách đặt model
    extractor, batch_size = build_extractor(pair, dtype=args.dtype, max_length=args.max_length,
                                            placement=args.placement, batch_size=args.batch_size, attn=args.attn)
    meta = {**extractor.meta(), "batch_size": batch_size, "contract": CONTRACT_VERSION, "shard": shard_tag,
            "commit": git_commit()}
    expected["prefix_id"] = extractor.prefix_id
    print(f"[model] {pair.observer} @ {extractor.devices[0]} | {pair.performer} @ {extractor.devices[1]} | "
          f"{args.dtype} | batch {batch_size}", flush=True)

    for split, part_dir, todo, reused in plan:
        _, next_idx = done_ids_in_parts(part_dir, shard_tag, expected)
        buffer: Dict[str, Any] = dict(reused)

        def flush() -> None:
            nonlocal next_idx, buffer
            if not buffer:
                return
            f = part_dir / f"{shard_tag}_p{next_idx:04d}.pt"
            save_cache(f, buffer, {**meta, "split": split})
            print(f"    [ghi] {f.relative_to(args.out_dir)} ({len(buffer)} bài)", flush=True)
            if args.push_repo:
                push_file(args.push_repo, f, f"features_cache/_parts/{pair.name}/{split}/{f.name}")
            next_idx += 1
            buffer = {}

        def skip(r: Dict[str, Any], reason: str) -> None:
            # không lưu bài hỏng; ghi lại (merge chấp nhận thiếu các bài này và ghi vào meta)
            bad_log = skip_log_path(args.out_dir, pair.name, shard_tag)
            bad_log.parent.mkdir(parents=True, exist_ok=True)
            with bad_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{split}\t{r['sample_id']}\t{args.dtype}\t{reason}\n")
            print(f"    [BỎ QUA] {r['sample_id']}: {reason} ở {args.dtype} -> {bad_log.name}", flush=True)
            if reason in FALLBACK_REASONS:
                fallback.setdefault(split, []).append(r)

        # sắp theo độ dài để batch ít padding
        todo = sorted(todo, key=lambda r: len(r["full_text"]))
        try:
            for b in range(0, len(todo), batch_size):
                batch = todo[b : b + batch_size]
                # OOM -> tự chia nhỏ batch; bài đơn lẻ vẫn OOM -> None (bỏ qua, ghi log) thay vì dừng
                outs = extractor.extract_batch_safe([r["full_text"] for r in batch])
                for r, o in zip(batch, outs):
                    if o is None:
                        skip(r, "oom")
                        continue
                    entry = make_entry(r["full_text"], o["feats"], o["offsets"], o["n_tokens_full"], o["truncated"])
                    errs = validate_entry(entry, r["full_text"])
                    reason = "nonfinite" if (o["nonfinite"] or any("NaN/Inf" in e for e in errs)) else (
                        "zero_tokens" if any("L = 0" in e for e in errs) else None)
                    if reason:
                        skip(r, reason)
                        continue
                    if errs:
                        raise RuntimeError(f"{r['sample_id']}: cache sai hợp đồng C2: {errs}")
                    buffer[r["sample_id"]] = entry
                if len(buffer) >= args.part_size:
                    flush()
                done_n = min(b + batch_size, len(todo))
                if done_n % (batch_size * 25) == 0 or done_n == len(todo):
                    st = extractor.stats
                    tps = st["tokens"] / max(st["seconds"], 1e-9)
                    print(f"  {split}: {done_n}/{len(todo)} bài | {tps:,.0f} token/s | "
                          f"{(time.time() - t_start) / 3600:.2f} giờ", flush=True)
                if args.max_hours and (time.time() - t_start) / 3600 > args.max_hours:
                    flush()
                    print(f"Đạt --max-hours={args.max_hours}; dừng an toàn. Chạy lại cùng lệnh để làm tiếp.")
                    sys.exit(75)
        except BaseException:
            # lỗi bất kỳ (CUDA, Ctrl-C, ...): ghi phần đã trích trước khi thoát để lần chạy sau làm tiếp từ đây
            try:
                flush()
            except Exception as exc:  # noqa: BLE001
                print(f"    [ghi LỖI] không ghi được buffer khi thoát: {exc}", flush=True)
            raise
        flush()

    st = extractor.stats
    print(f"Xong: {st['docs']:.0f} bài, {st['tokens']:.0f} token, {st['seconds'] / 3600:.2f} giờ GPU, "
          f"{st['tokens'] / max(st['seconds'], 1e-9):,.0f} token/s, {st['nonfinite_docs']:.0f} bài có NaN/Inf.")
    extractor.close()  # trả VRAM cho bước trích lại fp32


def run_fp32_fallback(args: argparse.Namespace, pair: Any, shard_tag: str, expected: Dict[str, Any],
                      fallback: Dict[str, List[Dict[str, Any]]]) -> None:
    """Trích lại ở float32 (nạp từng model một) các bài bị NaN/Inf hoặc OOM ở dtype chính, theo khúc
    FALLBACK_CHUNK bài; sau mỗi khúc, mỗi split ghi một part riêng có meta `fp32_fallback_ids` (bị ngắt giữa chừng
    thì lần chạy sau làm tiếp). Bài vẫn NaN/Inf hoặc sai C2 ở fp32 (lặp lại được) ghi `fallback_failed`, không
    thử lại; bài gặp exception khi chạy (có thể tạm thời) không ghi gì và được thử lại ở lần chạy sau. Cache vẫn lưu float16
    như mọi bài khác (hợp đồng C2)."""
    from src.features.cache import CONTRACT_VERSION

    rows = [(split, r) for split, rs in fallback.items() for r in rs]
    print(f"[fp32] trích lại {len(rows)} bài ở float32 (nạp từng model một): "
          f"{[r['sample_id'] for _, r in rows]}", flush=True)
    tokenizer, prefix_id = load_pair_tokenizer(pair)
    if "prefix_id" in expected and expected["prefix_id"] != prefix_id:
        sys.exit(f"prefix_id lệch ({prefix_id} != {expected['prefix_id']})")
    expected = {**expected, "prefix_id": prefix_id}
    import transformers

    meta = {"pair": pair.name, "observer": pair.observer, "performer": pair.performer, "dtype": args.dtype,
            "max_length": args.max_length, "prefix_token": pair.prefix_token, "prefix_id": prefix_id,
            "placement": "sequential-fp32", "torch": str(torch.__version__),
            "transformers": str(transformers.__version__), "contract": CONTRACT_VERSION, "shard": shard_tag,
            "commit": git_commit()}
    bad_log = skip_log_path(args.out_dir, pair.name, shard_tag)
    bad_log.parent.mkdir(parents=True, exist_ok=True)
    for c in range(0, len(rows), FALLBACK_CHUNK):
        chunk = rows[c : c + FALLBACK_CHUNK]
        outs = extract_sequential(pair, [r["full_text"] for _, r in chunk], tokenizer, prefix_id, args.max_length,
                                  torch.float32)
        per_split: Dict[str, Dict[str, Any]] = {}
        for (split, r), o in zip(chunk, outs):
            if o is None:
                print(f"    [fp32 chưa xong] {split}/{r['sample_id']}: lỗi khi chạy (xem log trên) -> thử lại lần sau",
                      flush=True)
                continue
            entry = make_entry(r["full_text"], o["feats"], o["offsets"], o["n_tokens_full"], o["truncated"])
            errs = (["NaN/Inf trong logits fp32"] if o["nonfinite"] else []) + validate_entry(entry, r["full_text"])
            if errs:
                with bad_log.open("a", encoding="utf-8") as fh:
                    fh.write(f"{split}\t{r['sample_id']}\t{args.dtype}\tfallback_failed\n")
                print(f"    [fp32 LỖI] {split}/{r['sample_id']}: {errs} -> không thử lại", flush=True)
                continue
            per_split.setdefault(split, {})[r["sample_id"]] = entry
        for split, samples in per_split.items():
            part_dir = args.out_dir / pair.name / "parts" / split
            _, next_idx = done_ids_in_parts(part_dir, shard_tag, expected)
            f = part_dir / f"{shard_tag}_p{next_idx:04d}.pt"
            save_cache(f, samples, {**meta, "split": split, "fp32_fallback_ids": sorted(samples)})
            print(f"    [ghi fp32] {f.relative_to(args.out_dir)} ({len(samples)} bài: {sorted(samples)})", flush=True)
            if args.push_repo:
                push_file(args.push_repo, f, f"features_cache/_parts/{pair.name}/{split}/{f.name}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, ImportError) as exc:
        # lỗi cấu hình (vocab lệch, sai phiên bản transformers, ...): thử lại cũng không hết
        import traceback

        traceback.print_exc()
        print(f"Lỗi cấu hình ({type(exc).__name__}) — không thử lại.", flush=True)
        sys.exit(2)
