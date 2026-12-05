"""Gate G1 (TV2; docs/PROJECT_PLAN.md mục 4.2): kiểm tra cặp model trước khi trích toàn bộ.

Các bước:
  1. Chạy fp16 trên 20 mẫu `sample_debug` + N mẫu cân bằng nhãn từ `sample_500` (chỉ Train/Val).
  2. NaN/Inf trong logits fp16.
  3. Điểm tính từ cache (lưu float16) so với điểm tính trực tiếp (float32, cùng lượt chạy): sai số lưu trữ.
  4. Tham chiếu fp32 trên 20 mẫu debug (nạp từng model một, chia qua mọi GPU/CPU): sai số fp16 so với fp32.
     Xét trên đúng các điểm xuất ra C3 (Binoculars, Fast-DetectGPT gốc D), theo hai điều kiện:
       - Binoculars (thang O(1)): max|Δ| < 1e-2 như plan;
       - mọi điểm C3: max|Δ| / std(điểm giữa các bài của lượt G1) < 0.1 — sai số so với độ phân tán giữa các
         bài, không phụ thuộc thang. D gốc tăng theo sqrt(L) (L ~ 165-950) nên |ΔD| tuyệt đối không so được với
         1e-2; |ΔD|, |Δ(D/sqrt(L))| vẫn được ghi để tham khảo.
  5. AUROC của từng detector trên N mẫu.
  6. Ước lượng thời gian trích toàn bộ data-v1 từ tốc độ đo được.
Kết quả: <out>/g1_report.json + in PASS/FAIL cho từng điều kiện.

    python scripts/g1_check.py --pair phogpt4b --n-auroc 100 --out runs/g1_phogpt4b
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import make_entry  # noqa: E402
from src.features.extractor import PAIRS, build_extractor, extract_sequential, tokenize_text  # noqa: E402
from src.features.io_utils import DEFAULT_INPUTS, git_commit, load_jsonl  # noqa: E402
from src.models.thresholds import auroc  # noqa: E402
from src.models.zeroshot import (DETECTORS, fast_detectgpt_length_normalized, raw_binoculars,  # noqa: E402
                                 raw_fast_detectgpt)

CORE_CALIB_ST12 = DEFAULT_INPUTS[:-1]
ST3 = DEFAULT_INPUTS[-1:]


def pick_auroc_set(path: Path, n: int, seed: int) -> List[Dict[str, Any]]:
    rows = [r for r in load_jsonl(path) if r["split"] in ("train", "val")]
    rng = random.Random(seed)
    human = [r for r in rows if r["doc_label"] == 0]
    ai = [r for r in rows if r["doc_label"] == 1]
    rng.shuffle(human), rng.shuffle(ai)
    return human[: n // 2] + ai[: n - n // 2]


def fp32_reference(pair_name: str, texts: List[str], max_length: int, tokenizer: Any, prefix_id: Any) -> List[Dict[str, torch.Tensor]]:
    """Nạp lần lượt M1 rồi M2 ở float32 (device_map=auto qua mọi GPU, tràn sang CPU nếu cần)."""
    outs = extract_sequential(PAIRS[pair_name], texts, tokenizer, prefix_id, max_length, torch.float32)
    if any(o is None for o in outs):
        raise RuntimeError(f"tham chiếu fp32 lỗi ở {sum(o is None for o in outs)}/{len(outs)} bài (xem log)")
    return [o["feats"] for o in outs]


SCORES = {"binoculars": raw_binoculars, "fastdetectgpt": raw_fast_detectgpt,
          "fastdetectgpt_norm": fast_detectgpt_length_normalized}
C3_SCORES = ("binoculars", "fastdetectgpt")  # điểm xuất ra file dự đoán C3
ABS_GATED = ("binoculars",)  # thang O(1): so được với ngưỡng tuyệt đối của plan


def score_errors(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, float]:
    """|Δ| giữa hai entry cho Binoculars, Fast-DetectGPT gốc D (điểm C3) và D/sqrt(L)."""
    return {k: abs(fn(a) - fn(b)) for k, fn in SCORES.items()}


def score_spread(entries: List[Dict[str, Any]]) -> Dict[str, float]:
    """std của từng điểm giữa các bài (dùng mọi bài của lượt G1: 20 debug + N bài AUROC, cả hai nhãn — nên gồm cả
    khoảng cách giữa hai lớp). Bỏ điểm không hữu hạn, như bước AUROC."""
    out = {}
    for k, fn in SCORES.items():
        vals = torch.tensor([v for v in (fn(e) for e in entries) if math.isfinite(v)], dtype=torch.float64)
        out[k] = float(vals.std()) if vals.numel() > 1 else float("nan")
    return out


def error_check(errs: List[Dict[str, float]], spread: Dict[str, float], tol: float = 1e-2,
                rel_tol: float = 0.1) -> Dict[str, Any]:
    """PASS khi (1) max|Δ| < tol với điểm thang O(1) (ABS_GATED) và (2) max|Δ| / std < rel_tol với mọi điểm C3."""
    mx = {k: max(e[k] for e in errs) for k in SCORES}
    rel = {k: mx[k] / spread[k] if spread[k] > 0 else float("nan") for k in SCORES}
    ok = all(mx[k] < tol for k in ABS_GATED) and all(rel[k] < rel_tol for k in C3_SCORES)  # NaN -> False
    out: Dict[str, Any] = {"pass": ok, "abs_tol": tol, "abs_gated": list(ABS_GATED),
                           "rel_tol": rel_tol, "rel_gated": list(C3_SCORES)}
    out.update({f"max_abs_err_{k}": v for k, v in mx.items()})
    out.update({f"max_err_over_std_{k}": v for k, v in rel.items()})
    out.update({f"std_{k}": v for k, v in spread.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="phogpt4b")
    ap.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--debug", type=Path, default=PROJECT_ROOT / "data/sample_debug.jsonl")
    ap.add_argument("--auroc-source", default="processed/sample_500.jsonl")
    ap.add_argument("--n-auroc", type=int, default=100)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--placement", default="auto")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa")
    ap.add_argument("--skip-fp32", action="store_true")
    ap.add_argument("--budget-hours", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs/g1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"pair": args.pair, "dtype": args.dtype, "commit": git_commit(), "checks": {}}

    debug_rows = load_jsonl(args.debug)
    src = args.data_dir / args.auroc_source
    auroc_rows = pick_auroc_set(src, args.n_auroc, args.seed) if src.exists() else []
    if not auroc_rows:
        print(f"[CẢNH BÁO] Không thấy {src}: bỏ qua bước AUROC.")
    rows = debug_rows + [r for r in auroc_rows if r["sample_id"] not in {d["sample_id"] for d in debug_rows}]

    # 1-3. Lượt fp16
    # nạp + warmup có dự phòng (giảm batch / eager / đổi cách đặt) như extract_features.py
    ex, batch_size = build_extractor(PAIRS[args.pair], dtype=args.dtype, max_length=args.max_length,
                                     placement=args.placement, batch_size=args.batch_size, attn=args.attn)
    report["meta"] = {**ex.meta(), "batch_size": batch_size}
    direct: Dict[str, Dict[str, torch.Tensor]] = {}
    cached: Dict[str, Dict[str, Any]] = {}
    nonfinite = 0
    oom_docs = []
    for b in range(0, len(rows), batch_size):
        batch = rows[b : b + batch_size]
        for r, o in zip(batch, ex.extract_batch_safe([r["full_text"] for r in batch])):
            if o is None:  # bài đơn lẻ vẫn OOM: loại khỏi G1, ghi vào báo cáo
                oom_docs.append(r["sample_id"])
                continue
            direct[r["sample_id"]] = o["feats"]
            cached[r["sample_id"]] = make_entry(r["full_text"], o["feats"], o["offsets"], o["n_tokens_full"], o["truncated"])
            nonfinite += int(o["nonfinite"] > 0)
        print(f"  fp16: {min(b + batch_size, len(rows))}/{len(rows)}", flush=True)
    if oom_docs:
        print(f"[CẢNH BÁO] {len(oom_docs)} bài OOM bị loại khỏi G1: {oom_docs}", flush=True)
        report["oom_docs"] = oom_docs
        rows = [r for r in rows if r["sample_id"] in cached]
        debug_rows = [r for r in debug_rows if r["sample_id"] in cached]
        auroc_rows = [r for r in auroc_rows if r["sample_id"] in cached]
    tps = ex.stats["tokens"] / max(ex.stats["seconds"], 1e-9)
    report["tokens_per_second"] = tps
    report["checks"]["no_nonfinite_fp16"] = {"pass": nonfinite == 0, "docs_with_nan_inf": nonfinite, "n_docs": len(rows)}
    if args.max_length:
        trunc = sum(bool(c["truncated"]) for c in cached.values())
        report["truncated_docs"] = trunc

    def feats_as_entry(f: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.double() for k, v in f.items()}

    spread = score_spread([cached[s] for s in cached])  # độ phân tán điểm giữa các bài (fp16, ~116 bài)
    report["checks"]["cache_vs_direct_lt_1e-2"] = error_check(
        [score_errors(cached[s], feats_as_entry(direct[s])) for s in cached], spread)

    # 6. Ước lượng thời gian (đếm token bằng tokenizer, chỉ CPU)
    tok, prefix_id = ex.tokenizer, ex.prefix_id
    ex.close()
    del ex
    gc.collect()

    def count_tokens(files: List[str]) -> int:
        total = 0
        for rel in files:
            p = args.data_dir / rel
            if p.exists():
                for r in load_jsonl(p):
                    total += len(tokenize_text(tok, r["full_text"], args.max_length, prefix_id).target_offsets)
        return total

    tok_main, tok_st3 = count_tokens(CORE_CALIB_ST12), count_tokens(ST3)
    est_main, est_st3 = tok_main / tps / 3600, tok_st3 / tps / 3600
    report["estimate_hours"] = {"core_calib_st1_st2": est_main, "st3": est_st3, "tokens_main": tok_main, "tokens_st3": tok_st3}
    report["checks"]["estimate_le_budget"] = {"pass": 0 < est_main <= args.budget_hours, "hours": est_main,
                                               "budget_hours": args.budget_hours}

    def write_report() -> None:
        report["G1_pass"] = all(c["pass"] for c in report["checks"].values())
        (args.out / "g1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    write_report()

    # 5. AUROC (chỉ trên bài có điểm hữu hạn; số bài bị loại được ghi lại)
    if auroc_rows:
        try:
            aurocs, dropped = {}, {}
            for name, fn in DETECTORS.items():
                pairs = [(fn(cached[r["sample_id"]]), r["doc_label"]) for r in auroc_rows]
                ok = [(s, y) for s, y in pairs if math.isfinite(s)]
                dropped[name] = len(pairs) - len(ok)
                aurocs[name] = auroc([s for s, _ in ok], [y for _, y in ok])
            report["auroc"] = aurocs
            report["auroc_n"] = {"n": len(auroc_rows), "positives": sum(r["doc_label"] for r in auroc_rows),
                                 "dropped_nonfinite": dropped}
            report["checks"]["binoculars_auroc_gt_0.8"] = {"pass": aurocs["binoculars"] > 0.8, "auroc": aurocs["binoculars"]}
        except Exception as exc:
            report["checks"]["binoculars_auroc_gt_0.8"] = {"pass": False, "error": repr(exc)}
    else:
        report["checks"]["binoculars_auroc_gt_0.8"] = {"pass": False, "error": f"không có {src}"}

    write_report()  # ghi trước bước fp32 (bước dễ OOM nhất)

    # 4. fp32
    if not args.skip_fp32:
        try:
            t0 = time.time()
            texts = [r["full_text"] for r in debug_rows]
            ref = fp32_reference(args.pair, texts, args.max_length, tok, prefix_id)
            errs = [score_errors(cached[r["sample_id"]], feats_as_entry(f32)) for r, f32 in zip(debug_rows, ref)]
            report["checks"]["fp16_cache_vs_fp32_lt_1e-2"] = {**error_check(errs, spread), "seconds": time.time() - t0}
        except Exception as exc:  # OOM... -> ghi nhận là FAIL của riêng bước này, giữ phần còn lại của báo cáo
            report["checks"]["fp16_cache_vs_fp32_lt_1e-2"] = {"pass": False, "error": repr(exc)}

    report["complete"] = True  # run_tv2_pipeline.sh chỉ dùng lại báo cáo có cờ này (lượt G1 chạy hết)
    write_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nG1:", "PASS" if report["G1_pass"] else "FAIL", "->", args.out / "g1_report.json")


if __name__ == "__main__":
    main()
