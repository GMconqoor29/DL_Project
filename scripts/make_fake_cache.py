"""Sinh cache GIẢ đúng hợp đồng C2 cho `data/sample_debug.jsonl` — để TV3 (Hybrid) và TV4 (SeqXGPT) viết code
đọc cache trước khi có cache thật. Giá trị đặc trưng là ngẫu nhiên (có chênh nhẹ giữa câu Người và câu AI để
pipeline học được "gì đó"), còn `char_offsets` lấy từ tokenizer thật nên căn token -> câu là đúng.

    python scripts/make_fake_cache.py                                   # tokenizer Qwen2.5 (nhẹ, công khai)
    python scripts/make_fake_cache.py --tokenizer whitespace            # không cần tải gì
    -> data/fake_cache/<pair>/sample_debug.pt
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.cache import make_entry, save_cache, token_sentence_index, validate_entry  # noqa: E402
from src.features.io_utils import load_jsonl, split_name  # noqa: E402


def whitespace_offsets(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/sample_debug.jsonl")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/fake_cache")
    ap.add_argument("--pair", default="fake")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B", help="Tên tokenizer HF, hoặc 'whitespace'")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    g = torch.Generator().manual_seed(args.seed)
    tok = None
    if args.tokenizer != "whitespace":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)

    rows = load_jsonl(args.input)
    samples = {}
    for r in rows:
        text = r["full_text"]
        if tok is not None:
            offsets = [tuple(o) for o in tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        else:
            offsets = whitespace_offsets(text)
        n_full = len(offsets)
        offsets = offsets[: args.max_length - 1]
        L = len(offsets)
        sent = token_sentence_index(offsets, r["sentence_char_spans"])
        is_ai = torch.tensor([r["sentence_labels"][j] for j in sent], dtype=torch.float32)
        noise = lambda: torch.randn(L, generator=g)  # noqa: E731
        ent_1 = (2.5 - 0.8 * is_ai + 0.5 * noise()).clamp_min(0.05)
        ent_2 = (2.3 - 0.8 * is_ai + 0.5 * noise()).clamp_min(0.05)
        logp_M1 = -(ent_1 * (1 - 0.3 * is_ai) + 0.7 * noise().abs())
        logp_M2 = -(ent_2 * (1 - 0.3 * is_ai) + 0.7 * noise().abs())
        feats = {
            "logp_M1": logp_M1,
            "logp_M2": logp_M2,
            "ent_1": ent_1,
            "ent_2": ent_2,
            "xent_12": ent_1 + 0.3 + 0.2 * noise().abs(),
            "var_1": (1.5 + 0.5 * noise()).clamp_min(0.01),
            "rank_M2": (logp_M2.neg().exp().clamp(1, 5e4)).round().to(torch.int32),
        }
        entry = make_entry(text, feats, offsets, n_full, n_full > L)
        errs = validate_entry(entry, text)
        assert not errs, (r["sample_id"], errs)
        samples[r["sample_id"]] = entry

    out = args.out_dir / args.pair / f"{split_name(args.input)}.pt"
    meta = {"pair": args.pair, "observer": "FAKE", "performer": "FAKE", "dtype": "float16",
            "max_length": args.max_length, "tokenizer": args.tokenizer, "fake": True}
    save_cache(out, samples, meta)
    print(f"Đã ghi cache giả {len(samples)} bài -> {out}")


if __name__ == "__main__":
    main()
