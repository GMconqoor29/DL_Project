"""(P1) Phân loại Doc-level bằng QLoRA `Qwen/Qwen2.5-1.5B` (TV2; plan mục 5 — TV2, Tuần 3–4).

4-bit NF4, LoRA r=16, alpha=32 trên mọi lớp chiếu attention + MLP, đầu phân loại 2 lớp huấn luyện đầy đủ.
Chọn checkpoint theo AUROC trên Val core; xuất file dự đoán C3 cho các tập `--predict`.
Lưu ý (plan 1.3): detector họ Qwen có lợi thế in-domain với dữ liệu sinh bởi Qwen/Sailor2 => chỉ xếp hạng
trên phần OOD của Test.

    # chạy thử trên CPU với model nhỏ, không 4-bit (bắt buộc trước khi lên GPU)
    python scripts/train_qlora.py --model Qwen/Qwen2.5-0.5B --no-4bit --train data/sample_debug.jsonl \
        --val data/sample_debug.jsonl --predict data/sample_debug.jsonl --epochs 1 --max-length 256 --out runs/qlora_debug

    # GPU
    python scripts/train_qlora.py --out runs/qlora_qwen15b
"""

from __future__ import annotations

import argparse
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

from src.features.io_utils import git_commit, load_jsonl, split_name, write_jsonl  # noqa: E402
from src.models.thresholds import auroc  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_model(args: argparse.Namespace):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    kwargs: Dict[str, Any] = {"num_labels": 2}
    use_cuda = torch.cuda.is_available()
    # bf16 thật chỉ có từ Ampere (sm80); Turing (T4, 2070) báo "supported" do giả lập nhưng rất chậm
    compute_dtype = torch.bfloat16 if use_cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if not args.no_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kwargs)
    model.config.pad_token_id = tok.pad_token_id
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                      task_type="SEQ_CLS", target_modules=LORA_TARGETS)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if args.no_4bit and use_cuda:
        model = model.to("cuda")
    return model, tok, compute_dtype


def batches(rows: List[Dict], bs: int, shuffle: bool, seed: int):
    idx = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [rows[j] for j in idx[i : i + bs]]


@torch.no_grad()
def predict(model, tok, rows: List[Dict], args, compute_dtype) -> List[float]:
    model.eval()
    dev = next(model.parameters()).device
    out: List[float] = []
    for b in batches(rows, args.eval_batch_size, False, 0):
        enc = tok([r["full_text"] for r in b], truncation=True, max_length=args.max_length, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev.type, dtype=compute_dtype, enabled=dev.type == "cuda"):
            logits = model(**enc).logits.float()
        out.extend(torch.softmax(logits, -1)[:, 1].tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--train", type=Path, default=PROJECT_ROOT / "data/processed/train.jsonl")
    ap.add_argument("--val", type=Path, default=PROJECT_ROOT / "data/processed/val.jsonl")
    ap.add_argument("--predict", nargs="*", type=Path, default=None,
                    help="Các file cần xuất C3 (mặc định: val, test, val_calib, test_calib, 3 stress)")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs/qlora_qwen15b")
    ap.add_argument("--preds-dir", type=Path, default=PROJECT_ROOT / "preds")
    ap.add_argument("--name", default="qlora-qwen15b")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=0, help="Đánh giá Val mỗi N bước tối ưu (0 = cuối epoch)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = load_jsonl(args.train), load_jsonl(args.val)
    model, tok, compute_dtype = build_model(args)
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_rows) / (args.batch_size * args.grad_accum))
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1 - s / max(total, 1)))
    use_scaler = dev.type == "cuda" and compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best, step, log = -1.0, 0, []
    yv = [r["doc_label"] for r in val_rows]

    def evaluate() -> float:
        nonlocal best
        a = auroc(predict(model, tok, val_rows, args, compute_dtype), yv)
        log.append({"step": step, "val_auroc": a, "time": time.time()})
        print(f"  [val] step {step}: AUROC {a:.4f}", flush=True)
        if a > best:
            best = a
            model.save_pretrained(args.out / "best")
            tok.save_pretrained(args.out / "best")
        model.train()
        return a

    model.train()
    for ep in range(args.epochs):
        opt.zero_grad()
        for i, b in enumerate(batches(train_rows, args.batch_size, True, args.seed + ep)):
            enc = tok([r["full_text"] for r in b], truncation=True, max_length=args.max_length, padding=True, return_tensors="pt").to(dev)
            labels = torch.tensor([r["doc_label"] for r in b], device=dev)
            with torch.autocast(device_type=dev.type, dtype=compute_dtype, enabled=dev.type == "cuda"):
                logits = model(**enc).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_accum == 0 or (i + 1) * args.batch_size >= len(train_rows):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"ep {ep} step {step}/{total} loss {loss.item() * args.grad_accum:.4f}", flush=True)
                if args.eval_every and step % args.eval_every == 0:
                    evaluate()
        evaluate()

    # nạp lại adapter tốt nhất (theo Val AUROC) rồi xuất C3
    del opt
    if not (args.out / "best").exists():
        sys.exit("Không có checkpoint tốt nhất (Val AUROC NaN? Val cần đủ 2 lớp).")
    model.load_adapter(str(args.out / "best"), adapter_name="best")
    model.set_adapter("best")
    files = args.predict or [PROJECT_ROOT / "data" / p for p in (
        "processed/val.jsonl", "processed/test.jsonl", "calib/val_calib.jsonl", "calib/test_calib.jsonl",
        "stress_test/test_vtp_domain.jsonl", "stress_test/test_iccies_commercial.jsonl",
        "stress_test/test_rewriting_robustness.jsonl")]
    for f in files:
        if not Path(f).exists():
            print(f"[bỏ qua] {f}")
            continue
        rows = load_jsonl(f)
        scores = predict(model, tok, rows, args, compute_dtype)
        write_jsonl(args.preds_dir / f"{args.name}_{split_name(f)}.jsonl",
                    [{"sample_id": r["sample_id"], "doc_score": s, "sent_probs": None, "b_hat": None} for r, s in zip(rows, scores)])
        print(f"[C3] {split_name(f)}: {len(rows)} bài")
    (args.out / "train_log.json").write_text(json.dumps({"best_val_auroc": best, "log": log, "args": {k: str(v) for k, v in vars(args).items()},
                                                         "commit": git_commit()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
