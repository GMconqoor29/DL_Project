"""Trích đặc trưng token từ một cặp LLM observer (M1) / performer (M2) theo hợp đồng C2.

- `PAIRS`: cấu hình các cặp model (PhoGPT-4B chính, Qwen-0.5B cho bản Lite, Qwen-1.5B dự phòng G1).
- `PairExtractor`: nạp 2 model (mỗi model 1 GPU nếu có 2 GPU), chạy theo batch, rút gọn logits thành
  đặc trưng ngay trên GPU rồi giải phóng (không bao giờ giữ logits đầy đủ).
- `token_features_from_logits`: công thức dùng chung (cũng được G1 dùng để so fp16 với fp32).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class PairConfig:
    name: str
    observer: str  # M1
    performer: str  # M2
    trust_remote_code: bool = False
    # token đặt trước văn bản để token đầu tiên của văn bản cũng được chấm điểm
    # "bos" = dùng tokenizer.bos_token; chuỗi khác = token cụ thể; None = không thêm (bỏ token đầu)
    prefix_token: Optional[str] = "bos"
    notes: str = ""


PAIRS: Dict[str, PairConfig] = {
    "phogpt4b": PairConfig(
        name="phogpt4b",
        observer="vinai/PhoGPT-4B",
        performer="vinai/PhoGPT-4B-Chat",
        trust_remote_code=True,
        prefix_token="bos",
        notes="Cặp chính (plan 3.9 / 4.1). Kiến trúc MPT, cần trust_remote_code.",
    ),
    "qwen05b": PairConfig(
        name="qwen05b",
        observer="Qwen/Qwen2.5-0.5B",
        performer="Qwen/Qwen2.5-0.5B-Instruct",
        prefix_token="<|endoftext|>",
        notes="Bản Lite (demo CPU). Qwen không có BOS nên dùng <|endoftext|> làm token mở đầu.",
    ),
    "qwen15b": PairConfig(
        name="qwen15b",
        observer="Qwen/Qwen2.5-1.5B",
        performer="Qwen/Qwen2.5-1.5B-Instruct",
        prefix_token="<|endoftext|>",
        notes="Dự phòng nếu G1 thất bại với PhoGPT.",
    ),
}

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


# ----------------------------------------------------------------------------------------------------------
# Công thức
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def token_features_from_logits(
    logits1: torch.Tensor, logits2: torch.Tensor, targets: torch.Tensor, chunk: int = 256
) -> Dict[str, torch.Tensor]:
    """logits1/logits2: (T, V) tại vị trí t dự đoán targets[t]; trả về các tensor (T,) float32 / int64.

    Tính theo từng khúc `chunk` token để giới hạn bộ nhớ (vocab Qwen ~151k).
    """
    V = min(logits1.shape[-1], logits2.shape[-1])  # vocab có thể được pad khác nhau giữa 2 model
    if targets.numel() and int(targets.max()) >= V:
        raise ValueError(f"token id {int(targets.max())} >= vocab chung {V}")
    floor = -1e4  # chặn -inf (logit bị mask) để p * log p = 0 thay vì NaN
    out: Dict[str, List[torch.Tensor]] = {k: [] for k in ("logp_M1", "logp_M2", "xent_12", "ent_1", "ent_2", "var_1", "rank_M2")}
    dev = logits2.device
    for s in range(0, targets.shape[0], chunk):
        tgt = targets[s : s + chunk].to(dev).unsqueeze(-1)
        l1 = logits1[s : s + chunk, :V].to(dev, torch.float32)
        l2 = logits2[s : s + chunk, :V].to(dev, torch.float32)
        lp1 = torch.log_softmax(l1, dim=-1).clamp_min(floor)
        lp2 = torch.log_softmax(l2, dim=-1).clamp_min(floor)
        del l1, l2
        p1 = lp1.exp()
        ent_1 = -(p1 * lp1).sum(-1)
        # var = sum_v p (log p - mu)^2 với mu = -ent_1 (dạng chính xác, không trừ hai số lớn)
        var_1 = (p1 * (lp1 + ent_1.unsqueeze(-1)).square()).sum(-1)
        xent_12 = -(p1 * lp2).sum(-1)
        del p1
        p2 = lp2.exp()
        ent_2 = -(p2 * lp2).sum(-1)
        del p2
        logp_M1 = lp1.gather(-1, tgt).squeeze(-1)
        tgt_lp2 = lp2.gather(-1, tgt)
        logp_M2 = tgt_lp2.squeeze(-1)
        rank_M2 = (lp2 > tgt_lp2).sum(-1) + 1
        del lp1, lp2
        for k, v in (("logp_M1", logp_M1), ("logp_M2", logp_M2), ("xent_12", xent_12), ("ent_1", ent_1),
                     ("ent_2", ent_2), ("var_1", var_1), ("rank_M2", rank_M2)):
            out[k].append(v.cpu())
    return {k: torch.cat(v) if v else torch.zeros(0) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------------------
# Tokenize
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Tokenized:
    input_ids: List[int]  # gồm cả token mở đầu (nếu có)
    target_offsets: List[Tuple[int, int]]  # offsets của các token được chấm (= input_ids[1:])
    n_tokens_full: int
    truncated: bool


def resolve_prefix_id(tokenizer: Any, prefix_token: Optional[str]) -> Optional[int]:
    if prefix_token is None:
        return None
    if prefix_token == "bos":
        if tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer không có bos_token; đặt prefix_token cụ thể hoặc None trong PAIRS")
        return tokenizer.bos_token_id
    tid = tokenizer.convert_tokens_to_ids(prefix_token)
    if tid is None or tid == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer không có token mở đầu {prefix_token!r}")
    return tid


def tokenize_text(tokenizer: Any, text: str, max_length: int, prefix_id: Optional[int]) -> Tokenized:
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Cần fast tokenizer để có offset_mapping (char_offsets của C2).")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: List[int] = list(enc["input_ids"])
    offsets: List[Tuple[int, int]] = [tuple(o) for o in enc["offset_mapping"]]
    n_full = len(ids)
    budget = max_length - (1 if prefix_id is not None else 0)
    truncated = len(ids) > budget
    ids, offsets = ids[:budget], offsets[:budget]
    if prefix_id is not None:
        return Tokenized([prefix_id] + ids, offsets, n_full, truncated)
    # không có token mở đầu: token đầu tiên không được chấm điểm
    return Tokenized(ids, offsets[1:], n_full, truncated)


# ----------------------------------------------------------------------------------------------------------
# Nạp model & chạy
# ----------------------------------------------------------------------------------------------------------
def load_causal_lm(name: str, dtype: torch.dtype, device: str, trust_remote_code: bool,
                   device_map: Optional[Any] = None, max_memory: Optional[Dict[Any, str]] = None) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    if hasattr(config, "init_device") and device_map is None:  # MPT / PhoGPT (theo README của PhoGPT)
        config.init_device = device
    if hasattr(config, "attn_config") and isinstance(config.attn_config, dict):
        config.attn_config["attn_impl"] = "torch"  # T4 không có flash-attn / triton phù hợp
    kwargs: Dict[str, Any] = dict(config=config, torch_dtype=dtype, trust_remote_code=trust_remote_code)
    kwargs["device_map"] = device_map if device_map is not None else {"": device}
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model


def pick_devices() -> Tuple[str, str]:
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return ("cuda:0", "cuda:1") if n >= 2 else ("cuda:0", "cuda:0")
    return ("cpu", "cpu")


def gpu_free_gib() -> Dict[int, float]:
    return {i: torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())}


def resolve_placement(placement: str) -> str:
    """two-gpu: M1 -> cuda:0, M2 -> cuda:1 (Kaggle 2xT4).  shared: M1 trọn trên cuda:0, M2 chia layer
    qua phần còn trống của các GPU (máy có 2 GPU lệch dung lượng, ví dụ 12GB + 8GB).  single: cả hai trên
    một thiết bị (CPU hoặc 1 GPU đủ lớn)."""
    if placement != "auto":
        return placement
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return "single"
    smallest = min(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
    return "two-gpu" if smallest / 2**30 >= 14 else "shared"


def check_same_tokenizer(tok1: Any, tok2: Any) -> None:
    v1, v2 = tok1.get_vocab(), tok2.get_vocab()
    if v1 != v2:
        diff = len(set(v1.items()) ^ set(v2.items()))
        raise RuntimeError(f"Observer và performer có vocab khác nhau ({diff} mục lệch) — không dùng chung token được.")


@dataclass
class PairExtractor:
    pair: PairConfig
    dtype: str = "float16"
    max_length: int = 1024
    devices: Optional[Tuple[str, str]] = None
    placement: str = "auto"
    reserve_gib: Tuple[float, float] = (1.5, 0.8)  # chừa cho activation/logits trên cuda:0, cuda:1 (shared)
    stats: Dict[str, float] = field(default_factory=lambda: {"tokens": 0, "seconds": 0.0, "docs": 0, "nonfinite_docs": 0})

    def __post_init__(self) -> None:
        from transformers import AutoTokenizer

        self.devices = self.devices or pick_devices()
        tc = self.pair.trust_remote_code
        self.tokenizer = AutoTokenizer.from_pretrained(self.pair.observer, trust_remote_code=tc, use_fast=True)
        tok2 = AutoTokenizer.from_pretrained(self.pair.performer, trust_remote_code=tc, use_fast=True)
        check_same_tokenizer(self.tokenizer, tok2)
        self.prefix_id = resolve_prefix_id(self.tokenizer, self.pair.prefix_token)
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        dt = DTYPES[self.dtype]
        self.placement = resolve_placement(self.placement)
        if self.placement == "single":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            self.devices = (dev, dev)
        if self.placement in ("two-gpu", "single"):
            self.m1 = load_causal_lm(self.pair.observer, dt, self.devices[0], tc)
            self.m2 = load_causal_lm(self.pair.performer, dt, self.devices[1], tc)
        elif self.placement == "shared":
            self.devices = ("cuda:0", "auto")
            self.m1 = load_causal_lm(self.pair.observer, dt, "cuda:0", tc)
            gc.collect()
            torch.cuda.empty_cache()
            free = gpu_free_gib()
            max_memory: Dict[Any, str] = {
                i: f"{max(g - (self.reserve_gib[0] if i == 0 else self.reserve_gib[1]), 0):.2f}GiB" for i, g in free.items()}
            max_memory["cpu"] = "24GiB"  # chỉ dùng khi GPU không đủ (chậm hơn, có cảnh báo)
            self.m2 = load_causal_lm(self.pair.performer, dt, "cuda:0", tc, device_map="auto", max_memory=max_memory)
            placed = sorted(set(map(str, getattr(self.m2, "hf_device_map", {}).values())))
            print(f"[shared] M2 device_map: {placed} (max_memory={max_memory})", flush=True)
            if any(p in ("cpu", "disk") for p in placed):
                print("[CẢNH BÁO] Một phần M2 nằm trên CPU/disk: sẽ chậm. Cân nhắc giảm batch hoặc dùng máy khác.", flush=True)
        else:
            raise ValueError(f"placement không hợp lệ: {self.placement}")

    def meta(self) -> Dict[str, Any]:
        import transformers

        return {
            "pair": self.pair.name,
            "observer": self.pair.observer,
            "performer": self.pair.performer,
            "dtype": self.dtype,
            "max_length": self.max_length,
            "prefix_token": self.pair.prefix_token,
            "prefix_id": self.prefix_id,
            "placement": self.placement,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def warmup(self, batch_size: int) -> None:
        """Chạy 1 batch dài nhất (batch_size x max_length) để lộ OOM ngay từ đầu, không phải cuối split."""
        word = "Việt Nam " * self.max_length
        self.extract_batch([word] * batch_size)
        self.stats.update({"tokens": 0, "seconds": 0.0, "docs": 0, "nonfinite_docs": 0})

    def close(self) -> None:
        del self.m1, self.m2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _logits(self, model: Any, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        dev = model.get_input_embeddings().weight.device
        return model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).logits

    @torch.no_grad()
    def extract_batch(self, texts: Sequence[str]) -> List[Dict[str, Any]]:
        """Trả về list kết quả, mỗi phần tử: {"feats": {...(L,)}, "offsets", "n_tokens_full", "truncated", "nonfinite"}."""
        t0 = time.time()
        toks = [tokenize_text(self.tokenizer, t, self.max_length, self.prefix_id) for t in texts]
        T = max(len(t.input_ids) for t in toks)
        ids = torch.full((len(toks), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(toks), T), dtype=torch.long)
        for i, t in enumerate(toks):  # pad bên phải
            ids[i, : len(t.input_ids)] = torch.tensor(t.input_ids)
            mask[i, : len(t.input_ids)] = 1
        logits1 = self._logits(self.m1, ids, mask)
        logits2 = self._logits(self.m2, ids, mask)
        results = []
        for i, t in enumerate(toks):
            n = len(t.input_ids)
            l1, l2 = logits1[i, : n - 1], logits2[i, : n - 1]
            # NaN hoặc +inf là tràn số; -inf là logit bị mask (hợp lệ)
            nonfinite = sum(int((torch.isnan(x) | torch.isposinf(x)).any()) for x in (l1, l2))
            feats = token_features_from_logits(l1, l2, ids[i, 1:n])
            results.append({"feats": feats, "offsets": t.target_offsets, "n_tokens_full": t.n_tokens_full,
                            "truncated": t.truncated, "nonfinite": nonfinite})
            self.stats["tokens"] += n - 1
            self.stats["nonfinite_docs"] += int(nonfinite > 0)
        del logits1, logits2
        self.stats["docs"] += len(texts)
        self.stats["seconds"] += time.time() - t0
        return results
