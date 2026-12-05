"""Trích đặc trưng token từ một cặp LLM observer (M1) / performer (M2) theo hợp đồng C2.

- `PAIRS`: cấu hình các cặp model (PhoGPT-4B chính, Qwen-0.5B cho bản Lite, Qwen-1.5B dự phòng G1).
- `PairExtractor`: nạp 2 model (mỗi model 1 GPU nếu có 2 GPU), chạy theo batch, rút gọn logits thành
  đặc trưng ngay trên GPU rồi giải phóng (không bao giờ giữ logits đầy đủ).
- `token_features_from_logits`: công thức dùng chung (cũng được G1 dùng để so fp16 với fp32).
- `extract_sequential`: nạp từng model một (float32), dùng cho tham chiếu fp32 của G1 và trích lại bài bị
  NaN/Inf ở fp16.
- `build_extractor`: nạp + warmup có phương án dự phòng (giảm batch khi OOM, attention eager, đổi cách đặt
  model) để pipeline không dừng vì một cấu hình phần cứng không hợp.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
        raise ValueError("Cần fast tokenizer để có offset_mapping (char_offsets của C2).")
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
_SDPA_CONFIGURED = False


def configure_sdpa_for_mixed_gpus() -> bool:
    """Tắt backend FlashAttention/cuDNN của SDPA khi có >= 2 GPU và ít nhất một GPU trước Ampere (sm < 8.0).

    PyTorch chọn backend SDPA theo khả năng của GPU *hiện hành* (cuda:0), không theo GPU chứa tensor. Khi một
    model bị chia layer sang GPU cũ (ví dụ cuda:0 = RTX 4070 Ada, cuda:1 = RTX 2070 Turing), lớp nằm trên
    cuda:1 bị gửi tới kernel flash và lỗi "FlashAttention only supports Ampere GPUs or newer". Backend
    mem-efficient / math vẫn chạy trên mọi GPU và cho cùng kết quả (khác biệt chỉ ở mức làm tròn fp16).
    """
    global _SDPA_CONFIGURED
    if _SDPA_CONFIGURED or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    if all(c >= (8, 0) for c in caps):
        return False
    torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    _SDPA_CONFIGURED = True
    print(f"[sdpa] GPU lẫn thế hệ {caps}: tắt backend flash/cuDNN, dùng mem-efficient/math", flush=True)
    return True


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_causal_lm(name: str, dtype: torch.dtype, device: str, trust_remote_code: bool,
                   device_map: Optional[Any] = None, max_memory: Optional[Dict[Any, str]] = None,
                   attn: str = "sdpa") -> Any:
    """attn: "sdpa" (mặc định của transformers) hoặc "eager" (dự phòng, chạy được ở mọi nơi). Model
    trust_remote_code (PhoGPT/MPT) dùng attn_config["attn_impl"]="torch" của riêng nó nên bỏ qua `attn`."""
    from transformers import AutoConfig, AutoModelForCausalLM

    configure_sdpa_for_mixed_gpus()
    config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    if hasattr(config, "init_device") and device_map is None:  # MPT / PhoGPT (theo README của PhoGPT)
        config.init_device = device
    if hasattr(config, "attn_config") and isinstance(config.attn_config, dict):
        config.attn_config["attn_impl"] = "torch"  # T4 không có flash-attn / triton phù hợp
    kwargs: Dict[str, Any] = dict(config=config, torch_dtype=dtype, trust_remote_code=trust_remote_code)
    if not trust_remote_code:
        kwargs["attn_implementation"] = attn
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
    """two-gpu: M1 -> cuda:0, M2 -> cuda:1 (Kaggle 2xT4).  shared: M1 trọn trên cuda:0, M2 lấp phần còn
    trống của cuda:0 trước rồi mới tràn sang cuda:1 (máy có 2 GPU lệch dung lượng, ví dụ 12GB + 8GB).  single: cả hai trên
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
        raise ValueError(f"Observer và performer có vocab khác nhau ({diff} mục lệch) — không dùng chung token được.")


def load_pair_tokenizer(pair: PairConfig) -> Tuple[Any, Optional[int]]:
    """Tokenizer chung của cặp (kiểm tra M1/M2 cùng vocab) và id token mở đầu."""
    from transformers import AutoTokenizer

    tc = pair.trust_remote_code
    tok = AutoTokenizer.from_pretrained(pair.observer, trust_remote_code=tc, use_fast=True)
    tok2 = AutoTokenizer.from_pretrained(pair.performer, trust_remote_code=tc, use_fast=True)
    check_same_tokenizer(tok, tok2)
    return tok, resolve_prefix_id(tok, pair.prefix_token)


@dataclass
class PairExtractor:
    pair: PairConfig
    dtype: str = "float16"
    max_length: int = 1024
    devices: Optional[Tuple[str, str]] = None
    placement: str = "auto"
    attn: str = "sdpa"
    reserve_gib: Tuple[float, float] = (1.5, 0.8)  # chừa cho activation/logits trên cuda:0, cuda:1 (shared)
    stats: Dict[str, float] = field(default_factory=lambda: {"tokens": 0, "seconds": 0.0, "docs": 0, "nonfinite_docs": 0})

    def __post_init__(self) -> None:
        self.devices = self.devices or pick_devices()
        tc = self.pair.trust_remote_code
        self.tokenizer, self.prefix_id = load_pair_tokenizer(self.pair)
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        dt = DTYPES[self.dtype]
        self.placement = resolve_placement(self.placement)
        if self.placement == "single":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            self.devices = (dev, dev)
        if self.placement in ("two-gpu", "single"):
            if self.placement == "two-gpu" and (not torch.cuda.is_available() or torch.cuda.device_count() < 2):
                raise ValueError("placement two-gpu cần >= 2 GPU")
            self.m1 = load_causal_lm(self.pair.observer, dt, self.devices[0], tc, attn=self.attn)
            self.m2 = load_causal_lm(self.pair.performer, dt, self.devices[1], tc, attn=self.attn)
        elif self.placement == "shared":
            if not torch.cuda.is_available():
                raise ValueError("placement shared cần GPU")
            self.devices = ("cuda:0", "auto")
            self.m1 = load_causal_lm(self.pair.observer, dt, "cuda:0", tc, attn=self.attn)
            gc.collect()
            torch.cuda.empty_cache()
            free = gpu_free_gib()
            max_memory: Dict[Any, str] = {
                i: f"{max(g - (self.reserve_gib[0] if i == 0 else self.reserve_gib[1]), 0):.2f}GiB" for i, g in free.items()}
            max_memory["cpu"] = "24GiB"  # chỉ dùng khi GPU không đủ (chậm hơn, có cảnh báo)
            # "sequential": lấp cuda:0 trước — model nhỏ nằm trọn một GPU, không bị chia đều qua 2 GPU như "auto"
            self.m2 = load_causal_lm(self.pair.performer, dt, "cuda:0", tc, device_map="sequential",
                                     max_memory=max_memory, attn=self.attn)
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
            "attn": self.attn,
            # str(): torch.__version__ là TorchVersion, torch.load(weights_only=True) không đọc lại được
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
        }

    def warmup(self, batch_size: int) -> None:
        """Chạy 1 batch dài nhất (batch_size x max_length) để lộ OOM ngay từ đầu, không phải cuối split."""
        word = "Việt Nam " * self.max_length
        self.extract_batch([word] * batch_size)
        self.stats.update({"tokens": 0, "seconds": 0.0, "docs": 0, "nonfinite_docs": 0})

    def close(self) -> None:
        for name in ("m1", "m2"):
            if hasattr(self, name):
                delattr(self, name)
        free_cuda()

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
            nonfinite = sum(int(_nonfinite(x)) for x in (l1, l2))
            feats = token_features_from_logits(l1, l2, ids[i, 1:n])
            results.append({"feats": feats, "offsets": t.target_offsets, "n_tokens_full": t.n_tokens_full,
                            "truncated": t.truncated, "nonfinite": nonfinite})
            self.stats["tokens"] += n - 1
            self.stats["nonfinite_docs"] += int(nonfinite > 0)
        del logits1, logits2
        self.stats["docs"] += len(texts)
        self.stats["seconds"] += time.time() - t0
        return results

    def extract_batch_safe(self, texts: Sequence[str]) -> List[Optional[Dict[str, Any]]]:
        """Như `extract_batch` nhưng khi CUDA OOM thì chia đôi batch và thử lại; một bài đơn lẻ vẫn OOM (sau khi
        dọn bộ nhớ và thử lại 1 lần) thì trả về None ở vị trí đó thay vì làm dừng cả lượt trích."""
        try:
            return self.extract_batch(texts)
        except torch.cuda.OutOfMemoryError:
            pass  # dọn bộ nhớ ngoài khối except (traceback trong khối except còn giữ tensor)
        free_cuda()
        if len(texts) > 1:
            mid = len(texts) // 2
            print(f"    [OOM] batch {len(texts)} -> chia đôi", flush=True)
            return self.extract_batch_safe(texts[:mid]) + self.extract_batch_safe(texts[mid:])
        try:
            return self.extract_batch(texts)
        except torch.cuda.OutOfMemoryError:
            pass
        free_cuda()
        return [None]


def _nonfinite(x: torch.Tensor) -> bool:
    """NaN hoặc +inf là tràn số; -inf là logit bị mask (hợp lệ)."""
    return bool((torch.isnan(x) | torch.isposinf(x)).any())


@torch.no_grad()
def extract_sequential(pair: PairConfig, texts: Sequence[str], tokenizer: Any, prefix_id: Optional[int],
                       max_length: int, dtype: torch.dtype = torch.float32,
                       loader: Optional[Callable[[str], Any]] = None) -> List[Optional[Dict[str, Any]]]:
    """Trích từng bài, nạp LẦN LƯỢT M1 rồi M2 (mỗi lúc chỉ một model trong bộ nhớ, device_map="auto" qua mọi
    GPU rồi tràn sang CPU). Chậm nhưng chạy được ở float32 cho model 4B trên GPU nhỏ — dùng cho tham chiếu fp32
    của G1 và để trích lại ở fp32 các bài bị NaN/Inf (hoặc OOM) ở fp16. Kết quả cùng dạng `extract_batch`.

    Lưu ý PhoGPT (MPT): khi bị chia qua nhiều GPU, code của model tự chuyển hidden state cuối về device của
    `wte` trước khi nhân với embedding dùng chung (modeling_mpt.py: `out.to(self.transformer.wte.weight.device)`).
    Lỗi khi chạy một bài (OOM, lỗi kernel, token ngoài vocab, ...) không làm dừng cả lượt: vị trí đó trả về None
    (lỗi khi NẠP model vẫn raise). None nghĩa là "chưa có kết quả" (có thể chỉ là lỗi tạm thời), không phải "hỏng". Giữ logits fp32 của M1 cho mọi bài trong RAM => gọi theo từng khúc nhỏ.
    `loader(name) -> model` chỉ để test thay model thật.
    """
    if loader is None:
        def loader(name: str) -> Any:
            return load_causal_lm(name, dtype, "cpu", pair.trust_remote_code, device_map="auto")
    toks = [tokenize_text(tokenizer, t, max_length, prefix_id) for t in texts]
    def run(model: Any, ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids.to(model.get_input_embeddings().weight.device), use_cache=False).logits[0, :-1]

    logits1: List[Optional[Tuple[torch.Tensor, bool]]] = []
    m1 = loader(pair.observer)
    for i, t in enumerate(toks):
        failed = False
        try:
            lg = run(m1, torch.tensor([t.input_ids]))
            logits1.append((lg.float().cpu(), _nonfinite(lg)))
            del lg
        except Exception as exc:  # noqa: BLE001 — một bài lỗi không làm mất các bài khác
            print(f"    [tuần tự] bài {i} lỗi ở M1: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            logits1.append(None)
            failed = True
        if failed:  # dọn ngoài khối except (traceback trong except còn giữ activation)
            free_cuda()
    del m1
    free_cuda()
    m2 = loader(pair.performer)
    out: List[Optional[Dict[str, Any]]] = []
    for i, (t, r1) in enumerate(zip(toks, logits1)):
        if r1 is None:
            out.append(None)
            continue
        failed = False
        try:
            ids = torch.tensor([t.input_ids])
            l2 = run(m2, ids)
            feats = token_features_from_logits(r1[0], l2, ids[0, 1:])
            out.append({"feats": feats, "offsets": t.target_offsets, "n_tokens_full": t.n_tokens_full,
                        "truncated": t.truncated, "nonfinite": int(r1[1]) + int(_nonfinite(l2))})
            del l2
        except Exception as exc:  # noqa: BLE001
            print(f"    [tuần tự] bài {i} lỗi ở M2: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            out.append(None)
            failed = True
        if failed:
            free_cuda()
        logits1[i] = None  # giải phóng RAM dần
    del m2
    free_cuda()
    return out


# ----------------------------------------------------------------------------------------------------------
# Nạp có phương án dự phòng
# ----------------------------------------------------------------------------------------------------------
def placement_order(placement: str) -> List[str]:
    """Cách đặt model sẽ thử, theo thứ tự: cách được chọn trước, rồi các cách còn lại phù hợp với phần cứng."""
    first = resolve_placement(placement)
    if not torch.cuda.is_available():
        return ["single"]
    if torch.cuda.device_count() < 2:
        return [first] if first == "single" else [first, "single"]
    return [first] + [p for p in ("shared", "two-gpu", "single") if p != first]


def is_recoverable(exc: BaseException) -> bool:
    """Lỗi có thể hết khi đổi cấu hình (OOM, lỗi kernel/CUDA, backend attention). ValueError / ImportError /
    OSError (thiếu file, sai phiên bản thư viện, vocab lệch) là lỗi cấu hình: đổi phần cứng cũng không hết."""
    return isinstance(exc, RuntimeError) and not isinstance(exc, NotImplementedError)


def build_extractor(pair: PairConfig, *, dtype: str = "float16", max_length: int = 1024, placement: str = "auto",
                    batch_size: int = 4, attn: str = "sdpa", max_attempts: int = 8,
                    log: Callable[[str], None] = lambda m: print(m, flush=True)) -> Tuple[PairExtractor, int]:
    """Nạp cặp model và chạy warmup (batch dài nhất). Lỗi thì đổi cấu hình rồi thử lại, theo thứ tự:
      - CUDA OOM khi warmup     -> chia đôi batch (không nạp lại model), tới batch 1;
      - OOM ở batch 1/khi nạp   -> cách đặt model tiếp theo (`placement_order`);
      - lỗi kernel/CUDA khác    -> attention "eager" (nạp lại); vẫn lỗi -> cách đặt tiếp theo.
    Trả về (extractor, batch_size dùng được). Hết phương án thì raise RuntimeError kèm lỗi cuối cùng.
    """
    order = placement_order(placement)
    pi, cur_attn = 0, attn
    errors: List[str] = []  # chỉ giữ chuỗi: giữ exception (traceback -> frame -> model) sẽ không giải phóng VRAM
    for attempt in range(1, max_attempts + 1):
        pl, bs = order[pi], batch_size
        log(f"[nạp] lần {attempt}: placement={pl} attn={cur_attn} batch={bs}")
        ex: Optional[PairExtractor] = None
        failed, was_oom, msg = False, False, ""
        try:
            ex = PairExtractor(pair, dtype=dtype, max_length=max_length, placement=pl, attn=cur_attn)
            while True:
                oom = False
                try:
                    ex.warmup(bs)
                    log(f"[nạp] OK: placement={ex.placement} attn={cur_attn} batch={bs}")
                    return ex, bs
                except torch.cuda.OutOfMemoryError:
                    if bs == 1:
                        raise
                    oom = True
                if oom:  # ngoài khối except để traceback không giữ tensor khi dọn
                    free_cuda()
                    log(f"[nạp] OOM khi warmup ở batch {bs} -> thử batch {bs // 2}")
                    bs //= 2
        except Exception as exc:  # noqa: BLE001 — phân loại ngay dưới
            if not is_recoverable(exc):
                raise
            failed, was_oom = True, isinstance(exc, torch.cuda.OutOfMemoryError)
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
        assert failed
        errors.append(f"placement={pl} attn={cur_attn}: {msg}")
        log(f"[nạp] lỗi {msg}")
        if ex is not None:
            ex.close()
        del ex
        free_cuda()
        # model remote code (PhoGPT) không dùng `attn` -> đổi sang eager là vô ích, chuyển cách đặt luôn
        if was_oom or cur_attn == "eager" or pair.trust_remote_code:
            pi, cur_attn = pi + 1, attn
        else:
            cur_attn = "eager"
        if pi >= len(order):
            break
    raise RuntimeError(f"Hết phương án nạp model cho cặp {pair.name}:\n  " + "\n  ".join(errors))
