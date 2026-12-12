"""GPU Mode Full, using the TV2 PhoGPT C2 extractor and the Lite inference contract."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from app.lite_pipeline import CACHE, CHECKPOINT_CACHE, MANIFEST, PHOBERT, LitePredictor, _complete_snapshot


PHOGPT_OBSERVER = "vinai/PhoGPT-4B"
PHOGPT_PERFORMER = "vinai/PhoGPT-4B-Chat"
# nvidia-smi reports slightly less than the marketed 24 GB on some cards.
MIN_TOTAL_VRAM_MIB = 24_000
MIN_FREE_VRAM_MIB = 20_000
PACKAGES = ("torch", "transformers", "pyvi", "sklearn", "huggingface_hub", "accelerate")


@dataclass(frozen=True)
class FullResources:
    doc_checkpoint: Path
    boundary_checkpoint: Path
    phobert: Path
    observer: Path
    performer: Path
    device: str


def _gpu_device() -> str | None:
    """Probe VRAM before importing torch, so CPU-only startup keeps its RAM profile."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        candidates = []
        for index, line in enumerate(result.stdout.splitlines()):
            total, free = (int(part.strip()) for part in line.split(","))
            if total >= MIN_TOTAL_VRAM_MIB and free >= MIN_FREE_VRAM_MIB:
                candidates.append((free, index))
        if not candidates:
            return None
        # A child process checks CUDA without retaining PyTorch in the web/CPU process.
        cuda = subprocess.run(
            [sys.executable, "-c",
             "import json, torch; print(json.dumps([torch.cuda.mem_get_info(i) "
             "for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []))"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        cuda_memory = json.loads(cuda.stdout.strip())
        for _, index in sorted(candidates, reverse=True):
            if index < len(cuda_memory):
                free_bytes, total_bytes = cuda_memory[index]
                if (total_bytes >= MIN_TOTAL_VRAM_MIB * 2**20
                        and free_bytes >= MIN_FREE_VRAM_MIB * 2**20):
                    return f"cuda:{index}"
    except (OSError, ValueError, TypeError, subprocess.SubprocessError, RuntimeError):
        pass
    return None


def local_full_resources() -> FullResources | None:
    """Return only complete local assets and a CUDA device with enough free VRAM."""
    if any(importlib.util.find_spec(name) is None for name in PACKAGES):
        return None
    try:
        # PhoGPT remote MPT code uses APIs removed after Transformers 4.47.
        if importlib.metadata.version("transformers") != "4.47.1":
            return None
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        artifacts = manifest["artifacts"]
        repo = manifest["repo_id"].replace("/", "--")
        paths = []
        for key in ("hybrid", "seqxgpt_phogpt"):
            item = artifacts[key]
            if not item["path"] or item["revision"] != "15a841e0141134efb84090794f3d378b7d827b4e":
                return None
            path = CHECKPOINT_CACHE / f"models--{repo}" / "snapshots" / item["revision"] / item["path"]
            if not path.is_file():
                return None
            paths.append(path)
        phobert = _complete_snapshot(PHOBERT)
        observer = _complete_snapshot(PHOGPT_OBSERVER)
        performer = _complete_snapshot(PHOGPT_PERFORMER)
        if not all((phobert, observer, performer)):
            return None
        device = _gpu_device()
        if device is None:
            return None
        return FullResources(paths[0], paths[1], phobert, observer, performer, device)
    except (OSError, KeyError, TypeError, ValueError, importlib.metadata.PackageNotFoundError):
        return None


def full_unavailable_reason() -> str:
    return ("Mode Full cần checkpoint Hybrid và SeqXGPT PhoGPT seed 44, ba snapshot model, "
            "Transformers 4.47.1 và GPU CUDA có ít nhất 24 GB VRAM, 20 GB còn trống.")


class FullPredictor(LitePredictor):
    """Lazily load PhoGPT fp16 on CUDA and reuse Lite's C2-to-prediction path."""

    def __init__(self, resources: FullResources) -> None:
        super().__init__(resources)
        self._request_lock = threading.Lock()

    def predict(self, prepared):
        # One 1024-token pair extraction at a time keeps the VRAM gate meaningful.
        with self._request_lock:
            return super().predict(prepared)

    def _get_models(self):
        if self._models is None:
            with self._lock:
                if self._models is None:
                    import torch
                    from transformers import AutoTokenizer

                    from src.features.cache import TOKEN_FIELDS
                    from src.features.extractor import PAIRS, PairConfig, PairExtractor
                    from src.models.boundary_seqxgpt import SeqXGPTBoundary
                    from src.models.doc_classifier import DocClassifierPredictor, STAT_FEATURE_NAMES

                    device = _gpu_device()
                    if device is None or device != self.resources.device:
                        raise RuntimeError(full_unavailable_reason())
                    checkpoint = torch.load(self.resources.boundary_checkpoint, map_location="cpu", weights_only=True)
                    if checkpoint.get("pair") != "phogpt4b" or checkpoint.get("seed") != 44:
                        raise ValueError("Checkpoint SeqXGPT Full không khớp cặp phogpt4b/seed 44.")
                    stats = checkpoint.get("feature_stats")
                    if (not isinstance(stats, (tuple, list)) or len(stats) != 2
                            or any(not isinstance(v, torch.Tensor) or v.shape != (len(TOKEN_FIELDS),)
                                   or not bool(torch.isfinite(v).all()) for v in stats)
                            or not bool((stats[1] > 0).all())):
                        raise ValueError("Checkpoint SeqXGPT Full thiếu feature_stats 7 chiều hợp lệ.")
                    boundary = SeqXGPTBoundary(stats)
                    boundary.load_state_dict(checkpoint["model"], strict=True)
                    boundary = boundary.to(device).eval()
                    del checkpoint

                    tokenizer = AutoTokenizer.from_pretrained(self.resources.phobert, local_files_only=True)
                    doc = DocClassifierPredictor.from_checkpoint(
                        self.resources.doc_checkpoint, device=device,
                        backbone_override=str(self.resources.phobert), tokenizer_override=tokenizer,
                    )
                    if (doc.mode != "hybrid" or doc.cache_pair != "phogpt4b" or doc.scaler is None
                            or doc.config.get("backbone") != PHOBERT):
                        raise ValueError("Checkpoint Hybrid Full không khớp cache phogpt4b.")
                    metrics = doc.config.get("val_metrics", {})
                    threshold = metrics.get("val_youden_thr") if isinstance(metrics, dict) else None
                    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
                        raise ValueError("Checkpoint Hybrid Full thiếu ngưỡng validation hợp lệ.")
                    if (doc.scaler.cache_pair != "phogpt4b" or tuple(doc.scaler.feature_names) != STAT_FEATURE_NAMES
                            or len(doc.scaler.mean) != len(STAT_FEATURE_NAMES)
                            or len(doc.scaler.std) != len(STAT_FEATURE_NAMES)
                            or any(not math.isfinite(value) for value in doc.scaler.mean)
                            or any(not math.isfinite(value) or value <= 0 for value in doc.scaler.std)):
                        raise ValueError("Scaler Hybrid Full không khớp cặp phogpt4b hoặc thứ tự đặc trưng.")

                    pair = PAIRS["phogpt4b"]
                    local_pair = PairConfig(pair.name, str(self.resources.observer), str(self.resources.performer),
                                            pair.trust_remote_code, pair.prefix_token)
                    extractor = PairExtractor(local_pair, dtype="float16", max_length=1024,
                                              devices=(device, device), placement="single")
                    self._models = (extractor, doc, boundary)
        return self._models
