"""Explicitly download the PhoGPT pair and PhoBERT assets for GPU Mode Full."""

from __future__ import annotations

try:
    from scripts.download_weights import download_backbones
except ModuleNotFoundError:
    from download_weights import download_backbones

REPOS = ("vinai/PhoGPT-4B", "vinai/PhoGPT-4B-Chat", "vinai/phobert-base-v2")
PATTERNS = ("*.json", "*.safetensors", "*.bin", "*.txt", "*.codes", "*.bpe", "*.model", "*.py")


def main() -> int:
    return download_backbones(REPOS, PATTERNS)


if __name__ == "__main__":
    raise SystemExit(main())
