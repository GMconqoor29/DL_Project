"""Download only the PhoBERT backbone needed by Fast mode."""

from __future__ import annotations

try:
    from scripts.download_weights import download_backbones
except ModuleNotFoundError:
    from download_weights import download_backbones

REPOS = ("vinai/phobert-base-v2",)
PATTERNS = ("*.json", "*.safetensors", "*.bin", "*.txt", "*.codes", "*.bpe")


def main() -> int:
    return download_backbones(REPOS, PATTERNS)


if __name__ == "__main__":
    raise SystemExit(main())
