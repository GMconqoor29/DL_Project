"""Explicitly download the PhoGPT pair and PhoBERT assets for GPU Mode Full."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from download_weights import read_token


ROOT = Path(__file__).resolve().parents[1]
REPOS = ("vinai/PhoGPT-4B", "vinai/PhoGPT-4B-Chat", "vinai/phobert-base-v2")
PATTERNS = ("*.json", "*.safetensors", "*.bin", "*.txt", "*.codes", "*.bpe", "*.model", "*.py")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    token = read_token()
    for repo in REPOS:
        try:
            path = snapshot_download(
                repo_id=repo, cache_dir=ROOT / "weights" / "hf", allow_patterns=PATTERNS,
                token=token or False, max_workers=2,
            )
        except GatedRepoError:
            print(f"{repo}: tài khoản Hugging Face chưa được cấp quyền truy cập model.", file=sys.stderr)
            return 2
        except HfHubHTTPError as error:
            print(f"{repo}: lỗi HTTP {getattr(error.response, 'status_code', '?')} khi tải model.", file=sys.stderr)
            return 2
        print(f"{repo}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
