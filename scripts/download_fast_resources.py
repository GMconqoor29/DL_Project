"""Download only the PhoBERT backbone needed by Fast mode."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from download_weights import read_token


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    try:
        path = snapshot_download(
            repo_id="vinai/phobert-base-v2", cache_dir=ROOT / "weights" / "hf",
            allow_patterns=("*.json", "*.safetensors", "*.bin", "*.txt", "*.codes", "*.bpe"),
            token=read_token() or False, max_workers=2,
        )
    except GatedRepoError:
        print("PhoBERT: tài khoản Hugging Face chưa có quyền truy cập.", file=sys.stderr)
        return 2
    except HfHubHTTPError as error:
        print(f"PhoBERT: lỗi HTTP {getattr(error.response, 'status_code', '?')} khi tải.", file=sys.stderr)
        return 2
    print(f"PhoBERT: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
