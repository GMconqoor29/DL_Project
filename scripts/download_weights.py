"""Inspect and download only the checkpoints needed by one TV6 demo mode.

Examples:
    python scripts/download_weights.py --list
    python scripts/download_weights.py --mode lite
    python scripts/download_weights.py --artifact seqxgpt_lite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import re
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RevisionNotFoundError
from huggingface_hub.hf_api import RepoFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "config" / "weights_manifest.json"
DEFAULT_CACHE = Path(os.environ.get("TV6_CHECKPOINT_CACHE", str(ROOT / "weights" / "hf")))
CONFIG_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".txt"}
MAX_CONFIG_SIZE = 10 * 1024 * 1024


class DownloadError(Exception):
    """A user-facing checkpoint or Hugging Face access error."""


def read_token(env_file: Path = ROOT / ".env") -> str | None:
    """Use HF_TOKEN from the process first, then from the local .env file."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key.strip() == "HF_TOKEN":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value or None
    return None


def _safe_repo_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return bool(path) and "\\" not in path and not path.startswith("/") and all(part not in (".", "..") for part in parts)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DownloadError(f"Không đọc được manifest {path}: {error}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("repo_id"), str):
        raise DownloadError("Manifest thiếu repo_id hợp lệ.")
    artifacts = manifest.get("artifacts")
    modes = manifest.get("modes")
    if not isinstance(artifacts, dict) or not isinstance(modes, dict):
        raise DownloadError("Manifest phải có artifacts và modes.")
    for key, artifact in artifacts.items():
        if not isinstance(artifact, dict):
            raise DownloadError(f"Cấu hình checkpoint {key} không hợp lệ.")
        file_path = artifact.get("path")
        revision = artifact.get("revision")
        digest = artifact.get("sha256")
        if file_path is not None and (not isinstance(file_path, str) or not _safe_repo_path(file_path)):
            raise DownloadError(f"Đường dẫn checkpoint {key} không hợp lệ.")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise DownloadError(f"Revision của checkpoint {key} không hợp lệ.")
        if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise DownloadError(f"SHA-256 của checkpoint {key} không hợp lệ.")
    for mode, keys in modes.items():
        if not isinstance(keys, list) or not keys or any(key not in artifacts for key in keys):
            raise DownloadError(f"Mode {mode} tham chiếu checkpoint không có trong manifest.")
    return manifest


def _hub_error(error: Exception, token_present: bool, action: str) -> DownloadError:
    if isinstance(error, RevisionNotFoundError):
        return DownloadError(f"{action}: revision không tồn tại trên Hugging Face.")
    if isinstance(error, HfHubHTTPError):
        code = getattr(getattr(error, "response", None), "status_code", None)
        if code in (401, 404) and not token_present:
            return DownloadError(f"{action}: thiếu HF_TOKEN hoặc repository chưa công khai. Hãy đặt token có quyền đọc vào biến môi trường hoặc .env.")
        if code == 401:
            return DownloadError(f"{action}: HF_TOKEN không hợp lệ hoặc chưa có quyền đọc repository này.")
        if code == 403:
            return DownloadError(f"{action}: HF_TOKEN thiếu quyền đọc repository checkpoint.")
        if code == 404:
            return DownloadError(
                f"{action}: không tìm thấy repository hoặc HF_TOKEN chưa được cấp quyền đọc repository của tổ chức."
            )
        return DownloadError(f"{action}: Hugging Face trả HTTP {code}.")
    return DownloadError(f"{action}: không kết nối được Hugging Face ({type(error).__name__}).")


def inventory(api: HfApi, repo_id: str, revision: str, token: str | None) -> tuple[str, dict[str, RepoFile]]:
    """Resolve a revision, then inspect the exact immutable tree before download."""
    auth = token if token else False
    try:
        info = api.model_info(repo_id, revision=revision, token=auth)
        if not info.sha:
            raise DownloadError(f"Revision {revision} không có commit SHA để xác minh.")
        files = {
            item.path: item
            for item in api.list_repo_tree(repo_id, revision=info.sha, recursive=True, token=auth)
            if isinstance(item, RepoFile)
        }
    except DownloadError:
        raise
    except Exception as error:
        raise _hub_error(error, bool(token), f"Không thể kiểm tra {repo_id}@{revision}") from None
    return info.sha, files


def _revisions_for(manifest: dict[str, Any], keys: list[str] | None = None) -> list[str]:
    artifacts = manifest["artifacts"]
    selected = artifacts if keys is None else {key: artifacts[key] for key in keys}
    revisions = {artifact.get("revision") or "main" for artifact in selected.values()}
    if keys is None or any(not artifact.get("path") for artifact in selected.values()):
        revisions.add("main")
    return sorted(revisions, key=lambda value: (value != "main", value))


def inspect_revisions(
    api: HfApi, manifest: dict[str, Any], token: str | None, keys: list[str] | None = None
) -> dict[str, tuple[str, dict[str, RepoFile]]]:
    return {
        revision: inventory(api, manifest["repo_id"], revision, token)
        for revision in _revisions_for(manifest, keys)
    }


def list_remote(manifest: dict[str, Any], inventories: dict[str, tuple[str, dict[str, RepoFile]]]) -> None:
    print(f"Repository: {manifest['repo_id']}")
    shown_shas = set()
    for revision, (sha, files) in inventories.items():
        print(f"\nRevision {revision} -> {sha} ({len(files)} file):")
        if sha in shown_shas:
            print("  Cùng commit đã liệt kê ở trên.")
            continue
        shown_shas.add(sha)
        for path, item in sorted(files.items()):
            size = f"{item.size:,} byte" if item.size is not None else "không rõ dung lượng"
            print(f"  {path} — {size}")
    print("\nĐối chiếu manifest:")
    for key, artifact in manifest["artifacts"].items():
        path = artifact.get("path")
        if not path:
            print(f"  {key}: chưa xác định đường dẫn; cần đối chiếu danh sách file thực tế.")
            continue
        revision = artifact.get("revision") or "main"
        if path in inventories[revision][1]:
            print(f"  {key}: đã xác minh {path} @ {inventories[revision][0]}")
        else:
            print(f"  {key}: THIẾU {path} @ {inventories[revision][0]}")


def _sidecars(checkpoint: str, files: dict[str, RepoFile]) -> list[str]:
    """Include only existing, small configuration files beside the checkpoint."""
    parent = PurePosixPath(checkpoint).parent
    selected = []
    for path, item in files.items():
        name = PurePosixPath(path)
        in_artifact_dir = parent != PurePosixPath(".") and parent in name.parents
        at_repo_root = name.parent == PurePosixPath(".")
        if (in_artifact_dir or at_repo_root) and name.suffix.lower() in CONFIG_SUFFIXES:
            if item.size is None or item.size <= MAX_CONFIG_SIZE:
                selected.append(path)
    return sorted(selected)


def _cache_dir(raw: str) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    candidate = candidate.resolve()
    if candidate.is_relative_to(ROOT) and not (
        candidate.is_relative_to(ROOT / "weights") or candidate.is_relative_to(ROOT / "checkpoints")
    ):
        raise DownloadError("Cache phải nằm ngoài Git: trong repository chỉ chấp nhận weights/ hoặc checkpoints/.")
    return candidate


def _invalid_cached_files(snapshot: Path, paths: list[str], files: dict[str, RepoFile]) -> list[str]:
    invalid = []
    for path in paths:
        local = snapshot.joinpath(*PurePosixPath(path).parts)
        expected_size = files[path].size
        if not local.is_file() or (expected_size is not None and local.stat().st_size != expected_size):
            invalid.append(path)
    return invalid


def _verify_checkpoint_digest(path: Path, expected: str, key: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise DownloadError(f"SHA-256 không khớp cho checkpoint {key}: {path}")


def download_selected(
    manifest: dict[str, Any], keys: list[str], inventories: dict[str, tuple[str, dict[str, RepoFile]]],
    cache_dir: Path, token: str | None,
) -> dict[str, Path]:
    """Validate every required checkpoint before starting any download."""
    artifacts = manifest["artifacts"]
    missing_mapping = [key for key in keys if not artifacts[key].get("path")]
    if missing_mapping:
        raise DownloadError(
            "Chưa xác định checkpoint cho " + ", ".join(missing_mapping)
            + ". Chạy --list và cập nhật config/weights_manifest.json sau khi xác minh trên Hub."
        )

    groups: dict[str, dict[str, Any]] = {}
    for key in keys:
        artifact = artifacts[key]
        path = artifact["path"]
        revision = artifact.get("revision") or "main"
        sha, files = inventories[revision]
        if path not in files:
            raise DownloadError(f"Checkpoint chưa tồn tại: {path} tại revision {sha}.")
        group = groups.setdefault(sha, {"files": files, "paths": set(), "keys": {}})
        group["paths"].add(path)
        group["paths"].update(_sidecars(path, files))
        group["keys"][key] = path

    cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}
    auth = token if token else False
    for sha, group in groups.items():
        paths = sorted(group["paths"])
        try:
            snapshot = Path(snapshot_download(
                repo_id=manifest["repo_id"], revision=sha, cache_dir=cache_dir,
                allow_patterns=paths, token=auth, max_workers=2,
            ))
            invalid = _invalid_cached_files(snapshot, paths, group["files"])
            if invalid:
                snapshot_download(
                    repo_id=manifest["repo_id"], revision=sha, cache_dir=cache_dir,
                    allow_patterns=invalid, token=auth, max_workers=2, force_download=True,
                )
                invalid = _invalid_cached_files(snapshot, paths, group["files"])
            if invalid:
                raise DownloadError("Cache không đầy đủ sau khi tải: " + ", ".join(invalid))
        except DownloadError:
            raise
        except Exception as error:
            raise _hub_error(error, bool(token), f"Không thể tải checkpoint tại {sha}") from None
        for key, path in group["keys"].items():
            local = snapshot.joinpath(*PurePosixPath(path).parts)
            expected = artifacts[key].get("sha256")
            if expected is not None:
                _verify_checkpoint_digest(local, expected, key)
            results[key] = local
    return results


def download_backbones(
    repos: tuple[str, ...],
    patterns: tuple[str, ...],
    cache_dir: Path | None = None,
    checkpoint_cache: Path | None = None,
    env_file: Path = ROOT / ".env",
) -> int:
    """Download public backbone snapshots anonymously first so org-scoped tokens never 403.

    When vinai/phobert-base-v2 is gated on Hugging Face and the token lacks VinAI approval,
    fall back to the team's pinned phobert_boundary checkpoint which embeds PhoBERT's config
    and tokenizer.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    target_cache = cache_dir if cache_dir is not None else ROOT / "weights" / "hf"
    ckpt_cache = checkpoint_cache if checkpoint_cache is not None else DEFAULT_CACHE
    token = read_token(env_file)
    for repo in repos:
        try:
            try:
                path = snapshot_download(
                    repo_id=repo, cache_dir=target_cache, allow_patterns=patterns,
                    token=False, max_workers=2,
                )
            except (GatedRepoError, HfHubHTTPError) as error:
                code = getattr(getattr(error, "response", None), "status_code", None)
                if not token or (not isinstance(error, GatedRepoError) and code not in (401, 403)):
                    raise
                path = snapshot_download(
                    repo_id=repo, cache_dir=target_cache, allow_patterns=patterns,
                    token=token, max_workers=2,
                )
        except (GatedRepoError, HfHubHTTPError) as error:
            code = getattr(getattr(error, "response", None), "status_code", None)
            is_auth_block = isinstance(error, GatedRepoError) or code in (401, 403)
            if repo == "vinai/phobert-base-v2" and is_auth_block and token:
                rc = main([
                    "--artifact", "phobert_boundary",
                    "--cache-dir", str(ckpt_cache),
                    "--env-file", str(env_file),
                ])
                if rc == 0:
                    print(
                        f"{repo}: repo gốc bị giới hạn quyền (HTTP {code or 403}); "
                        "đã chuẩn bị cấu hình/tokenizer PhoBERT nhúng từ phobert_boundary."
                    )
                    continue
            if isinstance(error, GatedRepoError):
                print(f"{repo}: tài khoản Hugging Face chưa được cấp quyền truy cập model.", file=sys.stderr)
            else:
                print(f"{repo}: lỗi HTTP {code or '?'} khi tải model.", file=sys.stderr)
            return 2
        print(f"{repo}: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Kiểm tra và tải checkpoint Web Demo TV6 theo mode")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--list", action="store_true", help="Liệt kê file thực tế trên Hub, không tải")
    choice.add_argument("--mode", type=str.lower, choices=("fast", "lite", "full"), help="Chỉ tải checkpoint của mode này")
    choice.add_argument("--artifact", help="Chỉ tải một checkpoint theo khóa trong manifest")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="Thư mục cache ngoài Git (mặc định: weights/hf)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Manifest ánh xạ mode/checkpoint")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="File .env chứa HF_TOKEN")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        if args.artifact and args.artifact not in manifest["artifacts"]:
            raise DownloadError(f"Checkpoint {args.artifact!r} không có trong manifest.")
        keys = None if args.list else ([args.artifact] if args.artifact else manifest["modes"][args.mode])
        if keys is not None:
            missing = [key for key in keys if not manifest["artifacts"][key].get("path")]
            if missing:
                raise DownloadError(
                    "Chưa có đường dẫn checkpoint cho " + ", ".join(missing)
                    + " trong config/weights_manifest.json; cần TV5 bàn giao checkpoint trước khi chạy mode này."
                )
        token = read_token(args.env_file)
        inventories = inspect_revisions(HfApi(), manifest, token, keys)
        if args.list:
            list_remote(manifest, inventories)
            return 0
        print("Đã kiểm tra danh sách file trên Hugging Face; chỉ tải checkpoint của lựa chọn hiện tại.")
        results = download_selected(manifest, keys, inventories, _cache_dir(args.cache_dir), token)
        for key, path in results.items():
            print(f"{key}: {path}")
        return 0
    except DownloadError as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
