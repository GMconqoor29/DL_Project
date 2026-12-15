"""Hugging Face upload and C3 prediction validation helpers for TV3 (`doc_classifier`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.features.io_utils import load_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        loaded[k.strip()] = v.strip().strip('"').strip("'")
    return loaded


def _resolve_hf_config(
    *,
    repo_env_key: str,
    default_repo: str,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Giải quyết `repo_id` và `HF_TOKEN` theo thứ tự: tham số -> env -> `.env` -> `.env.example`."""
    env_defaults = _load_dotenv(PROJECT_ROOT / ".env.example")
    env_local = _load_dotenv(PROJECT_ROOT / ".env")
    merged = {**env_defaults, **env_local}

    resolved_repo = repo_id or os.environ.get(repo_env_key) or merged.get(repo_env_key) or default_repo
    resolved_token = token or os.environ.get("HF_TOKEN") or merged.get("HF_TOKEN") or None
    return resolved_repo, resolved_token


def upload_weights_to_hf(
    local_dir: Path,
    path_in_repo: str,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
) -> None:
    from huggingface_hub import HfApi

    resolved_repo, resolved_token = _resolve_hf_config(
        repo_env_key="HF_MODEL_REPO",
        default_repo="DLProject05/vi-mixed-ai-weights",
        repo_id=repo_id,
        token=token,
    )

    api = HfApi(token=resolved_token)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=path_in_repo.strip("/"),
        repo_id=resolved_repo,
        repo_type="model",
        commit_message=commit_message or f"Upload TV3 weights: {path_in_repo}",
    )
    print(f"Đã upload `{local_dir}` -> `https://huggingface.co/{resolved_repo}/tree/main/{path_in_repo.strip('/')}`")


def upload_preds_to_hf(
    *,
    preds_dir: Path,
    patterns: Sequence[str],
    report_files: Sequence[Path] = (),
    report_subdir: Optional[str] = None,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
) -> List[str]:
    """Đẩy các file dự đoán C3 khớp `patterns` và file báo cáo TV3 lên HF Dataset Repo."""
    from huggingface_hub import HfApi

    preds_dir = Path(preds_dir)
    if not preds_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dự đoán: {preds_dir}")
    if not patterns:
        raise ValueError("Cần ít nhất 1 pattern trong `--patterns` để tránh đẩy nhầm toàn bộ preds/")

    matched_files: List[Path] = []
    for pat in patterns:
        matched_files.extend(p for p in sorted(preds_dir.glob(pat)) if p.is_file())
    unique_preds = sorted({p.resolve(): p for p in matched_files}.values(), key=lambda p: p.name)
    if not unique_preds:
        raise FileNotFoundError(f"Không tìm thấy file nào trong `{preds_dir}` khớp patterns={list(patterns)}")

    resolved_repo, resolved_token = _resolve_hf_config(
        repo_env_key="HF_DATASET_REPO",
        default_repo="DLProject05/vi-mixed-ai-detection",
        repo_id=repo_id,
        token=token,
    )
    api = HfApi(token=resolved_token)

    uploaded_paths: List[str] = []
    msg = commit_message or f"Upload TV3 C3 predictions ({report_subdir or 'preds'})"
    api.upload_folder(
        folder_path=str(preds_dir),
        path_in_repo="preds",
        allow_patterns=list(patterns),
        repo_id=resolved_repo,
        repo_type="dataset",
        commit_message=msg,
    )
    uploaded_paths.extend(f"preds/{p.name}" for p in unique_preds)
    print(
        f"Đã upload {len(unique_preds)} file C3 -> "
        f"`https://huggingface.co/datasets/{resolved_repo}/tree/main/preds`",
        flush=True,
    )

    if report_files:
        subdir = (report_subdir or "tv3").strip("/")
        for rf in report_files:
            rf_path = Path(rf)
            if not rf_path.exists():
                raise FileNotFoundError(f"Không tìm thấy file báo cáo: {rf_path}")
            remote_path = f"reports/tv3/{subdir}/{rf_path.name}"
            api.upload_file(
                path_or_fileobj=str(rf_path),
                path_in_repo=remote_path,
                repo_id=resolved_repo,
                repo_type="dataset",
                commit_message=f"Upload TV3 report: {subdir}/{rf_path.name}",
            )
            uploaded_paths.append(remote_path)
            print(f"Đã upload báo cáo -> `{remote_path}`", flush=True)

    return uploaded_paths


def validate_c3_files(
    *,
    preds_dir: Path,
    data_files: Sequence[Path],
    model_prefixes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Kiểm định các file dự đoán C3 trong `preds_dir` khớp 100% schema và `sample_id` của `data_files`."""
    from sklearn.metrics import roc_auc_score

    preds_dir = Path(preds_dir)
    if not preds_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dự đoán: {preds_dir}")
    if not data_files:
        raise ValueError("Cần ít nhất 1 file dữ liệu gốc trong `--data-files`")

    split_refs: Dict[str, Tuple[List[str], Dict[str, int]]] = {}
    for df in data_files:
        df_path = Path(df)
        if not df_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu gốc: {df_path}")
        rows = load_jsonl(df_path)
        expected_ids = [str(r["sample_id"]) for r in rows]
        labels_map: Dict[str, int] = {}
        for r in rows:
            if "doc_label" in r and r["doc_label"] is not None:
                labels_map[str(r["sample_id"])] = int(r["doc_label"])
        split_refs[df_path.stem] = (expected_ids, labels_map)

    # Sắp xếp tên split dài -> ngắn để tránh khớp nhầm hậu tố (vd: val_calib vs calib)
    ordered_stems = sorted(split_refs.keys(), key=len, reverse=True)
    wanted_models = set(model_prefixes) if model_prefixes else None
    found_models: set[str] = set()
    reports: List[Dict[str, Any]] = []
    errors: List[str] = []

    for pred_file in sorted(preds_dir.glob("*.jsonl")):
        stem_name = pred_file.stem
        matched_split: Optional[str] = None
        matched_model: Optional[str] = None
        for sp in ordered_stems:
            suffix = f"_{sp}"
            if stem_name.endswith(suffix) and len(stem_name) > len(suffix):
                matched_split = sp
                matched_model = stem_name[: -len(suffix)]
                break
        if matched_split is None or matched_model is None:
            continue
        if wanted_models is not None and matched_model not in wanted_models:
            continue

        found_models.add(matched_model)
        expected_ids, labels_map = split_refs[matched_split]
        expected_set = set(expected_ids)

        seen_ids: List[str] = []
        seen_set: set[str] = set()
        scores_by_id: Dict[str, float] = {}
        file_errors: List[str] = []

        with pred_file.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    file_errors.append(f"dòng {line_no}: JSON lỗi ({exc})")
                    break
                if not isinstance(rec, dict):
                    file_errors.append(f"dòng {line_no}: bản ghi không phải object")
                    break
                missing_keys = {"sample_id", "doc_score", "sent_probs", "b_hat"} - set(rec.keys())
                if missing_keys:
                    file_errors.append(f"dòng {line_no}: thiếu trường {sorted(missing_keys)}")
                    break

                sid = str(rec["sample_id"])
                if sid in seen_set:
                    file_errors.append(f"dòng {line_no}: trùng sample_id `{sid}`")
                    break
                seen_set.add(sid)
                seen_ids.append(sid)

                raw_score = rec["doc_score"]
                if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    file_errors.append(f"dòng {line_no}: `doc_score` không phải số ({raw_score!r})")
                    break
                score = float(raw_score)
                if not math.isfinite(score) or score < 0.0 or score > 1.0:
                    file_errors.append(f"dòng {line_no}: `doc_score` ngoài [0, 1] hoặc không hữu hạn ({score})")
                    break
                if rec["sent_probs"] is not None or rec["b_hat"] is not None:
                    file_errors.append(f"dòng {line_no}: doc-level C3 phải đặt sent_probs=None, b_hat=None")
                    break
                scores_by_id[sid] = score

        if not file_errors:
            missing_ids = expected_set - seen_set
            extra_ids = seen_set - expected_set
            if missing_ids or extra_ids:
                file_errors.append(
                    f"lệch sample_id (thiếu={len(missing_ids)}, thừa={len(extra_ids)}, "
                    f"nhận={len(seen_ids)}, chuẩn={len(expected_ids)})"
                )

        if file_errors:
            errors.append(f"{pred_file.name}: {'; '.join(file_errors)}")
            continue

        auroc: Optional[float] = None
        if len(labels_map) == len(expected_ids):
            y_true = [labels_map[sid] for sid in expected_ids]
            y_score = [scores_by_id[sid] for sid in expected_ids]
            if len(set(y_true)) >= 2:
                auroc = float(roc_auc_score(y_true, y_score))

        reports.append(
            {
                "file": pred_file.name,
                "model": matched_model,
                "split": matched_split,
                "n_samples": len(seen_ids),
                "auroc": auroc,
            }
        )
        auroc_str = f" | auroc={auroc:.5f}" if auroc is not None else ""
        print(f"[C3 OK] {pred_file.name}: {len(seen_ids)}/{len(expected_ids)} mẫu{auroc_str}", flush=True)

    if wanted_models is not None:
        missing_models = sorted(wanted_models - found_models)
        if missing_models:
            errors.append(f"Không tìm thấy file C3 cho model: {missing_models}")
        else:
            expected_splits = set(split_refs.keys())
            for model in sorted(wanted_models):
                got_splits = {r["split"] for r in reports if r["model"] == model}
                miss_sp = sorted(expected_splits - got_splits)
                if miss_sp:
                    errors.append(f"Model `{model}` thiếu file C3 cho split: {miss_sp}")
    elif not reports and not errors:
        errors.append(f"Không tìm thấy file C3 nào khớp `--data-files` trong {preds_dir}")

    if errors:
        raise ValueError("Kiểm định C3 thất bại:\n  - " + "\n  - ".join(errors))
    return reports
