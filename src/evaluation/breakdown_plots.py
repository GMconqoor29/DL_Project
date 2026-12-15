"""Generate paper-ready evaluation breakdown plots from C1 data and C3 predictions (TV1).

Usage (from repository root):
    python -m src.evaluation.breakdown_plots --data-dir data --preds-dir preds --out-dir reports/plots

Smoke test on 20-sample debug split:
    python -m src.evaluation.breakdown_plots --test-file data/sample_debug.jsonl --split-name sample_debug --preds-dir <dir> --out-dir <out>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.features.io_utils import load_jsonl
from src.models.thresholds import auroc, roc_points

LENGTH_BINS = [("<250", 0, 249), ("250-450", 250, 450), (">450", 451, 10**9)]
BOUNDARY_BIN_LABELS = ("<0.4", "0.4-0.6", ">0.6")
ST3_STAGES = [
    ("ai_original", "AI Original"),
    ("ai_paraphrase_1", "Paraphrase 1"),
    ("ai_paraphrase_2", "Paraphrase 2"),
    ("ai_humanized", "Humanized"),
]
DOC_TYPE_ORDER = [("human", "Human"), ("mixed_human_ai", "Mixed"), ("ai", "Pure AI")]


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })


def discover_preds(preds_dir: Path, split_name: str, models: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load C3 files matching `<model>_<split_name>.jsonl` -> {model: {sample_id: row}}."""
    suffix = f"_{split_name}.jsonl"
    allowed = set(models) if models else None
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not preds_dir.is_dir():
        return out
    for path in sorted(preds_dir.glob(f"*{suffix}")):
        model = path.name[: -len(suffix)]
        if allowed is not None and model not in allowed:
            continue
        rows = load_jsonl(path)
        out[model] = {r["sample_id"]: r for r in rows}
    return out


def split_doc_and_boundary_models(preds: Dict[str, Dict[str, Dict[str, Any]]]) -> Tuple[List[str], List[str]]:
    doc_models, bnd_models = [], []
    for m, by_id in preds.items():
        sample = next(iter(by_id.values()), None)
        if not sample:
            continue
        if sample.get("doc_score") is not None:
            doc_models.append(m)
        if sample.get("b_hat") is not None:
            bnd_models.append(m)
    return doc_models, bnd_models


def _align_doc(rows: List[Dict[str, Any]], pred_map: Dict[str, Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    scores, labels = [], []
    for r in rows:
        p = pred_map.get(r["sample_id"])
        if p is not None and p.get("doc_score") is not None:
            scores.append(float(p["doc_score"]))
            labels.append(int(r["doc_label"]))
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(scores) == 0 or labels.sum() == 0 or (1 - labels).sum() == 0:
        return float("nan")
    return auroc(scores, labels)


def _short_gen(gen: str) -> str:
    return gen.split("/")[-1]


def _grouped_bar(
    ax: plt.Axes,
    groups: List[str],
    series: Dict[str, List[float]],
    ylabel: str,
    title: str,
    ylim: Optional[Tuple[float, float]] = (0.0, 1.05),
) -> None:
    x = np.arange(len(groups))
    names = list(series.keys())
    width = 0.8 / max(len(names), 1)
    for idx, name in enumerate(names):
        vals = np.asarray(series[name], dtype=np.float64)
        offset = (idx - (len(names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), width=width, label=name)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, loc="best")


def plot_roc_curves(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    tracks = [("All Core Test", rows)]
    id_rows = [r for r in rows if r.get("eval_track") == "test_id"]
    ood_rows = [r for r in rows if r.get("eval_track") == "test_ood"]
    if id_rows and ood_rows:
        tracks = [("Test-ID", id_rows), ("Test-OOD", ood_rows)]

    fig, axes = plt.subplots(1, len(tracks), figsize=(6 * len(tracks), 5), squeeze=False)
    summary: Dict[str, Dict[str, float]] = {}
    for ax, (track_name, subset) in zip(axes[0], tracks):
        summary[track_name] = {}
        for m in doc_models:
            s, y = _align_doc(subset, preds[m])
            auc = _safe_auroc(s, y)
            summary[track_name][m] = auc
            if np.isfinite(auc):
                _, tpr, fpr = roc_points(s, y)
                ax.plot(np.r_[0.0, fpr, 1.0], np.r_[0.0, tpr, 1.0], label=f"{m} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {track_name} (n={len(subset)})")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def plot_score_distributions(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    n = len(doc_models)
    cols = min(3, n)
    n_rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(n_rows, cols, figsize=(5 * cols, 3.8 * n_rows), squeeze=False)
    summary: Dict[str, Dict[str, float]] = {}

    for idx, m in enumerate(doc_models):
        ax = axes[idx // cols][idx % cols]
        summary[m] = {}
        data, labels = [], []
        for dt, label in DOC_TYPE_ORDER:
            vals = [
                float(preds[m][r["sample_id"]]["doc_score"])
                for r in rows
                if r.get("doc_type") == dt and r["sample_id"] in preds[m] and preds[m][r["sample_id"]].get("doc_score") is not None
            ]
            if vals:
                data.append(vals)
                labels.append(f"{label}\n(n={len(vals)})")
                summary[m][f"{dt}_mean"] = float(np.mean(vals))
        if data:
            ax.boxplot(data, tick_labels=labels, showmeans=True)
        ax.set_title(m)
        ax.set_ylabel("doc_score")
    for idx in range(n, n_rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.suptitle("Score Distribution by Document Type", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return summary


def _boundary_position_bin(row: Dict[str, Any]) -> str:
    """Match src.evaluation.evaluate: <0.4, 0.4-0.6 (inclusive of 0.6), >0.6."""
    ratio = row["boundary_sentence_idx"] / len(row["sentences"])
    if ratio < 0.4:
        return "<0.4"
    if ratio <= 0.6:
        return "0.4-0.6"
    return ">0.6"


def plot_breakdown_by_length(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    out_path: Path,
    token_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    if token_counts is not None:
        missing = [r["sample_id"] for r in rows if type(token_counts.get(r["sample_id"])) is not int or token_counts[r["sample_id"]] < 1]
        if missing:
            raise ValueError(f"Token counts must cover every sample with positive integers (missing/invalid: {missing[:5]})")
        measure = lambda r: token_counts[r["sample_id"]]
        unit, title_unit = "tokens", "PhoBERT Tokens"
    else:
        measure = lambda r: len(r["full_text"].split())
        unit, title_unit = "words", "Words"

    groups, series = [], {m: [] for m in doc_models}
    summary: Dict[str, Dict[str, float]] = {}
    for label, lo, hi in LENGTH_BINS:
        sub = [r for r in rows if lo <= measure(r) <= hi]
        if not sub:
            continue
        groups.append(f"{label} {unit}\n(n={len(sub)})")
        summary[label] = {}
        for m in doc_models:
            auc = _safe_auroc(*_align_doc(sub, preds[m]))
            series[m].append(auc)
            summary[label][m] = auc
    if not groups:
        return summary
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(groups)), 4.5))
    _grouped_bar(ax, groups, series, "AUROC", f"Document-level AUROC by Text Length ({title_unit})")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def plot_breakdown_by_domain(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    domains = sorted({r["domain"] for r in rows})
    groups, series = [], {m: [] for m in doc_models}
    summary: Dict[str, Dict[str, float]] = {}
    for dom in domains:
        sub = [r for r in rows if r["domain"] == dom]
        groups.append(f"{dom}\n(n={len(sub)})")
        summary[dom] = {}
        for m in doc_models:
            auc = _safe_auroc(*_align_doc(sub, preds[m]))
            series[m].append(auc)
            summary[dom][m] = auc
    if not groups:
        return summary
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(groups)), 4.5))
    _grouped_bar(ax, groups, series, "AUROC", "Document-level AUROC by Domain")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def plot_breakdown_by_generator_doctype(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    # Match src.evaluation.evaluate: reuse the full Core Test human reference group (n=320).
    all_humans = [r for r in rows if int(r["doc_label"]) == 0]

    pos_groups = sorted({(bool(r.get("is_ood_generator", False)), r["generator"], r["doc_type"]) for r in rows if int(r["doc_label"]) == 1})
    groups, series = [], {m: [] for m in doc_models}
    summary: Dict[str, Dict[str, float]] = {}
    for is_ood, gen, dt in pos_groups:
        pos = [r for r in rows if int(r["doc_label"]) == 1 and r["generator"] == gen and r["doc_type"] == dt]
        tag = "OOD" if is_ood else "ID"
        key = f"[{tag}] {_short_gen(gen)} / {dt}"
        groups.append(f"{key}\n(n={len(pos)})")
        summary[key] = {}
        for m in doc_models:
            auc = _safe_auroc(*_align_doc(pos + all_humans, preds[m]))
            series[m].append(auc)
            summary[key][m] = auc
    if not groups:
        return summary
    fig, ax = plt.subplots(figsize=(max(8, 1.9 * len(groups)), 5.0))
    _grouped_bar(ax, groups, series, "AUROC (vs. Core Human)", "Document-level AUROC by Generator x Doc Type (ID vs. OOD)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def plot_breakdown_by_boundary_position(
    rows: List[Dict[str, Any]],
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    doc_models: List[str],
    bnd_models: List[str],
    out_path: Path,
) -> Dict[str, Any]:
    mixed = [r for r in rows if 0 < int(r.get("boundary_sentence_idx", 0)) < len(r.get("sentences", []))]
    humans = [r for r in rows if int(r["doc_label"]) == 0]
    if not mixed:
        return {}

    n_panels = int(bool(doc_models)) + int(bool(bnd_models))
    if n_panels == 0:
        return {}

    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 4.5), squeeze=False)
    panel = 0
    summary: Dict[str, Any] = {}

    if doc_models:
        groups, series = [], {m: [] for m in doc_models}
        summary["doc_auroc"] = {}
        for label in BOUNDARY_BIN_LABELS:
            sub = [r for r in mixed if _boundary_position_bin(r) == label]
            if not sub:
                continue
            groups.append(f"b/N {label}\n(n={len(sub)})")
            summary["doc_auroc"][label] = {}
            for m in doc_models:
                auc = _safe_auroc(*_align_doc(sub + humans, preds[m]))
                series[m].append(auc)
                summary["doc_auroc"][label][m] = auc
        if groups:
            _grouped_bar(axes[0][panel], groups, series, "AUROC (Mixed vs. Human)", "Doc-level AUROC by Boundary Position (b/N)")
        panel += 1

    if bnd_models:
        groups, series = [], {m: [] for m in bnd_models}
        summary["boundary_mae"] = {}
        for label in BOUNDARY_BIN_LABELS:
            sub = [r for r in mixed if _boundary_position_bin(r) == label]
            if not sub:
                continue
            groups.append(f"b/N {label}\n(n={len(sub)})")
            summary["boundary_mae"][label] = {}
            for m in bnd_models:
                errs = [
                    abs(int(preds[m][r["sample_id"]]["b_hat"]) - int(r["boundary_sentence_idx"]))
                    for r in sub
                    if r["sample_id"] in preds[m] and preds[m][r["sample_id"]].get("b_hat") is not None
                ]
                mae = float(np.mean(errs)) if errs else float("nan")
                series[m].append(mae)
                summary["boundary_mae"][label][m] = mae
        if groups:
            _grouped_bar(axes[0][panel], groups, series, "MAE (sentences, lower is better)", "Boundary MAE by Position (b/N)", ylim=None)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def plot_st3_rewriting_degradation(
    st3_rows: List[Dict[str, Any]],
    st3_preds: Dict[str, Dict[str, Dict[str, Any]]],
    out_path: Path,
) -> Dict[str, Any]:
    doc_models, _ = split_doc_and_boundary_models(st3_preds)
    humans = [r for r in st3_rows if r.get("rewrite_stage") == "human"]
    if not doc_models or not humans:
        return {}

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(ST3_STAGES))
    summary: Dict[str, Dict[str, float]] = {}
    for m in doc_models:
        aucs = []
        summary[m] = {}
        for stage_key, _ in ST3_STAGES:
            pos = [r for r in st3_rows if r.get("rewrite_stage") == stage_key]
            auc = _safe_auroc(*_align_doc(pos + humans, st3_preds[m]))
            aucs.append(auc)
            summary[m][stage_key] = auc
        ax.plot(x, aucs, marker="o", linewidth=2, label=m)
        for xi, v in zip(x, aucs):
            if np.isfinite(v):
                ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in ST3_STAGES])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC (vs. Human)")
    ax.set_title(f"Stress-Test ST3: AUROC Degradation Under Rewriting (n={len(st3_rows)})")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--test-file", type=Path, default=None, help="Override Core Test JSONL (e.g. data/sample_debug.jsonl)")
    ap.add_argument("--st3-file", type=Path, default=None, help="Override ST3 Rewriting JSONL")
    ap.add_argument("--split-name", default="test", help="Split suffix in preds/<model>_<split>.jsonl")
    ap.add_argument("--st3-split-name", default="test_rewriting_robustness")
    ap.add_argument("--preds-dir", type=Path, default=Path("preds"))
    ap.add_argument("--token-counts", type=Path, default=None, help="JSON sample_id -> PhoBERT token count (auto-uses <data-dir>/token_counts/<split>.json if present)")
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model prefixes to plot")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/plots"))
    args = ap.parse_args(argv)

    _setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    test_path = args.test_file or (args.data_dir / "processed" / "test.jsonl")
    if test_path.is_file():
        rows = load_jsonl(test_path)
        token_counts_path = args.token_counts
        if token_counts_path is None:
            default_tc = args.data_dir / "token_counts" / f"{args.split_name}.json"
            if default_tc.is_file():
                token_counts_path = default_tc
        token_counts = json.loads(token_counts_path.read_text(encoding="utf-8")) if token_counts_path is not None else None
        summary["length_unit"] = "tokens" if token_counts is not None else "words"
        preds = discover_preds(args.preds_dir, args.split_name, args.models)
        doc_models, bnd_models = split_doc_and_boundary_models(preds)
        if doc_models:
            summary["roc"] = plot_roc_curves(rows, preds, doc_models, args.out_dir / "roc_id_vs_ood.png")
            summary["score_dist"] = plot_score_distributions(rows, preds, doc_models, args.out_dir / "score_distribution_by_doctype.png")
            summary["length"] = plot_breakdown_by_length(rows, preds, doc_models, args.out_dir / "breakdown_by_length.png", token_counts=token_counts)
            summary["domain"] = plot_breakdown_by_domain(rows, preds, doc_models, args.out_dir / "breakdown_by_domain.png")
            summary["generator_doctype"] = plot_breakdown_by_generator_doctype(
                rows, preds, doc_models, args.out_dir / "breakdown_by_generator_doctype.png"
            )
        if doc_models or bnd_models:
            summary["boundary_position"] = plot_breakdown_by_boundary_position(
                rows, preds, doc_models, bnd_models, args.out_dir / "breakdown_by_boundary_position.png"
            )
        print(f"Core plots ({test_path.name}): {len(doc_models)} doc models, {len(bnd_models)} boundary models -> {args.out_dir}")
    else:
        print(f"Skip Core plots: {test_path} not found")

    st3_path = args.st3_file or (args.data_dir / "stress_test" / "test_rewriting_robustness.jsonl")
    if st3_path.is_file():
        st3_preds = discover_preds(args.preds_dir, args.st3_split_name, args.models)
        if st3_preds:
            st3_rows = load_jsonl(st3_path)
            summary["st3_rewriting"] = plot_st3_rewriting_degradation(
                st3_rows, st3_preds, args.out_dir / "st3_rewriting_robustness.png"
            )
            print(f"ST3 plot ({st3_path.name}): {len(st3_preds)} models -> {args.out_dir / 'st3_rewriting_robustness.png'}")

    (args.out_dir / "breakdown_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
