"""End-to-end smoke test for src/evaluation/breakdown_plots.py on data/sample_debug.jsonl."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.features.io_utils import load_jsonl, write_jsonl

DEBUG_DATA = Path("data/sample_debug.jsonl")


class BreakdownPlotsTest(unittest.TestCase):
    def test_end_to_end_on_sample_debug_and_st3(self) -> None:
        rows = load_jsonl(DEBUG_DATA)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preds_dir = root / "preds"
            out_dir = root / "plots"
            preds_dir.mkdir()

            # Fake doc-level predictions (C3)
            doc_preds = [
                {
                    "sample_id": r["sample_id"],
                    "doc_score": 0.85 if r["doc_label"] == 1 else 0.15,
                    "sent_probs": None,
                    "b_hat": None,
                }
                for r in rows
            ]
            write_jsonl(preds_dir / "fake_doc_sample_debug.jsonl", doc_preds)

            # Fake boundary-level predictions (C3)
            bnd_preds = [
                {
                    "sample_id": r["sample_id"],
                    "doc_score": None,
                    "sent_probs": [float(y) for y in r["sentence_labels"]],
                    "b_hat": int(r["boundary_sentence_idx"]),
                }
                for r in rows
            ]
            write_jsonl(preds_dir / "fake_bnd_sample_debug.jsonl", bnd_preds)

            # Fake ST3 dataset + predictions covering all 5 stages
            st3_file = root / "st3.jsonl"
            stages = ["human", "ai_original", "ai_paraphrase_1", "ai_paraphrase_2", "ai_humanized"]
            st3_rows, st3_preds = [], []
            for i, st in enumerate(stages):
                for j in range(3):
                    sid = f"st3_{st}_{j}"
                    st3_rows.append({"sample_id": sid, "doc_label": 0 if st == "human" else 1, "rewrite_stage": st})
                    st3_preds.append({
                        "sample_id": sid,
                        "doc_score": 0.1 if st == "human" else max(0.2, 0.95 - 0.15 * i),
                        "sent_probs": None,
                        "b_hat": None,
                    })
            write_jsonl(st3_file, st3_rows)
            write_jsonl(preds_dir / "fake_doc_test_rewriting_robustness.jsonl", st3_preds)

            token_counts_file = root / "token_counts.json"
            token_counts = {
                r["sample_id"]: (200 if idx % 3 == 0 else 350 if idx % 3 == 1 else 520)
                for idx, r in enumerate(rows)
            }
            token_counts_file.write_text(json.dumps(token_counts), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.evaluation.breakdown_plots",
                    "--test-file",
                    str(DEBUG_DATA),
                    "--split-name",
                    "sample_debug",
                    "--st3-file",
                    str(st3_file),
                    "--preds-dir",
                    str(preds_dir),
                    "--token-counts",
                    str(token_counts_file),
                    "--out-dir",
                    str(out_dir),
                ],
                check=True,
            )

            expected = [
                "roc_id_vs_ood.png",
                "score_distribution_by_doctype.png",
                "breakdown_by_length.png",
                "breakdown_by_domain.png",
                "breakdown_by_generator_doctype.png",
                "breakdown_by_boundary_position.png",
                "st3_rewriting_robustness.png",
                "breakdown_summary.json",
            ]
            for name in expected:
                p = out_dir / name
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty: {name}")

            summary = json.loads((out_dir / "breakdown_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["length_unit"], "tokens")
            self.assertEqual(set(summary["length"].keys()), {"<250", "250-450", ">450"})
            self.assertAlmostEqual(summary["roc"]["All Core Test"]["fake_doc"], 1.0)
            self.assertAlmostEqual(summary["st3_rewriting"]["fake_doc"]["ai_original"], 1.0)


if __name__ == "__main__":
    unittest.main()
