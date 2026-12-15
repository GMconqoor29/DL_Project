"""Measure real Mode Lite inference on the first valid sample_debug documents."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import inference_pipeline  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    source = ROOT / "data" / "sample_debug.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    count = 0
    failures = 0
    for row in rows:
        try:
            inference_pipeline._prepare_text(row["full_text"])
        except ValueError:
            continue
        start = time.perf_counter()
        try:
            result = inference_pipeline.predict(row["full_text"], "lite")
        except Exception as error:
            failures += 1
            print(json.dumps({"sample_id": row["sample_id"],
                              "error": f"{type(error).__name__}: {error}"}, ensure_ascii=False))
        else:
            elapsed = time.perf_counter() - start
            print(json.dumps({"sample_id": row["sample_id"], "seconds": round(elapsed, 3),
                              "doc_score": result["doc_score"], "sentences": len(result["sentences"]),
                              "b_hat": result["b_hat"]}, ensure_ascii=False))
        count += 1
        if count == 3:
            break
    return 0 if count == 3 and failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
