"""Exercise the running TV6 Gradio Fast API with real Vietnamese inputs."""

import json
import re
from pathlib import Path

from gradio_client import Client

from app.inference_pipeline import _prepare_text


ROOT = Path(__file__).resolve().parents[1]
ROWS = [json.loads(line) for line in (ROOT / "data/sample_debug.jsonl").read_text(encoding="utf-8").splitlines()]
CRAFTED = (
    "Hôm nay nhóm tình nguyện đến trường từ rất sớm để chuẩn bị sách, bút và những phần quà nhỏ cho các em học sinh ở vùng xa! "
    "Các thầy cô đã cùng phụ huynh sắp xếp từng bàn học, kiểm tra ánh sáng trong lớp và ghi lại những vật dụng còn thiếu để bổ sung vào tuần tới. "
    "Một em nhỏ vui mừng kể rằng đây là lần đầu tiên em được chọn một quyển truyện mới cho riêng mình! "
    "Kết luận là buổi trao tặng đã giúp lớp học có thêm tài liệu, đồng thời tạo động lực để mọi người tiếp tục hỗ trợ việc học của các em."
)


def _shortest(doc_type):
    return min((row for row in ROWS if row["doc_type"] == doc_type), key=lambda row: len(row["full_text"].split()))


def main():
    client = Client("http://localhost:7860")
    cases = [
        (row["sample_id"], row["doc_type"], row["full_text"])
        for row in (_shortest("human"), _shortest("ai"), _shortest("mixed_human_ai"))
    ]
    cases.append(("exclamation_conclusion", "crafted", CRAFTED))
    failures = []
    for case_id, source_type, text in cases:
        result = client.predict(text, "Fast", api_name="/analyze")
        status, bar, conclusion, highlights, boundary_text = result
        expected = _prepare_text(text).sentences
        visible = []
        markers = []
        for item in highlights:
            token = item["token"]
            match = re.fullmatch(r"(▶ )?Câu (\d+) · ([\d.]+)% AI theo Boundary: (.*) ", token, re.DOTALL)
            if not match:
                failures.append(f"{case_id}: malformed highlight: {token[:60]!r}")
                continue
            markers.append(bool(match.group(1)))
            if int(match.group(2)) != len(visible) + 1:
                failures.append(f"{case_id}: sentence numbering gap")
            visible.append(match.group(4))
        if visible != expected:
            failures.append(f"{case_id}: highlighted sentences differ from input segmentation ({len(visible)}/{len(expected)})")
        if "mô phỏng" in status.lower() or "Phân tích hoàn tất" not in status:
            failures.append(f"{case_id}: mock or unsuccessful status: {status}")
        label = next((name for name in ("Do người viết", "Do AI viết", "Lai Người–AI") if name in conclusion), None)
        if label is None:
            failures.append(f"{case_id}: missing document label")
        score_match = re.search(r"<strong>([\d.]+)/100</strong>", bar)
        fill_match = re.search(r'width:([\d.]+)%;background:(#[0-9a-f]{6})', bar)
        if not score_match or not fill_match or score_match.group(1) != fill_match.group(1):
            failures.append(f"{case_id}: score and bar width disagree")
            score = None
            color = None
        else:
            score = float(score_match.group(1))
            color = fill_match.group(2)
            expected_color = "#35a36e" if label == "Do người viết" else "#e24d4b"
            if color != expected_color or ((score < 50) != (label == "Do người viết")):
                failures.append(f"{case_id}: score color/decision mismatch")
        if sum(markers) > 1:
            failures.append(f"{case_id}: multiple boundary markers")
        if label == "Do người viết" and sum(markers) and "Doc kết luận cấp văn bản là do người viết" not in boundary_text:
            failures.append(f"{case_id}: boundary text contradicts the document label")
        if label == "Do AI viết" and not any(markers) and "Không xác định được điểm chuyển" not in boundary_text:
            failures.append(f"{case_id}: AI label and absent boundary are not explained")
        if label == "Lai Người–AI" and (not any(markers) or markers[0]):
            failures.append(f"{case_id}: mixed label has no internal boundary")
        print(json.dumps({
            "case": case_id, "source_type": source_type, "words": len(text.split()),
            "highlighted_sentences": len(visible), "expected_sentences": len(expected),
            "label": label, "score": score, "bar_color": color,
            "boundary_marker": markers.index(True) + 1 if any(markers) else None,
            "boundary_text": boundary_text,
        }, ensure_ascii=False), flush=True)
    print(f"ACCEPTANCE: {len(cases)} API inferences; {len(failures)} failures", flush=True)
    for failure in failures:
        print("FAIL: " + failure, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
