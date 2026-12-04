"""Xuất 40 mẫu sinh (20 Qwen2.5-7B + 20 Llama-3.1-8B) để 2 thành viên chấm tay QC (Gate G2)
và tự động tổng hợp tỷ lệ đạt / độ đồng thuận cho báo cáo.

Cách dùng:
  1. Xuất phiếu chấm mù (Blind QC) cho 2 người chấm:
       python scripts/qc_human_eval.py export

     Sinh ra trong `data/qc/` (đã gitignore để bảo vệ kỷ luật tập Test):
       - `qc_40_rater1.csv`       : Phiếu chấm cho Người chấm 1 (mở bằng Excel / Google Sheets)
       - `qc_40_rater2.csv`       : Phiếu chấm cho Người chấm 2
       - `qc_40_reading_view.md`  : Bản trình bày dễ đọc tách rõ [Phần Người] và [Phần AI]
       - `qc_40_answer_key.json`  : Khóa giải mã Blind ID -> Qwen / Llama (chỉ đọc khi tổng hợp)

  2. Sau khi 2 người điền 1 (Đạt) hoặc 0 (Lỗi) vào 4 cột tiêu chí trong 2 file CSV, chạy:
       python scripts/qc_human_eval.py summarize
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 42

CRITERIA = [
    ("pass_natural", "Tự nhiên"),
    ("pass_vietnamese", "Đúng tiếng Việt"),
    ("pass_no_repeat", "Không lặp"),
    ("pass_on_topic", "Không lạc đề"),
]

# Phân bổ 20 mẫu cho mỗi generator:
#   - Theo doc_type: 15 mixed_human_ai + 5 ai = 20 mẫu
#   - Theo domain  : 14 news + 4 wikipedia + 2 books = 20 mẫu
QUOTA_PER_GENERATOR: List[Tuple[str, str, int]] = [
    ("mixed_human_ai", "news", 11),
    ("mixed_human_ai", "wikipedia", 3),
    ("mixed_human_ai", "books", 1),
    ("ai", "news", 3),
    ("ai", "wikipedia", 1),
    ("ai", "books", 1),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def pick_twenty_for_generator(
    pool: List[Dict[str, Any]],
    generator: str,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    by_bucket: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in pool:
        if rec.get("generator") == generator:
            by_bucket[(rec["doc_type"], rec["domain"])].append(rec)

    selected: List[Dict[str, Any]] = []
    for doc_type, domain, count in QUOTA_PER_GENERATOR:
        candidates = list(by_bucket[(doc_type, domain)])
        candidates.sort(key=lambda r: r["sample_id"])
        rng.shuffle(candidates)
        if len(candidates) < count:
            raise RuntimeError(
                f"Không đủ mẫu cho {generator} ({doc_type}, {domain}): cần {count}, có {len(candidates)}"
            )
        selected.extend(candidates[:count])
    return selected


def split_prefix_and_ai(rec: Dict[str, Any]) -> Tuple[str, str]:
    sents: List[str] = rec["sentences"]
    b: int = rec["boundary_sentence_idx"]
    prefix_text = " ".join(sents[:b]).strip()
    ai_text = " ".join(sents[b:]).strip()
    return prefix_text, ai_text


def export_qc(data_dir: Path, out_dir: Path) -> None:
    rng = random.Random(SEED)

    # Qwen2.5-7B chỉ lấy từ train + val; Llama-3.1-8B lấy từ test (OOD)
    qwen_pool = load_jsonl(data_dir / "train.jsonl") + load_jsonl(data_dir / "val.jsonl")
    llama_pool = load_jsonl(data_dir / "test.jsonl")

    qwen_20 = pick_twenty_for_generator(qwen_pool, "Qwen/Qwen2.5-7B", rng)
    llama_20 = pick_twenty_for_generator(llama_pool, "meta-llama/Llama-3.1-8B", rng)

    combined = qwen_20 + llama_20
    rng.shuffle(combined)  # Trộn mù thứ tự để người chấm không biết câu nào của Qwen hay Llama

    out_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "qc_id",
        "doc_type",
        "domain",
        "human_prefix",
        "ai_continuation",
        "pass_natural",
        "pass_vietnamese",
        "pass_no_repeat",
        "pass_on_topic",
        "notes",
    ]

    answer_key: List[Dict[str, Any]] = []
    rows_for_csv: List[Dict[str, Any]] = []
    md_lines: List[str] = [
        "# Bộ 40 Mẫu Chấm Tay QC (Gate G2 — Chấm Mù / Blind Evaluation)",
        "",
        "## Hướng dẫn chấm nhanh cho 2 thành viên (ví dụ: TV1 & TV6)",
        "- Mở file `qc_40_rater1.csv` (Người 1) hoặc `qc_40_rater2.csv` (Người 2) bằng **Excel** hoặc **Google Sheets**.",
        "- Với mỗi mẫu `QC_01` → `QC_40`, đọc **Phần AI sinh ra** (đối chiếu với **Phần mở đầu của Người** nếu là `mixed_human_ai`) và điền **`1` (Đạt)** hoặc **`0` (Lỗi)** vào 4 cột:",
        "  1. `pass_natural`: Văn phong trôi chảy, tự nhiên (không ngượng ép hay sặc mùi văn mẫu chatbot).",
        "  2. `pass_vietnamese`: Đúng ngữ pháp, chính tả, từ vựng tiếng Việt (không chêm tiếng Anh/Trung/Mã Lai vô lý).",
        "  3. `pass_no_repeat`: Không bị lặp cụm từ hay lặp vòng câu.",
        "  4. `pass_on_topic`: Nối tiếp hợp lý chủ đề phía trước, không nhảy sang bài báo/tiêu đề khác.",
        "- Tên mô hình (`Qwen2.5-7B` vs `Llama-3.1-8B`) đã được ẩn đi trong lúc chấm để đảm bảo khách quan. Sau khi 2 người điền xong CSV, chạy `python scripts/qc_human_eval.py summarize` để tự động tổng hợp bảng báo cáo.",
        "",
        "---",
        "",
    ]

    for idx, rec in enumerate(combined, start=1):
        qc_id = f"QC_{idx:02d}"
        prefix_text, ai_text = split_prefix_and_ai(rec)
        b = rec["boundary_sentence_idx"]
        n_sents = len(rec["sentences"])

        answer_key.append(
            {
                "qc_id": qc_id,
                "sample_id": rec["sample_id"],
                "source_article_id": rec["source_article_id"],
                "split": rec["split"],
                "generator": rec["generator"],
                "doc_type": rec["doc_type"],
                "domain": rec["domain"],
                "boundary_sentence_idx": b,
                "num_sentences": n_sents,
                "num_words_total": len(rec["full_text"].split()),
                "num_words_ai": len(ai_text.split()),
            }
        )

        rows_for_csv.append(
            {
                "qc_id": qc_id,
                "doc_type": rec["doc_type"],
                "domain": rec["domain"],
                "human_prefix": prefix_text if prefix_text else "[AI thuần - không giữ câu mồi]",
                "ai_continuation": ai_text,
                "pass_natural": "",
                "pass_vietnamese": "",
                "pass_no_repeat": "",
                "pass_on_topic": "",
                "notes": "",
            }
        )

        md_lines.append(
            f"### {qc_id} · Loại: `{rec['doc_type']}` · Miền: `{rec['domain']}` "
            f"(Tổng {n_sents} câu, câu AI: {n_sents - b})"
        )
        if prefix_text:
            md_lines.append(f"- **🧑 Phần mở đầu Người viết ({b} câu đầu):**")
            md_lines.append(f"  > {prefix_text}")
        else:
            md_lines.append("- **🧑 Phần mở đầu Người viết:** *(AI thuần — đã cắt bỏ mồi)*")
        md_lines.append(f"- **🤖 Phần AI viết tiếp ({n_sents - b} câu — CẦN CHẤM):**")
        md_lines.append(f"  > {ai_text}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    # Ghi UTF-8 with BOM (utf-8-sig) để Excel trên Windows/macOS mở tiếng Việt không lỗi font
    for rater_idx, rater_file in enumerate(("qc_40_rater1.csv", "qc_40_rater2.csv"), start=1):
        csv_path = out_dir / rater_file
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_for_csv)

        html_path = out_dir / f"qc_40_rater{rater_idx}.html"
        html_path.write_text(build_rater_html(rows_for_csv, rater_idx), encoding="utf-8")

    with open(out_dir / "qc_40_reading_view.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    with open(out_dir / "qc_40_answer_key.json", "w", encoding="utf-8") as f:
        json.dump(answer_key, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Đã xuất 40 mẫu QC (SEED={SEED}) vào `{out_dir}`:")
    print(f"  - {out_dir / 'qc_40_rater1.html'}  (mở bằng trình duyệt để đọc & bấm chấm trực tiếp)")
    print(f"  - {out_dir / 'qc_40_rater2.html'}  (gửi người chấm 2 mở bằng trình duyệt)")
    print(f"  - {out_dir / 'qc_40_rater1.csv'}")
    print(f"  - {out_dir / 'qc_40_rater2.csv'}")
    print(f"  - {out_dir / 'qc_40_reading_view.md'}")
    print(f"  - {out_dir / 'qc_40_answer_key.json'}")


def build_rater_html(rows: List[Dict[str, Any]], rater_idx: int) -> str:
    """Tạo trang HTML tự chứa giúp mở bằng trình duyệt để đọc dễ và bấm chấm xuất thẳng ra CSV."""
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phiếu chấm QC 40 mẫu — Người chấm {rater_idx}</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --card: #ffffff;
    --text: #1f2937;
    --muted: #6b7280;
    --border: #e5e7eb;
    --human-bg: #eff6ff;
    --human-border: #3b82f6;
    --ai-bg: #fff7ed;
    --ai-border: #f97316;
    --pass: #16a34a;
    --fail: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.65;
  }}
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 20;
    background: #111827;
    color: #f9fafb;
    padding: 12px 20px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.15);
  }}
  .topbar-inner {{
    max-width: 980px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }}
  .title-wrap h1 {{ margin: 0; font-size: 17px; }}
  .title-wrap .sub {{ font-size: 12.5px; color: #9ca3af; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .btn {{
    border: 1px solid #374151;
    background: #1f2937;
    color: #f9fafb;
    padding: 7px 12px;
    border-radius: 7px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 500;
  }}
  .btn:hover {{ background: #374151; }}
  .btn-primary {{ background: #2563eb; border-color: #2563eb; }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-active {{ background: #059669; border-color: #059669; }}
  .container {{ max-width: 980px; margin: 20px auto 60px; padding: 0 16px; }}
  .legend {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 18px;
    font-size: 14px;
  }}
  .legend ul {{ margin: 6px 0 0; padding-left: 20px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }}
  .card.done {{ border-left: 5px solid var(--pass); }}
  .card.has-fail {{ border-left: 5px solid var(--fail); }}
  .card-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }}
  .badges {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .badge {{
    font-size: 12px;
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 600;
    background: #e5e7eb;
    color: #374151;
  }}
  .badge-id {{ background: #111827; color: #fff; font-size: 13px; }}
  .badge-mixed {{ background: #ede9fe; color: #5b21b6; }}
  .badge-ai {{ background: #fee2e2; color: #991b1b; }}
  .box {{
    padding: 12px 14px;
    border-radius: 8px;
    margin-bottom: 12px;
    font-size: 15px;
    white-space: pre-wrap;
  }}
  .box-label {{
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-bottom: 6px;
    display: block;
  }}
  .box-human {{ background: var(--human-bg); border-left: 4px solid var(--human-border); }}
  .box-human .box-label {{ color: #1d4ed8; }}
  .box-ai {{ background: var(--ai-bg); border-left: 4px solid var(--ai-border); }}
  .box-ai .box-label {{ color: #c2410c; }}
  .rubric {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }}
  .crit {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    background: #fafafa;
  }}
  .crit-title {{ font-size: 13px; font-weight: 600; margin-bottom: 6px; }}
  .toggle-group {{ display: flex; gap: 6px; }}
  .tbtn {{
    flex: 1;
    padding: 6px 0;
    border: 1px solid #d1d5db;
    background: #fff;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tbtn.active-1 {{ background: var(--pass); color: #fff; border-color: var(--pass); }}
  .tbtn.active-0 {{ background: var(--fail); color: #fff; border-color: var(--fail); }}
  .notes-row {{
    margin-top: 10px;
    display: flex;
    gap: 10px;
    align-items: center;
  }}
  .notes-row input {{
    flex: 1;
    padding: 7px 10px;
    border: 1px solid #d1d5db;
    border-radius: 7px;
    font-size: 13px;
  }}
  .quick-pass {{
    padding: 5px 10px;
    border: 1px solid #bbf7d0;
    background: #f0fdf4;
    color: #15803d;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  .quick-pass:hover {{ background: #dcfce7; }}
</style>
</head>
<body>
<div class="topbar">
  <div class="topbar-inner">
    <div class="title-wrap">
      <h1>Phiếu Chấm Tay QC 40 Mẫu (Gate G2) — Người chấm {rater_idx}</h1>
      <div class="sub" id="progressText">Đã chấm: 0 / 40 mẫu · Tự động lưu trên trình duyệt</div>
    </div>
    <div class="controls">
      <button class="btn btn-active" id="fAll" onclick="setFilter('all')">Tất cả (40)</button>
      <button class="btn" id="fTodo" onclick="setFilter('todo')">Chưa chấm</button>
      <button class="btn" id="fFail" onclick="setFilter('fail')">Có lỗi (0)</button>
      <button class="btn btn-primary" onclick="downloadCSV()">⬇ Tải về qc_40_rater{rater_idx}.csv</button>
    </div>
  </div>
</div>

<div class="container">
  <div class="legend">
    <strong>Hướng dẫn nhanh:</strong> Đọc <b>Phần AI viết tiếp</b> (đối chiếu với Phần Người viết nếu là <code>mixed_human_ai</code>) rồi bấm <b>1 (Đạt)</b> hoặc <b>0 (Lỗi)</b> cho 4 tiêu chí. Chấm xong bấm nút xanh <b>Tải về qc_40_rater{rater_idx}.csv</b> ở góc trên và lưu đè vào <code>data/qc/qc_40_rater{rater_idx}.csv</code>.
    <ul>
      <li><b>Tự nhiên:</b> Văn phong trôi chảy, không gượng ép hay văn mẫu chatbot.</li>
      <li><b>Đúng tiếng Việt:</b> Đúng ngữ pháp, chính tả, không chêm ngoại ngữ vô lý.</li>
      <li><b>Không lặp:</b> Không lặp cụm từ hoặc lặp vòng câu.</li>
      <li><b>Không lạc đề:</b> Nối tiếp đúng mạch bài, không nhảy sang bài khác / câu hỏi trắc nghiệm.</li>
    </ul>
  </div>
  <div id="cards"></div>
</div>

<script>
const ROWS = {payload};
const STORAGE_KEY = "dl_project_qc_40_rater_{rater_idx}";
const CRITERIA = [
  ["pass_natural", "1. Tự nhiên"],
  ["pass_vietnamese", "2. Đúng tiếng Việt"],
  ["pass_no_repeat", "3. Không lặp"],
  ["pass_on_topic", "4. Không lạc đề"]
];

let state = {{}};
try {{
  state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
}} catch (e) {{ state = {{}}; }}

let currentFilter = "all";

function saveState() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  updateStats();
}}

function setScore(qcId, col, val) {{
  if (!state[qcId]) state[qcId] = {{}};
  state[qcId][col] = val;
  saveState();
  render();
}}

function setAllPass(qcId) {{
  if (!state[qcId]) state[qcId] = {{}};
  for (const [col] of CRITERIA) state[qcId][col] = "1";
  saveState();
  render();
}}

function setNote(qcId, val) {{
  if (!state[qcId]) state[qcId] = {{}};
  state[qcId].notes = val;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
}}

function isDone(qcId) {{
  const s = state[qcId] || {{}};
  return CRITERIA.every(([c]) => s[c] === "0" || s[c] === "1");
}}

function hasFail(qcId) {{
  const s = state[qcId] || {{}};
  return CRITERIA.some(([c]) => s[c] === "0");
}}

function setFilter(f) {{
  currentFilter = f;
  document.getElementById("fAll").classList.toggle("btn-active", f === "all");
  document.getElementById("fTodo").classList.toggle("btn-active", f === "todo");
  document.getElementById("fFail").classList.toggle("btn-active", f === "fail");
  render();
}}

function updateStats() {{
  const doneCount = ROWS.filter(r => isDone(r.qc_id)).length;
  const failCount = ROWS.filter(r => hasFail(r.qc_id)).length;
  document.getElementById("progressText").textContent =
    `Đã chấm: ${{doneCount}} / ${{ROWS.length}} mẫu · Có lỗi: ${{failCount}} mẫu · Tự động lưu`;
  document.getElementById("fFail").textContent = `Có lỗi (${{failCount}})`;
}}

function escapeHtml(str) {{
  return (str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function render() {{
  const root = document.getElementById("cards");
  const filtered = ROWS.filter(r => {{
    if (currentFilter === "todo") return !isDone(r.qc_id);
    if (currentFilter === "fail") return hasFail(r.qc_id);
    return true;
  }});

  root.innerHTML = filtered.map(r => {{
    const s = state[r.qc_id] || {{}};
    const done = isDone(r.qc_id);
    const fail = hasFail(r.qc_id);
    const cls = fail ? "card has-fail" : (done ? "card done" : "card");
    const typeCls = r.doc_type === "mixed_human_ai" ? "badge badge-mixed" : "badge badge-ai";
    const humanHtml = r.doc_type === "mixed_human_ai"
      ? `<div class="box box-human"><span class="box-label">🧑 Phần mở đầu Người viết</span>${{escapeHtml(r.human_prefix)}}</div>`
      : `<div class="box box-human"><span class="box-label">🧑 Phần mở đầu Người viết</span><i>(AI thuần — đã cắt bỏ phần mồi)</i></div>`;

    const rubricHtml = CRITERIA.map(([col, label]) => {{
      const v = s[col] || "";
      return `<div class="crit">
        <div class="crit-title">${{label}}</div>
        <div class="toggle-group">
          <button class="tbtn ${{v === '1' ? 'active-1' : ''}}" onclick="setScore('${{r.qc_id}}','${{col}}','1')">1 · Đạt</button>
          <button class="tbtn ${{v === '0' ? 'active-0' : ''}}" onclick="setScore('${{r.qc_id}}','${{col}}','0')">0 · Lỗi</button>
        </div>
      </div>`;
    }}).join("");

    return `<div class="${{cls}}">
      <div class="card-head">
        <div class="badges">
          <span class="badge badge-id">${{r.qc_id}}</span>
          <span class="${{typeCls}}">${{r.doc_type}}</span>
          <span class="badge">${{r.domain}}</span>
        </div>
        <button class="quick-pass" onclick="setAllPass('${{r.qc_id}}')">✓ Đạt cả 4 tiêu chí</button>
      </div>
      ${{humanHtml}}
      <div class="box box-ai"><span class="box-label">🤖 Phần AI viết tiếp (Cần chấm)</span>${{escapeHtml(r.ai_continuation)}}</div>
      <div class="rubric">${{rubricHtml}}</div>
      <div class="notes-row">
        <input type="text" placeholder="Ghi chú lỗi nếu có (tùy chọn)..." value="${{escapeHtml(s.notes || '')}}" oninput="setNote('${{r.qc_id}}', this.value)">
      </div>
    </div>`;
  }}).join("");
  updateStats();
}}

function csvCell(v) {{
  const s = String(v ?? "");
  return '"' + s.replace(/"/g, '""') + '"';
}}

function downloadCSV() {{
  const notDone = ROWS.filter(r => !isDone(r.qc_id));
  if (notDone.length > 0) {{
    if (!confirm(`Vẫn còn ${{notDone.length}} mẫu chưa chấm đủ 4 cột. Bạn vẫn muốn tải file CSV về?`)) return;
  }}
  const cols = ["qc_id","doc_type","domain","human_prefix","ai_continuation","pass_natural","pass_vietnamese","pass_no_repeat","pass_on_topic","notes"];
  const lines = [cols.join(",")];
  for (const r of ROWS) {{
    const s = state[r.qc_id] || {{}};
    const row = cols.map(c => csvCell(s[c] !== undefined ? s[c] : r[c]));
    lines.push(row.join(","));
  }}
  const bom = new Uint8Array([0xEF, 0xBB, 0xBF]);
  const blob = new Blob([bom, lines.join("\\r\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "qc_40_rater{rater_idx}.csv";
  a.click();
  URL.revokeObjectURL(url);
}}

render();
</script>
</body>
</html>
"""


def _parse_binary(val: str, qc_id: str, col: str, rater_name: str) -> int:
    v = (val or "").strip()
    if v not in ("0", "1"):
        raise ValueError(f"[{rater_name}] Ô `{col}` tại `{qc_id}` chưa điền 0 hoặc 1 (giá trị hiện tại: {val!r})")
    return int(v)


def _cohen_kappa(y1: List[int], y2: List[int]) -> float:
    n = len(y1)
    if n == 0:
        return 1.0
    po = sum(int(a == b) for a, b in zip(y1, y2)) / n
    p1_pos = sum(y1) / n
    p2_pos = sum(y2) / n
    pe = p1_pos * p2_pos + (1 - p1_pos) * (1 - p2_pos)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def _gwet_ac1(y1: List[int], y2: List[int]) -> float:
    n = len(y1)
    if n == 0:
        return 1.0
    po = sum(int(a == b) for a, b in zip(y1, y2)) / n
    pi = (sum(y1) + sum(y2)) / (2.0 * n)
    pe = 2.0 * pi * (1.0 - pi)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def _load_rater_csv(path: Path, rater_name: str) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file chấm: {path}")
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qc_id = row["qc_id"].strip()
            scores = {col: _parse_binary(row.get(col, ""), qc_id, col, rater_name) for col, _ in CRITERIA}
            scores["all_pass"] = int(all(scores[col] == 1 for col, _ in CRITERIA))
            scores["notes"] = (row.get("notes") or "").strip()
            out[qc_id] = scores
    return out


def summarize_qc(out_dir: Path, rater1_path: Path | None = None, rater2_path: Path | None = None) -> None:
    key_path = out_dir / "qc_40_answer_key.json"
    if not key_path.exists():
        raise SystemExit(f"Chưa có {key_path}. Hãy chạy `export` trước.")

    answer_key: List[Dict[str, Any]] = json.loads(key_path.read_text(encoding="utf-8"))
    r1 = _load_rater_csv(rater1_path or (out_dir / "qc_40_rater1.csv"), "Rater 1")
    r2 = _load_rater_csv(rater2_path or (out_dir / "qc_40_rater2.csv"), "Rater 2")

    by_gen: Dict[str, List[str]] = collections.defaultdict(list)
    for item in answer_key:
        by_gen[item["generator"]].append(item["qc_id"])

    report: Dict[str, Any] = {"total_samples": len(answer_key), "by_generator": {}, "agreement": {}}

    all_cols = CRITERIA + [("all_pass", "Đạt cả 4 tiêu chí")]
    for col, label in all_cols:
        v1 = [r1[it["qc_id"]][col] for it in answer_key]
        v2 = [r2[it["qc_id"]][col] for it in answer_key]
        agree = sum(int(a == b) for a, b in zip(v1, v2)) / len(answer_key)
        report["agreement"][col] = {
            "label": label,
            "percent_agreement": round(agree * 100, 2),
            "cohen_kappa": _cohen_kappa(v1, v2),
            "gwet_ac1": _gwet_ac1(v1, v2),
        }

    print("\n### Bảng Độ Đồng Thuận Giữa 2 Người Chấm\n")
    print("| Tiêu chí | Đồng thuận (%) | Cohen's κ | Gwet's AC1 |")
    print("| :--- | :---: | :---: | :---: |")
    for col, _ in all_cols:
        ag = report["agreement"][col]
        print(f"| {ag['label']} (`{col}`) | {ag['percent_agreement']:.1f}% | {ag['cohen_kappa']:.4f} | {ag['gwet_ac1']:.4f} |")

    print("\n### Bảng Kết Quả QC 40 Mẫu (Trung bình 2 người chấm)\n")
    print("| Generator | Số mẫu | Tự nhiên | Đúng tiếng Việt | Không lặp | Không lạc đề | Đạt cả 4 (Strict Pass) | Tỷ lệ lỗi |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for gen in ("Qwen/Qwen2.5-7B", "meta-llama/Llama-3.1-8B"):
        qids = by_gen[gen]
        n = len(qids)
        gen_stats: Dict[str, float] = {}
        for col, _ in all_cols:
            # Điểm trung bình của 2 người chấm trên n mẫu
            mean_rate = sum(0.5 * (r1[qid][col] + r2[qid][col]) for qid in qids) / n
            # Strict consensus pass (cả 2 người cùng chấm Đạt)
            both_pass = sum(int(r1[qid][col] == 1 and r2[qid][col] == 1) for qid in qids) / n
            gen_stats[f"{col}_mean_pct"] = round(mean_rate * 100, 2)
            gen_stats[f"{col}_consensus_pct"] = round(both_pass * 100, 2)
        gen_stats["strict_error_rate_pct"] = round(100.0 - gen_stats["all_pass_consensus_pct"], 2)
        report["by_generator"][gen] = gen_stats

        print(
            f"| `{gen}` | {n} "
            f"| {gen_stats['pass_natural_mean_pct']:.1f}% "
            f"| {gen_stats['pass_vietnamese_mean_pct']:.1f}% "
            f"| {gen_stats['pass_no_repeat_mean_pct']:.1f}% "
            f"| {gen_stats['pass_on_topic_mean_pct']:.1f}% "
            f"| **{gen_stats['all_pass_consensus_pct']:.1f}%** "
            f"| {gen_stats['strict_error_rate_pct']:.1f}% |"
        )

    out_json = out_dir / "qc_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Đã lưu báo cáo chi tiết tại: {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Công cụ xuất và tổng hợp 40 mẫu chấm tay QC (Gate G2).")
    parser.add_argument("action", choices=["export", "summarize"], help="`export` để rút 40 mẫu; `summarize` để tính điểm")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed", help="Thư mục data/processed")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/qc", help="Thư mục xuất phiếu chấm data/qc")
    parser.add_argument("--rater1", type=Path, default=None, help="Đường dẫn file CSV của Rater 1 (mặc định: <out-dir>/qc_40_rater1.csv)")
    parser.add_argument("--rater2", type=Path, default=None, help="Đường dẫn file CSV của Rater 2 (mặc định: <out-dir>/qc_40_rater2.csv)")
    args = parser.parse_args()

    if args.action == "export":
        export_qc(args.data_dir, args.out_dir)
    else:
        summarize_qc(args.out_dir, args.rater1, args.rater2)


if __name__ == "__main__":
    main()
