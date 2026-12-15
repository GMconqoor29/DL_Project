# `reports/plots/` — Biểu đồ Đánh giá & Phân rã (Evaluation Breakdown Plots)

Thư mục này chứa các biểu đồ chuẩn bài báo (`300 dpi`) và bảng số liệu JSON đi kèm do [src/evaluation/breakdown_plots.py](../../src/evaluation/breakdown_plots.py) sinh từ dữ liệu C1 (`data/`) và file dự đoán C3 (`data/preds/`).

## Ý nghĩa và tác dụng từng file

| File | Trả lời câu hỏi gì? | Tác dụng trong báo cáo |
|---|---|---|
| `roc_id_vs_ood.png` | Mô hình phân biệt Người vs. AI tốt đến đâu ở mọi ngưỡng, tách riêng **Test-ID** (`389` mẫu) và **Test-OOD** (`848` mẫu)? | Hình trung tâm của phần **Document-level**: so sánh trực tiếp Zero-shot, PhoBERT, Hybrid, QLoRA và chứng minh độ bền khi gặp generator OOD (`Llama-3.1-8B`, `Gemma-3-12B`). |
| `score_distribution_by_doctype.png` | Điểm nghi ngờ `doc_score` của từng mô hình tách biệt 3 nhóm `Human`, `Mixed`, `Pure AI` rõ đến mức nào? | Giải thích trực quan vì sao `Mixed` khó hơn `Pure AI` và chỉ ra độ chồng lấn giữa `Human` với `Mixed` (nguyên nhân gây False Positive). |
| `breakdown_by_length.png` | AUROC thay đổi thế nào theo độ dài văn bản (`<250`, `250-450`, `>450` token PhoBERT)? | Chứng minh mô hình không chỉ ăn may trên văn bản dài, đồng thời chỉ rõ điểm yếu ở văn bản ngắn (cơ sở cho luật từ chối `< 50` từ trên Web Demo). |
| `breakdown_by_domain.png` | Mô hình hoạt động ổn định trên cả 3 miền `news`, `wikipedia`, `books` hay lệch về một miền? | Kiểm tra tính khái quát đa miền và làm rõ giới hạn pretraining contamination của PhoGPT/PhoBERT trên tin tức và Wikipedia. |
| `breakdown_by_generator_doctype.png` | Trên từng cặp `generator × doc_type` (gắn nhãn `[ID]` / `[OOD]`), mô hình mạnh ở LLM nào và yếu ở LLM nào? | Tách bạch ảnh hưởng của **generator lạ** khỏi **loại văn bản (`ai` vs. `mixed_human_ai`)**; phục vụ so sánh công bằng các detector họ Qwen trên phần OOD. |
| `breakdown_by_boundary_position.png` | Khi ranh giới chuyển sang AI nằm sớm (`b/N < 0.4`), giữa (`0.4–0.6`) hay muộn (`> 0.6`), Doc AUROC và Boundary MAE đổi thế nào? | Phân tích điểm mạnh/yếu trên văn bản lai: phần AI càng ngắn ở cuối bài (`b/N > 0.6`) thì phát hiện càng khó; đối sánh độ chính xác vị trí cắt của các mô hình Boundary. |
| `st3_rewriting_robustness.png` | AUROC suy giảm bao nhiêu khi văn bản AI bị viết lại qua 4 mức (`ai_original` → `ai_paraphrase_1` → `ai_paraphrase_2` → `ai_humanized`, so với `human`)? | Kết quả **Stress-Test ST3**: kiểm tra độ bền của từng detector trước tấn công paraphrase/humanize. |
| `breakdown_summary.json` | Toàn bộ con số chính xác tương ứng với 7 hình trên. | Dùng để chép số liệu chính xác vào bảng báo cáo/slide mà không phải đọc ước lượng từ hình vẽ. |

## Cách sinh lại biểu đồ

```bash
# 1. Kéo bản dự đoán C3 mới nhất từ Hugging Face (nếu có model mới)
.venv/bin/python scripts/download_data.py --subdir preds

# 2. Vẽ lại toàn bộ biểu đồ (dùng Python có matplotlib + numpy; tự nhận data/token_counts/test.json nếu có)
/usr/bin/python3 -m src.evaluation.breakdown_plots \
  --data-dir data \
  --preds-dir data/preds \
  --out-dir reports/plots \
  --models zs-binoculars-phogpt4b zs-fastdetectgpt-phogpt4b phobert_doc hybrid hybrid_lite qlora-qwen15b seqxgpt_raw seqxgpt_step seqxgpt_lite_step phobert_boundary_seed42_raw phobert_boundary_seed42_step
```

## Lưu ý
- Bin độ dài trong `breakdown_by_length.png` dùng số token PhoBERT + PyVi từ `data/token_counts/test.json` (khớp `src/evaluation/evaluate.py`); nếu chạy thử nhanh chưa có file này thì tự động rơi về số từ.
- AUROC theo `generator × doc_type` và vị trí ranh giới `b/N` (`<0.4`, `0.4–0.6` gồm cả `0.6`, `>0.6`) dùng chung toàn bộ 320 bài Người của Core Test để khớp tuyệt đối với báo cáo của `src/evaluation/evaluate.py`.
- Biểu đồ Boundary MAE trong `breakdown_by_boundary_position.png` chỉ xuất hiện khi thư mục `--preds-dir` có file dự đoán Boundary (`b_hat != null`, ví dụ `seqxgpt_*.jsonl` của TV4 hoặc `phobert_boundary_*.jsonl` của TV5).
