# DL_Project — Phát hiện văn bản tiếng Việt do AI viết và văn bản lai Người–AI

Dự án phát hiện văn bản tiếng Việt do AI sinh ra ở hai mức:
- **Document-level:** cả bài là Người hay có AI (Zero-shot · PhoBERT · Hybrid).
- **Boundary-level:** với văn bản lai (Người viết đầu, AI viết tiếp), tìm câu đầu tiên do AI viết (SeqXGPT-style · PhoBERT + step-function decoding).

Kèm demo Gradio chạy bằng Docker trên CPU.

## TV5 — Boundary PhoBERT và đánh giá

Code TV5, kiểm thử và kết quả Kaggle data-v1 đã được bổ sung. PhoBERT Boundary seed 42
chọn checkpoint epoch 4; xem [kết quả đã chạy](reports/tv5_results/).
Weights/tokenizer và C3 đã bàn giao qua HF; xem [manifest revision](reports/tv5_results/hf_handover_manifest.json).
GitHub giữ bảng tổng hợp; báo cáo chi tiết được lưu HF theo [manifest báo cáo](reports/tv5_results/hf_reports_manifest.json).
Chạy [notebook Kaggle/Colab](scripts/kaggle_colab_tv5.ipynb) với GPU và secret `HF_TOKEN`.
Xem [hướng dẫn bàn giao](docs/TV5_HANDOVER.md) và [báo cáo triển khai](reports/TV5_IMPLEMENTATION_REPORT.md).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) | **Plan duy nhất của dự án**: phạm vi, dữ liệu, hợp đồng C1/C2/C3, cổng quyết định, phân công, lộ trình. Mục 0 là trạng thái hiện tại. |
| [`data/README.md`](data/README.md) | Thống kê thực tế của bộ dữ liệu `data-v1`, schema, kết quả probe shortcut |
| [`docs/dataset_sources.txt`](docs/dataset_sources.txt) | Nguồn dữ liệu công khai và giấy phép |
| GitHub Issues #5–#10 | Checklist công việc của TV1–TV6 |

## Phân công

| TV | Vai trò | Issue |
|---|---|---|
| TV1 | Data Engineer & Mixed-Text Pipeline | #5 |
| TV2 | Zero-shot & Feature Extraction | #6 |
| TV3 | Supervised Doc-level & Hybrid | #7 |
| TV4 | Boundary SeqXGPT-style & Decoding | #8 |
| TV5 | Boundary PhoBERT & Evaluation Lead | #9 |
| TV6 | MLOps, Data QA & Web Demo | #10 |

## Bắt đầu

```bash
pip install -r requirements.txt
cp .env.example .env          # điền HF_TOKEN (repo HF đang private)

# Tải data-v1 đã xử lý từ HF (DLProject05/vi-mixed-ai-detection)
python scripts/download_data.py --subdir processed calib stress_test

# Kiểm tra dữ liệu
python src/data/validate.py
python src/data/probes.py
```

Mọi script nhận đường dẫn qua CLI và phải chạy thông suốt trên `data/sample_debug.jsonl` (20 mẫu) trước khi chạy trên GPU Kaggle.

## Cấu trúc repo

```text
DL_Project/
├── docs/        PROJECT_PLAN.md · dataset_sources.txt
├── data/        README.md · sample_debug.jsonl   (processed/, calib/, stress_test/, features_cache/ tải từ HF, gitignored)
├── src/data/    preprocess.py · merge_generated.py · text_utils.py · validate.py · probes.py
├── scripts/     download_data.py · download_raw_datasets.py (chỉ TV1) · kaggle_vllm_generate.py · kaggle_generate_notebook.ipynb
├── requirements.txt · .env.example
└── README.md
```

Các thư mục `src/models/`, `src/evaluation/`, `app/` và Docker sẽ được thêm theo mục 6 của plan.
