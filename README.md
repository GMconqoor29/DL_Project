# DL_Project — Phát hiện văn bản tiếng Việt do AI viết và văn bản lai Người–AI

Dự án phát hiện văn bản tiếng Việt do AI sinh ra ở hai mức:
- **Document-level:** cả bài là Người hay có AI (Zero-shot · PhoBERT · Hybrid).
- **Boundary-level:** với văn bản lai (Người viết đầu, AI viết tiếp), tìm câu đầu tiên do AI viết (SeqXGPT-style · PhoBERT + step-function decoding).

Kèm demo Gradio chạy bằng Docker trên CPU.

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

## Web Demo TV6

### Cài đặt local

```bash
python -m venv .venv
# Kích hoạt .venv theo hệ điều hành, rồi cài phụ thuộc cho Fast:
python -m pip install -r requirements.txt -r requirements-tv3.txt
python -m app.main --dev
```

Mở `http://localhost:7860`. `--dev` chỉ thêm predictor mô phỏng để thử giao diện; kết quả có nhãn mô phỏng và không phải suy luận model. Bỏ `--dev` để chạy giao diện thật. UI chỉ cho chọn mode đã có tài nguyên và predictor đăng ký; hiện Fast chưa thể chọn do thiếu TV5. Lite cần môi trường riêng với `requirements-lite.txt`; Full cần môi trường GPU với `requirements-full.txt`, không cài hai bộ này chồng lên môi trường Fast.

Nếu kho weights riêng tư, sao chép `.env.example` thành `.env`, điền `HF_TOKEN` có quyền đọc `DLProject05/vi-mixed-ai-weights`. Có thể đặt biến môi trường `HF_TOKEN` thay cho `.env`; biến môi trường được ưu tiên. Backbone riêng tư cũng cần token có quyền tương ứng. Không commit `.env` hoặc in token ra log. Với Docker Compose, `.env` được đọc khi tạo container; chạy lại container sau khi sửa token.

### Kiểm tra và tải checkpoint

```bash
python scripts/download_weights.py --list
python scripts/download_weights.py --mode fast
python scripts/download_weights.py --mode lite
python scripts/download_weights.py --mode full
```

Lệnh `--list` chỉ kiểm tra file trên Hub. Mỗi lệnh `--mode` chỉ tải checkpoint và cấu hình cần cho một mode sau khi xác minh đường dẫn trong `config/weights_manifest.json`. Có thể dùng `--artifact seqxgpt_lite` hoặc `--artifact seqxgpt_phogpt` để tải riêng checkpoint TV4. Mặc định cache nằm ở `weights/hf/`, được Git bỏ qua; có thể đổi bằng `--cache-dir`. Token được đọc từ `HF_TOKEN` trong môi trường hoặc `.env` và không được in ra. Các checkpoint chưa có đường dẫn xác minh sẽ chặn tải mode tương ứng.

### Trạng thái Mode Fast

`app/inference_pipeline.py` đã có `FastPredictor`: nó dùng `DocClassifierPredictor` của TV3 với tokenizer PhoBERT, pyvi, cấu hình cửa sổ và ngưỡng `val_youden_thr` trong checkpoint; nhận xác suất từng câu từ PhoBERT Boundary của TV5; sau đó gọi `step_decode` của TV4. Adapter yêu cầu Boundary là một `torch.nn.Module` có `predict_sentences(sentences) -> BoundaryPrediction(sentences, sent_probs)`. Model chạy trên CPU ở eval mode; danh sách câu trả về phải giống hệt đầu vào.

Hiện chưa có `src/models/boundary_phobert.py` và `phobert_boundary` chưa có đường dẫn checkpoint trong `config/weights_manifest.json`. Vì vậy chưa đăng ký predictor Fast và Gradio không hiển thị Fast. Sau khi TV5 bàn giao source, checkpoint và API suy luận, cần nối loader thật vào adapter, xác minh ngưỡng/tiền xử lý TV5, rồi mới đăng ký predictor. Checkpoint TV3 `phobert_doc/best_model.pt` đã được xác minh tại revision trong manifest; ngưỡng lưu trong checkpoint là `val_youden_thr = 0.9757161305979631` (Val Youden). Nếu TV5 bàn giao ngưỡng chính thức khác cho demo, cần đối chiếu trước khi bật Fast.

Fast dự kiến chạy CPU với PhoBERT Doc + PhoBERT Boundary + `step_decode`, mục tiêu khoảng 2 GiB RAM theo kế hoạch; chưa đo RAM inference thật. Checkpoint Doc đã có trong manifest, nhưng checkpoint Boundary và adapter TV5 chưa được bàn giao.

### Mode Lite

Mode Lite dùng checkpoint `hybrid_lite_qwen05b/best_model.pt` (TV3) và `seqxgpt_lite_qwen05b/best_model.pt` (TV4, seed 42) ở revision ghi trong manifest. Mỗi request trích một entry C2 trực tiếp từ văn bản nhập bằng `PairExtractor` của TV2 với cặp `Qwen/Qwen2.5-0.5B` và `Qwen/Qwen2.5-0.5B-Instruct`. Entry này được chia sẻ cho Hybrid Lite và SeqXGPT Lite. SeqXGPT dùng `feature_stats` từ chính checkpoint để chuẩn hóa bên trong model; Hybrid dùng scaler trong checkpoint TV3. Ranh giới được tính bằng `step_decode`. Tất cả model chạy trên CPU, nạp theo nhu cầu và tái sử dụng sau đó.

```bash
pip install -r requirements-lite.txt
python scripts/download_weights.py --mode lite
python scripts/download_lite_resources.py
python scripts/benchmark_lite.py
```

`requirements-lite.txt` dùng `transformers==5.20.0` với Gradio 6.33; mã huấn luyện TV2/TV3 giữ pin 4.47.1. Bộ kiểm tra tài nguyên của Lite yêu cầu ít nhất 8 GiB RAM khả dụng, cao hơn ước lượng khoảng 5 GiB trong kế hoạch; RAM inference thật chưa được đo.

Gradio chỉ hiển thị Lite khi cả hai checkpoint, ba snapshot model nền (PhoBERT và cặp Qwen) và đủ RAM có mặt. `scripts/benchmark_lite.py` chỉ có ý nghĩa đo hiệu năng khi Lite đã suy luận được; thiếu tài nguyên phải được báo là lỗi, không tính là thời gian inference.

### Mode Full (CUDA)

Full dùng `hybrid_phogpt4b/best_model.pt` (TV3) và `seqxgpt_phogpt4b/best_model.pt` (TV4, seed 44), cùng revision `15a841e0141134efb84090794f3d378b7d827b4e`. Mỗi request trích một entry C2 bằng `PairExtractor` của TV2 với PhoGPT-4B / PhoGPT-4B-Chat ở fp16, context 1.024 token. Entry này đi vào Hybrid và SeqXGPT; SeqXGPT dùng `feature_stats` ngay trong checkpoint, Hybrid dùng scaler và ngưỡng validation của checkpoint TV3. Cặp tokenizer, `pair`, seed, số chiều và thứ tự đặc trưng được kiểm tra trước suy luận. Không dùng quantization.

Full chỉ xuất hiện nếu có hai checkpoint, ba snapshot model nền, Transformers 4.47.1 và một GPU CUDA có ít nhất 24 GB VRAM, trong đó ít nhất 20 GB còn trống (ngưỡng `nvidia-smi`: 24.000 / 20.000 MiB). Phép kiểm tra CUDA chạy trong tiến trình con để không giữ PyTorch trong tiến trình web khi chỉ dùng mode CPU; trước khi nạp model, điều kiện được kiểm tra lại. PhoGPT và checkpoint Full chỉ được nạp khi có request Full. Máy thiếu tài nguyên sẽ không hiển thị Full.

```bash
# Trong môi trường GPU riêng; cài bản PyTorch CUDA trước.
pip install -r requirements-full.txt
python scripts/download_weights.py --mode full
python scripts/download_full_resources.py
python -m app.main

# Hoặc chạy image GPU riêng (cổng 7861, cần NVIDIA Container Toolkit):
docker compose --profile gpu up --build web-gpu
```

`requirements-full.txt` dùng Gradio 5.49.1 và Hugging Face Hub 0.36.0 để tương thích với Transformers 4.47.1 của PhoGPT. Image CPU dùng bộ dependency Lite và không nạp PhoGPT. Full hiện chỉ được kiểm tra bằng unit test/mock cho logic tài nguyên và interface; chưa có kết quả inference Full thật hoặc kiểm thử GPU Docker.

### Docker Web Demo

Image mặc định dùng Python 3.11 và PyTorch 2.6.0 CPU. `docker-compose.yml` tạo hai volume độc lập: `tv6_checkpoints` cho checkpoint và `tv6_hf_cache` cho backbone/tokenizer. Image chỉ kèm `sample_debug.jsonl` nhỏ để hiển thị ví dụ, không chứa weights. `scripts/entrypoint.sh` chọn `TV6_MODE=fast` nếu chưa cấu hình, thử tải checkpoint/backbone cho mode đó, rồi mở Gradio. Nếu tài nguyên thiếu, web vẫn mở nhưng mode không khả dụng bị ẩn; log nêu nguyên nhân. Container không bật `--dev` hoặc public share link.

```bash
# Chỉ cần .env khi repo/model yêu cầu quyền Hugging Face:
cp .env.example .env
# Điền HF_TOKEN nếu cần; đổi TV6_MODE=lite để dùng Mode Lite trên CPU.
docker compose up --build
```

Truy cập `http://localhost:7860` và kiểm tra log `docker compose logs web` để xác nhận mode đã sẵn sàng trước khi phân tích. Với GPU, chạy `docker compose --profile gpu up --build web-gpu` và truy cập cổng `7861`. Bộ dependency training trong `requirements.txt` giữ Transformers 4.47.1/Hub 0.36; image CPU dùng `requirements-lite.txt` riêng.

**Trạng thái hiện tại:** checkpoint `phobert_boundary` chưa có đường dẫn trong manifest và mã adapter TV5 chưa được bàn giao. Vì vậy lệnh Docker mặc định mở web với hộp chọn mode bị vô hiệu hóa và log nêu rõ checkpoint thiếu. Cần TV5 bàn giao checkpoint, source và interface inference Fast để hoàn thành smoke test 20 mẫu theo Issue #10; entrypoint không thay bằng mock.

### Checkpoint, seed và revision

Các checkpoint lấy từ `DLProject05/vi-mixed-ai-weights`; manifest pin revision `15a841e0141134efb84090794f3d378b7d827b4e` cho những artifact có đường dẫn. Đây là revision của **checkpoint**. Script tải backbone hiện dùng nhánh `main` của từng repo backbone, chưa pin commit của backbone.

| Mode | Model và checkpoint | Seed đã xác minh | Trạng thái |
|---|---|---|---|
| Fast | PhoBERT SW Doc: `phobert_doc/best_model.pt`; PhoBERT Boundary: `phobert_boundary` | Doc 43; Boundary chưa có | Fast chưa đăng ký, chờ TV5 |
| Lite | Hybrid Lite: `hybrid_lite_qwen05b/best_model.pt`; SeqXGPT Lite: `seqxgpt_lite_qwen05b/best_model.pt`; PhoBERT + Qwen2.5-0.5B / 0.5B-Instruct | Hybrid 42; SeqXGPT 42 | Adapter có, chỉ hiện khi đủ tài nguyên |
| Full | Hybrid PhoGPT: `hybrid_phogpt4b/best_model.pt`; SeqXGPT PhoGPT: `seqxgpt_phogpt4b/best_model.pt`; PhoBERT + PhoGPT-4B / 4B-Chat | Hybrid chưa xác minh; SeqXGPT 44 | Adapter có, cần CUDA và tài nguyên đầy đủ |

### Kiểm thử

```bash
python -m pip install pytest matplotlib lightgbm
python -m pytest tests -q
python -m unittest discover -s tests -p test_tv6_fast_real_smoke.py -v
```

Trên Windows, đặt `PYTHONUTF8=1` trước khi chạy suite để subprocess TV2 in tiếng Việt. Smoke test Fast kiểm tra schema dataset 20 mẫu và chạy inference **thật** trên từng mẫu khi Fast khả dụng; nếu thiếu TV5, test inference được đánh dấu skip, không được xem là đạt. Báo cáo lần kiểm thử hiện tại: [reports/tv6_handover_test_report.md](reports/tv6_handover_test_report.md). Docker CPU đã build/chạy và trả HTTP 200, nhưng tải weights lần đầu, tái sử dụng cache weights, inference Fast thật và GPU Docker còn chờ tài nguyên.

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

`app/`, `config/weights_manifest.json`, các Dockerfile và `docker-compose.yml` là phần triển khai TV6. `src/evaluation/` do TV5 sở hữu.
