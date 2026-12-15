# Nghiệm thu Docker và Web UI TV6 Fast — 14/12/2026

## Kết luận

**PASS cho container hiện tại và inference Fast thật qua API Gradio.** `dl_project-web-1` đang chạy tại `http://localhost:7860`; 4/4 yêu cầu API sau rebuild thành công, không mất câu trong HighlightedText, không dùng mock. Đã sửa một lỗi diễn giải khi Doc kết luận Người nhưng Boundary đánh dấu từ câu đầu.

**Cảnh báo riêng:** bước tải backbone `vinai/phobert-base-v2` báo thiếu quyền truy cập Hugging Face (mã 2). Fast vẫn khởi tạo và suy luận từ cấu hình/tokenizer tích hợp trong checkpoint Boundary và checkpoint Doc đã tải. Phiên `docker compose up --build` gắn console ghi nhận container cũ thoát mã 137 khi chủ động recreate sau sửa UI; nguyên nhân mã 137 chưa xác định. Container mới vẫn `Up` và vượt qua 4 lượt inference.

## Môi trường, cấu hình và lệnh đã chạy

| Lệnh | Kết quả thực tế |
| --- | --- |
| `docker version` | Ban đầu không nối được Engine; sau khi mở Docker Desktop, client/server 27.2.0, server `linux/amd64`, context `desktop-linux`. |
| `wsl --status`; `wsl -l -v` | Ubuntu và `docker-desktop` đều `Running`, WSL version 2. Lần gọi trong sandbox trả `E_ACCESSDENIED`; gọi ngoài sandbox thành công. |
| `docker compose config` | Exit 0; service mặc định `web`, `TV6_MODE: fast`, port `7860:7860`, volume checkpoint và HF cache. Đầu ra được che giá trị `HF_TOKEN` trước khi hiển thị. |
| `docker compose up --build` | Build image CPU thành công và khởi động service; cài `torch 2.6.0+cpu`, `transformers 4.47.1`, `huggingface_hub 0.36.0`, `gradio 5.49.1`, `pyvi 0.1.1`. Lần đầu tải checkpoint trên Hub (log `Fetching 3 files` rồi `Fetching 1 files`). |
| `docker compose up --build -d` | Rebuild sau sửa UI, recreate và khởi động container; dependency layer lấy từ cache. |
| `docker compose logs --no-color web`; `docker compose ps` | Log có `Checkpoint Mode fast đã sẵn sàng`, `Mode fast: sẵn sàng`, `Mode fast có thể suy luận`; container mới `Up`, cổng `0.0.0.0:7860->7860/tcp`. |
| `docker exec dl_project-web-1 python -m pip check` | `No broken requirements found.` |
| `docker stats --no-stream` | Trong lần kiểm tra: khoảng `2.864 GiB / 7.6 GiB`, CPU `0.56%`. |
| `GET http://localhost:7860/`; `GET /config` | HTTP 200, Gradio 5.49.1; dropdown chỉ có `Fast`; endpoint `/analyze` có sẵn. |
| `$env:PYTHONIOENCODING='utf-8'; $env:PYTHONPATH='.'; .\.venv\Scripts\python.exe reports\tv6_docker_acceptance_probe.py` | Gọi API `/analyze` với 4 văn bản thật; lần đầu 1 lỗi diễn giải, sau sửa và rebuild: **4 inference, 0 lỗi**. |
| `.venv/Scripts/python.exe -m pytest -q tests/test_tv6_main.py` | `9 passed, 28 subtests passed` sau khi bổ sung trường hợp bất đồng Doc/Boundary. |
| `git check-ignore -v .env`; `git status --short` | `.env` được ignore bởi `.gitignore:13`; tại thời điểm probe, các thay đổi còn trong working tree. |

## Checkpoint, adapter, bảo mật token

- Manifest chọn repository `DLProject05/vi-mixed-ai-weights`. File Doc hiện diện trong snapshot revision `15a841e0141134efb84090794f3d378b7d827b4e`; SHA-256 thực tế `e8a7ad836ea4933283db27deff27a876ed6bc304ed0767ede875b6e5f5c96e89`.
- File Boundary hiện diện trong snapshot revision `97bd0e77c80fb0295d40d097ca0a69f2d559365f`; SHA-256 thực tế `0b98167bde41e5bc9ec309a76327d44d073d3cc1cb5653088d9e527a46d77031`, khớp manifest. Lần tải đầu có log `Fetching`, lần rebuild lấy từ cache.
- `docker exec dl_project-web-1 python -c ...` xác nhận `available_modes() == ('fast',)`, adapter `FastPredictor`, model ranh giới `PhoBERTBoundary`. Registry mã nguồn có mock phục vụ kiểm thử nhưng dropdown runtime chỉ có Fast, container không chạy `--dev`, và status của cả 4 response là kết quả inference thật.
- `.dockerignore` loại `.env`; `/app/.env` không tồn tại trong container. Image env chỉ có `PATH, LANG, GPG_KEY, PYTHON_VERSION, PYTHON_SHA256, GRADIO_SERVER_NAME`; không có `HF_TOKEN`. Kiểm tra động bằng giá trị token cục bộ cho kết quả `TOKEN_VALUE_IN_FINAL_LOGS=False` và `TOKEN_VALUE_IN_IMAGE_HISTORY=False`. Báo cáo không ghi giá trị token.

## Kết quả API Gradio sau rebuild

| Đầu vào | Nhãn đầu ra | Điểm /100 | Màu thanh | Câu trong HighlightedText | Boundary |
| --- | --- | ---: | --- | ---: | --- |
| `val_human_0200` (Người, 167 từ) | Do người viết | 49.9 | Xanh `#35a36e` | 7/7 | Boundary đánh dấu câu 1; UI nói rõ Doc kết luận Người và hai dự đoán khác nhau. |
| `train_ai_sailor2_0365` (AI, 153 từ) | Do AI viết | 61.0 | Đỏ `#e24d4b` | 6/6 | Câu 1. |
| `train_mixed_qwen_1381` (Lai, 179 từ) | Lai Người–AI | 60.4 | Đỏ `#e24d4b` | 8/8 | Câu 3. |
| Văn bản tự tạo có hai dấu `!` và câu mở đầu “Kết luận là” (113 từ) | Lai Người–AI | 58.4 | Đỏ `#e24d4b` | 4/4 | Câu 2. |

Probe so sánh từng câu hiển thị với kết quả tách câu từ văn bản đầu vào, kiểm tra số thứ tự và marker boundary, số điểm với độ rộng thanh, màu với nhãn, status không chứa mock, và sự nhất quán giữa nhãn với `boundary_text`. Kết quả là kiểm tra hoạt động, không phải đánh giá độ chính xác phân loại của model.

Ngày 15/12/2026 kiểm tra lại: `docker compose ps` cho thấy `dl_project-web-1` vẫn `Up`, `GET /config` trả HTTP 200; chạy lại `reports/tv6_docker_acceptance_probe.py` cho **4 API inferences, 0 failures**, đủ 7/7, 6/6, 8/8 và 4/4 câu hiển thị. Đây là kiểm tra container đang chạy; chưa có lượt rebuild thứ ba.
