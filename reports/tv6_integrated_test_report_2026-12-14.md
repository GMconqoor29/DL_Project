# Báo cáo kiểm thử tổng hợp TV6 — 14–15/12/2026

## Kết quả cuối

| Phạm vi | PASS | FAIL | SKIP | Subtest PASS |
| --- | ---: | ---: | ---: | ---: |
| Unit/regression TV6, không tính real smoke, gồm test tương thích Gradio | 53 | 0 | 0 | 66 |
| Fast real smoke, 20 mẫu | 2 | 0 | 0 | 40 |
| Suite toàn dự án, không chạy lặp real smoke | 93 | 0 | 0 | 90 |
| Tổng test case khác nhau của toàn dự án | 95 | 0 | 0 | 130 |

Unit test TV6 nằm trong suite toàn dự án nên không cộng 53 vào dòng tổng. Suite toàn dự án có 2 cảnh báo deprecation `eval_set` từ LightGBM trong test TV3, không có test lỗi. Dòng unit/suite/smoke là kết quả chạy lại ngày 15/12; bảng thời gian và RAM bên dưới là lượt 14/12.

## Môi trường và lệnh

- Windows, CPU (`torch.cuda.is_available() == False`), Python 3.11.0, PyTorch 2.15.0+cpu, Transformers 5.20.0, Gradio 6.33.0.
- Dùng `.venv`, cache checkpoint mặc định `weights/hf`, không dùng mock, không truy cập Hub khi chạy smoke.
- Biến môi trường của các lượt chạy: `PYTHONUTF8=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS=2`.
- Unit TV6: `$files=(Get-ChildItem tests -Filter 'test_tv6_*.py' | Where-Object { $_.Name -ne 'test_tv6_fast_real_smoke.py' }).FullName; .\.venv\Scripts\python.exe -m pytest -q --tb=line -rs $files tests/test_gradio_compat.py`.
- Real smoke: `.\.venv\Scripts\python.exe -m pytest -q -s -rs tests/test_tv6_fast_real_smoke.py`.
- Toàn dự án: `.\.venv\Scripts\python.exe -m pytest -q -rs tests --ignore=tests/test_tv6_fast_real_smoke.py`.

Real smoke chỉ skip khi `available_modes()` không có `fast`. Điều kiện đó phụ thuộc vào package, hai checkpoint được pin, SHA-256 của Boundary và RAM khả dụng ít nhất 2 GiB; không có biến môi trường riêng để bật smoke. Lượt cuối có 0 SKIP. Các biến `HF_HUB_OFFLINE` và `TRANSFORMERS_OFFLINE` xác nhận model chạy từ checkpoint cục bộ. Repo `vinai/phobert-base-v2` trả 403 với token hiện tại; Fast dùng cấu hình và tokenizer nhúng trong checkpoint Boundary, rồi nạp trọng số Doc từ checkpoint TV3, nên không cần tải backbone riêng. Ngưỡng Doc đọc từ checkpoint là `0.9757161305979631`.

## Fast real smoke

File `data/sample_debug.jsonl` có 20 ID duy nhất: 7 Human, 5 AI, 8 Mixed. Cả 20 mẫu đã được suy luận bằng `FastPredictor` và `PhoBERTBoundary` thật; sau đó suy luận lại mẫu đầu 3 lần và xác nhận tái sử dụng cùng hai model. Tổng cộng 23 lần inference.

Mỗi mẫu được kiểm tra `doc_score`, `doc_threshold`, `sent_probs` là xác suất hữu hạn trong [0, 1]; số xác suất bằng số câu; `b_hat == step_decode(sent_probs)` và nằm trong [0, N]; nhãn `Người`/`AI`/`Lai` phù hợp với score, threshold và boundary; nội dung hiển thị boundary khớp quy ước. C1 được kiểm tra về ID, loại mẫu, `doc_label`, `sentence_labels[i] == int(i >= boundary_sentence_idx)`, số span và `full_text[start:end] == sentence`. Span trên văn bản đã chuẩn hóa của pipeline cũng khớp từng câu trả về.

| Chỉ số đo được | Giá trị |
| --- | ---: |
| Khám phá mode và nạp Boundary | 18.224 giây |
| Nạp Doc | 3.352 giây |
| Inference mẫu đầu (sau khi nạp model) | 6.697 giây |
| Trung vị inference 20 mẫu | 4.519 giây |
| Tổng inference 20 mẫu | 101.725 giây |
| RSS đầu tiến trình | 144.8 MiB |
| RSS sau khi nạp model, trước inference | 2,092.6 MiB |
| RSS sau 20 mẫu | 2,123.3 MiB |
| RSS sau 3 lần lặp | 2,124.5 MiB |

RSS là resident memory của tiến trình Python trên máy Windows, không phải RAM container Docker. Thời gian có thể thay đổi theo máy và tải hệ thống. Kết quả smoke 20/20 chỉ xác nhận suy luận và hợp đồng dữ liệu; không phải accuracy 100% và không dùng để đánh giá chất lượng mô hình.

Lượt smoke chạy lại ngày 15/12/2026 cũng đạt 2 test, 40 subtest, 0 skip: khám phá mode/nạp Boundary 16.750 giây; nạp Doc 3.365 giây; trung vị inference 4.580 giây; tổng 20 mẫu 91.621 giây. RSS trước inference 2,092.9 MiB, sau 20 mẫu 1,249.5 MiB, sau 3 lần lặp 1,126.5 MiB. Số RSS giảm trong lượt này do bộ nhớ được thu hồi; hai lượt đo không chứng minh ổn định RAM dài hạn.

## Regression và giới hạn

Các unit test Fast/Lite/Full và giao diện TV6 đều PASS. Lite chưa chạy inference thật vì thiếu snapshot `vinai/phobert-base-v2` và RAM khả dụng dưới ngưỡng 8 GiB. Full chưa chạy inference thật vì môi trường không có CUDA/VRAM và cấu hình Transformers cần thiết. Không có test lỗi còn tồn tại. Docker/Web UI được nghiệm thu ở lượt riêng cùng ngày; xem [báo cáo Docker](tv6_docker_web_acceptance_2026-12-14.md). Kết quả smoke không đánh giá accuracy của Boundary; giới hạn chất lượng TV5 được giữ trong [tài liệu bàn giao](tv6_handover_test_report.md).
