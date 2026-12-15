# Hướng dẫn đọc báo cáo phát hiện văn bản tiếng Việt có phần do máy viết

Tài liệu đi cùng [báo cáo tiếng Anh](../reports/capstone/capstone.pdf) và [kết quả bổ sung trong PR #22](https://github.com/GMconqoor29/DL_Project/pull/22). Số mục, bảng và hình bên dưới theo bản báo cáo đã cập nhật. Có thể đọc mục 1, 2, 8, 9 và 12 trước để hiểu sản phẩm, sau đó quay lại phần dữ liệu và cách huấn luyện.

## Phần đầu — Abstract và Team contributions

Abstract tóm tắt ba việc khác nhau. Nhóm tạo các bài có nguồn gốc đã biết, thử xem mô hình tìm được bao nhiêu bài có phần do máy viết, rồi đo xem dấu bắt đầu có gần vị trí thật không. Cuối cùng nhóm đưa hai dự đoán lên website. Mô hình có điểm tốt nhất trong thí nghiệm và mô hình đã chạy được trên máy chủ có thể khác nhau.

Bảng 1 mô tả công việc theo thành viên. Đọc theo luồng xử lý sẽ dễ hơn. Nhóm dữ liệu chuẩn bị bài và đáp án. Nhóm trích đặc trưng tính điểm cho từng phần của bài. Một nhánh dự đoán cho cả bài, nhánh kia tìm vị trí. Khâu đánh giá đối chiếu với đáp án. Khâu triển khai nối hai nhánh vào website.

## 1. Introduction — Tình huống cần giải quyết

Một biên tập viên nhận bài báo sau. Đây là ví dụ tự dựng để học cách tính, không phải dự đoán thật của hệ thống.

| Câu | Bản thảo | Nguồn đã biết khi tạo ví dụ | Điểm máy viết giả định |
|---|---|---|---:|
| 1 | Sáng nay, thư viện mở lại phòng đọc. | Người | 0,05 |
| 2 | Phòng có thêm 60 chỗ ngồi. | Người | 0,10 |
| 3 | Lúc 8 giờ, một nửa số ghế đã có người. | Người | 0,55 |
| 4 | Sinh viên có thể đăng ký chỗ qua website. | Máy | 0,91 |
| 5 | Mỗi lượt đăng ký kéo dài hai giờ. | Máy | 0,85 |
| 6 | Thư viện đóng cửa lúc 21 giờ. | Máy | 0,95 |

Người viết đưa ba câu đầu cho mô hình ngôn ngữ rồi yêu cầu viết tiếp. Cả sáu câu cùng nói về thư viện. Tìm nơi đổi chủ đề sẽ không giúp ích nhiều. Nếu hệ thống chỉ báo cả bài đáng kiểm tra, biên tập viên vẫn phải đọc từ đầu. Nếu có thêm dấu ở câu 4, họ biết nên kiểm tra thông tin đăng ký chỗ trước.

Khi dùng website, người đọc chỉ cung cấp cột bản thảo. Cột nguồn được giữ riêng để chấm bài trong thí nghiệm. Văn bản nghe tự nhiên hoặc chứa thông tin sai đều chưa đủ để xác định ai viết.

## 2. Problem formulation — Đầu vào, đáp án và dự đoán

Hình 1 và Bảng 2–3 dùng hai cách đếm. Câu đầu tiên được đánh số 1. Điểm cắt lại đếm số câu do người viết đứng trước phần máy viết.

| Ký hiệu | Cách đọc | Ví dụ |
|---|---|---|
| x, sᵢ, N | Bài đang xét, câu thứ i, tổng số câu | x gồm s₁ đến s₆, N = 6 |
| y(x) | Nhãn đúng của cả bài. 1 khi có ít nhất một phần máy viết, 0 khi hoàn toàn do người viết | 1 |
| r(x), t | Điểm nghi ngờ của cả bài và ngưỡng để phát cảnh báo | Giả sử 0,72 và 0,60 |
| o(x) | Nhãn hệ thống dự đoán. Bằng 1 nếu r(x) ≥ t | 1 vì 0,72 ≥ 0,60 |
| pᵢ | Điểm mô hình gán cho khả năng câu i do máy viết | p₃ = 0,55 |
| b | Số câu người viết ở đầu bài theo đáp án | 3 |
| b̂ | Đọc là b mũ, số câu đầu hệ thống cho là do người viết | Nếu b̂ = 2, dấu ở câu 3 |
| b + 1, b̂ + 1 | Câu máy viết đầu tiên theo đáp án và dự đoán, nếu có | Câu 4 và câu 3 |
| b/N | Tỉ lệ số câu đứng trước chỗ chuyển | 3/6 = 0,5 |

Với b̂ = 2, hệ thống phát hiện đúng cả bài nhưng đánh dấu sớm một câu. Nếu b = 0 thì máy viết toàn bài. Nếu b = N thì toàn bài do người viết, không có câu N + 1 để đánh dấu.

Phạm vi hiện tại chỉ có một lần chuyển từ người sang máy. Chuỗi người – máy – người – máy cần ba điểm chuyển. Một số b̂ không thể biểu diễn cả ba. Điểm riêng từng câu có thể lên xuống nhưng chưa đủ để kết luận hệ thống tách được nhiều đoạn.

## 3. Related work — Các nghiên cứu trước giúp gì cho thiết kế

Gao và Van Vlasselaer giúp phân biệt tỉ lệ bị cảnh báo với tỉ lệ dự đoán đúng. Nếu không biết nguồn thật của bài, chỉ có thể đếm cảnh báo. ViDetect và VietBinoculars cung cấp bối cảnh tiếng Việt. SemEval phân biệt phát hiện cả bài với tìm chỗ chuyển. SeqXGPT gợi ý cách dùng tín hiệu theo câu.

Binoculars và Fast-DetectGPT cho nhóm cách so sánh với các phương pháp chưa học từ nhãn của dự án. RAID và các thử nghiệm về chỉnh sửa văn bản đặt ra hai phép thử riêng ở mục 10, gồm đổi mô hình viết và viết lại nội dung. Kết quả của các tác giả đó không phải số đo của nhóm.

## 4. System overview — Từ bài gửi lên đến kết quả

Hình 2 có hai đường đi song song. Nhánh tài liệu đọc toàn bộ bài và trả điểm r(x). Nhánh định vị giữ thứ tự câu, trả sáu điểm pᵢ rồi chọn b̂. Hai nhánh có thể bất đồng vì chúng được huấn luyện để giảm những loại lỗi khác nhau.

Trong mã nguồn, C1 là bản ghi văn bản kèm vị trí câu và đáp án. C2 lưu sẵn các số đo cho từng phần nhỏ của văn bản để dùng lại khi thử mô hình. C3 lưu dự đoán theo mã bài. Khi chấm, chương trình ghép dự đoán với đáp án đúng mã. Website nhận bài mới nên không có đáp án hay dự đoán lưu trước của bài đó.

## 5. Dataset and quality checks — Dữ liệu và cách kiểm tra

### 5.1. Ba tập dữ liệu trong Bảng 4

| Tập | Người | Máy toàn bài | Hỗn hợp | Tổng | Công việc |
|---|---:|---:|---:|---:|---|
| D_train | 1.000 | 1.000 | 1.500 | 3.500 | Học từ ví dụ có đáp án |
| D_valid | 220 | 199 | 330 | 749 | Chọn phiên bản mô hình và ngưỡng chính |
| D_test | 320 | 399 | 518 | 1.237 | Đánh giá sau khi đã chốt lựa chọn |
| Tổng | 1.540 | 1.598 | 2.348 | 5.486 | Bộ dữ liệu chính |

Có 4.705 bài tin tức, 486 bài Wikipedia và 295 trích đoạn sách. Vì gần 86% là tin tức, kết quả chung chịu ảnh hưởng lớn từ thể loại này. Trong tập kiểm tra, 399 + 518 = 917 bài có phần máy viết. Khi đo khoảng cách đến chỗ chuyển, chỉ 518 bài hỗn hợp có điểm chuyển ở bên trong. Khi chấm hai trường hợp thuần, mẫu số là 320 + 399 = 719.

### 5.2. Tạo bài hỗn hợp

Từ bài gốc có n câu, nhóm giữ k câu đầu và cho Qwen hoặc Llama viết tiếp. Với n = 10, k có thể từ 2 đến 8. Ký hiệu ⌊ ⌋ là làm tròn xuống. Hàm max đặt giới hạn dưới và min đặt giới hạn trên để mỗi phía có đủ câu. Phần viết tiếp có thể dài khác bản gốc nên N sau cùng có thể khác n. Số k đã giữ chính là b.

### 5.3–5.6. Hạn chế việc mô hình học mẹo

Các phiên bản cùng bài gốc được giữ trong cùng một tập. MinHash giúp tìm các cặp có thể gần trùng. Chỉ số Jaccard lấy số cụm ký tự chung chia cho số cụm khác nhau có trong ít nhất một bài. Nhóm còn kiểm tra xem độ dài, dấu câu hoặc cách ghép có tự tiết lộ nhãn hay không. Cả sáu phép thử đơn giản ở Bảng 6 đều dưới mốc sàng lọc 0,65. Điều đó chỉ loại bớt một số nghi ngờ đã kiểm tra.

Trong Bảng 5, hai người chấm 40 mẫu theo độ tự nhiên, tiếng Việt, mức lặp và độ bám chủ đề. Với mỗi mô hình viết, cả hai cùng cho 7/20 mẫu đạt đủ bốn tiêu chí. Hai người có thể rất đồng ý với nhau vì cùng đánh trượt nhiều mẫu. Gwet AC1 = 0,8572 đo mức nhất trí có hiệu chỉnh yếu tố ngẫu nhiên, không có nghĩa 85,72% bài viết tốt.

Hai nhóm riêng, mỗi nhóm 500 bài người viết, dùng để đặt rồi kiểm tra ngưỡng ít báo nhầm. Không cộng chúng vào 5.486 bài chính. Các bộ thử bên ngoài ở mục 10 cũng được tính riêng.

## 6. Feature extraction — Biến câu chữ thành các con số

Một token có thể là một từ, một phần của từ hoặc dấu câu. Sau cụm “Thư viện mở”, mô hình có thể dự đoán “cửa”, “lại” hoặc “thêm”. Giả sử nó cho “cửa” điểm 0,6, “lại” 0,3 và “thêm” 0,1. Nếu bài thật viết “lại”, lựa chọn đó đứng hạng 2. Đó là điểm cho từ tiếp theo, chưa phải điểm máy viết của cả câu.

### 6.1. Bảy số đo trong Bảng 7

M₁ và M₂ là hai mô hình cùng đọc phần văn bản phía trước. Pₜ và Qₜ lần lượt là danh sách xác suất mà hai mô hình gán cho các lựa chọn ở vị trí t. Ở đây t là vị trí token, khác với ngưỡng t ở mục 2. wₜ là token thật. v chạy qua các token có thể chọn. Ký hiệu Σ nghĩa là cộng các số hạng, log là logarit tự nhiên.

| Số đo | Cách hiểu |
|---|---|
| ℓ₁ₜ, ℓ₂ₜ | Log xác suất của token thật theo từng mô hình. Log của 0,3 xấp xỉ −1,20. Càng gần 0 thì lựa chọn càng dễ đoán. |
| Cₜ | Độ bất ngờ trung bình theo Q nếu lựa chọn xuất hiện theo P. Hai mô hình càng bất đồng về các lựa chọn quan trọng thì số này càng tăng khi giữ P cố định. |
| H₁ₜ, H₂ₜ | Entropy của từng mô hình. Một lựa chọn áp đảo cho độ bất định thấp hơn nhiều lựa chọn ngang nhau. |
| Vₜ | Phương sai của log xác suất theo P. Cho biết các giá trị dao động mạnh tới đâu. |
| Rₜ | Thứ hạng của token thật theo Q. Hạng 1 là lựa chọn có điểm cao nhất hoặc đồng hạng cao nhất. |

### 6.2–6.3. Ghép lại thành câu và bài

Nhóm lưu vị trí ký tự để biết token nào thuộc câu nào. Một số bài vượt giới hạn 1.024 token của bộ trích đặc trưng. Việc lặp điểm cuối cho phần bị cắt không cung cấp thêm bằng chứng về đoạn cuối.

Mười đặc trưng của bài gồm năm số tính từ điểm từng câu (trung bình, độ lệch chuẩn, chênh lệch hai nửa, mức giảm và mức tăng lớn nhất giữa hai câu liền nhau), ba số tính trực tiếp từ token (chênh lệch hai nửa, trung bình log thứ hạng, trung bình entropy) và hai điểm ở mục 7.1. Hai bài có cùng điểm trung bình vẫn có thể khác nhau ở mức thay đổi đột ngột giữa câu 3 và câu 4.

## 7. Methods — Các cách dự đoán

### 7.1. Chấm điểm khi chưa học từ nhãn của dự án

Zero-shot nghĩa là chưa dùng nhãn của dự án để huấn luyện bộ phân loại. Các mô hình ngôn ngữ đã được huấn luyện từ trước. Nhóm vẫn dùng tập kiểm định để đặt ngưỡng cảnh báo.

Likelihood tính độ dễ đoán của chữ thật. LogRank nhìn vào thứ hạng của chữ đó. Entropy nhìn vào mức phân vân trước khi biết chữ thật. Một mô hình có thể rất tự tin vào “cửa” nhưng bài lại viết “thêm”, nên ba đại lượng này đo những điều khác nhau.

Binoculars dùng tỉ số B giữa độ bất ngờ với chữ thật và độ bất ngờ dự kiến khi so hai mô hình. Fast-DetectGPT dùng D để đo log xác suất quan sát lệch khỏi mức kỳ vọng bao nhiêu sau khi chia cho độ dao động. Dấu √ là căn bậc hai. L là số token được chấm. Nhóm xuất −B và D để điểm cao hơn cùng chỉ về phía máy viết. Khi ghép đặc trưng, nhóm dùng B và D/√L. Cặp đầy đủ dùng hai phiên bản PhoGPT, cặp nhẹ dùng hai phiên bản Qwen nhỏ.

### 7.2. Đọc cả bài

| Phương pháp | Thông tin được dùng |
|---|---|
| Logistic regression, LightGBM | Chỉ đọc mười số tóm tắt. Một cách kết hợp tuyến tính, cách kia kết hợp nhiều cây quyết định. |
| PhoBERT Doc | Đọc chữ tiếng Việt theo các cửa sổ chồng nhau, học cách đặt trọng số cho từng cửa sổ. |
| Hybrid | Ghép phần biểu diễn của PhoBERT với mười đặc trưng từ cặp PhoGPT. |
| Hybrid Lite | Giữ PhoBERT, thay cặp trích đặc trưng bằng Qwen nhỏ. |
| Qwen với QLoRA | Giữ phần lớn trọng số Qwen ở dạng nén, chỉ học các phần điều chỉnh nhỏ và lớp phân loại. |

Trong công thức Hybrid, h là dãy số tóm tắt nội dung, f là mười đặc trưng. LayerNorm đưa các thành phần của h về thang đo phù hợp, ký hiệu ∥ ghép hai dãy. MLP là mạng nhỏ học cách kết hợp chúng. Hàm sigmoid σ đưa kết quả về khoảng từ 0 đến 1. Điểm 0,72 không có nghĩa 72% số câu do máy viết.

### 7.3–7.5. Đọc từng câu và tìm điểm chuyển

Hình 3 cho thấy PhoBERT Boundary đọc các nhóm tối đa năm câu để hiểu ngữ cảnh. SeqXGPT dùng các số đo theo token, tìm mẫu cục bộ bằng phép tích chập rồi gộp theo câu. BiLSTM đọc chuỗi theo cả hai chiều để xét câu trước và sau. Hai cách đều tạo ra dãy pᵢ.

Raw lấy câu đầu đạt 0,5. Với ví dụ thư viện, câu 3 có điểm 0,55 nên dấu sớm một câu. Moving average làm mượt bằng điểm của câu lân cận, có thể làm mờ chỗ chuyển thật. Step decoding thử mọi cách cắt từ 0 đến 6. Với mỗi vị trí j, nó cộng log(1 − pᵢ) ở phần người và log(pᵢ) ở phần máy. Argmax là chọn j có tổng lớn nhất.

Khi so j = 2 với j = 3, chỉ câu 3 đổi phía. Điểm 0,55 cho máy lớn hơn 0,45 cho người, nên j = 2 thắng. Nếu thay 0,55 bằng 0,15 thì j = 3 thắng và dấu trở về câu 4. Cách chọn một mốc có thể giảm lỗi do một câu bất thường, nhưng không đảm bảo luôn hiệu quả hơn raw.

## 8. Document experiments — Chấm kết quả ở cấp bài

### 8.1–8.3. Đọc một dòng kết quả từ số đếm thật

Lấy Qwen với QLoRA ở ngưỡng chính trong Bảng 10. Có 1.237 bài kiểm tra. Từ 840 cảnh báo đúng và 30 cảnh báo nhầm, có thể tự dựng lại cả bảng dưới đây.

| Đáp án | Bị cảnh báo | Không bị cảnh báo | Tổng |
|---|---:|---:|---:|
| Có phần máy viết | 840 đúng (TP) | 77 bỏ sót (FN) | 917 |
| Toàn người viết | 30 báo nhầm (FP) | 290 đúng (TN) | 320 |
| Tổng | 870 | 367 | 1.237 |

| Chỉ số | Tính trên các bài nào | Kết quả |
|---|---|---:|
| Precision | Trong số bài bị cảnh báo, bao nhiêu bài thực sự có phần máy viết | 840/870 = 96,55% |
| Recall hay TPR | Trong số bài có phần máy viết, tìm được bao nhiêu | 840/917 = 91,60% |
| FPR | Trong số bài hoàn toàn do người viết, báo nhầm bao nhiêu | 30/320 = 9,38% |
| Accuracy | Trong toàn bộ bài, phân loại đúng bao nhiêu | 1.130/1.237 = 91,35% |
| F1 lớp có phần máy viết | Kết hợp precision và recall qua 2TP/(2TP + FP + FN) | 1.680/1.787 ≈ 0,940 |
| F1 lớp người | Đổi vai hai lớp và tính lại F1 | 580/687 ≈ 0,844 |
| Macro-F1 | Lấy trung bình hai F1 để hai lớp có trọng số bằng nhau | ≈ 0,892 |

Trong công thức Precision của báo cáo, dấu ngoặc nhọn gom các bài thỏa điều kiện. Hai vạch đứng quanh một tập nghĩa là đếm số phần tử. Tử số cần cả nhãn đúng lẫn dự đoán bằng 1, mẫu số chỉ cần dự đoán bằng 1.

AUROC đánh giá thứ tự trước khi đặt ngưỡng. Lấy ngẫu nhiên một bài có phần máy viết và một bài người viết, rồi xem bài nào được điểm cao hơn. Nếu hòa, tính nửa lần đúng. AUROC 0,975 trên tập chính tương ứng khoảng 97,5% số cặp được xếp đúng theo quy ước này. Không thể suy ra con số đó từ bảng bốn ô ở một ngưỡng.

### 8.4–8.6. Chọn lần chạy và đặt ngưỡng

Trong Bảng 8, PhoBERT đạt AUROC 0,896, Hybrid 0,924, Hybrid Lite 0,946 và QLoRA 0,975. Hybrid hơn PhoBERT về xếp hạng nhưng macro-F1 chỉ tăng khoảng 0,0033 ở hai lần chạy được chọn. Khi một cặp bài đổi thứ tự mà vẫn cùng nằm phía trên ngưỡng, số cảnh báo không đổi.

Bảng 9 lặp lại huấn luyện mô hình cấp bài với ba seed. Seed là số khởi tạo các lựa chọn ngẫu nhiên, chẳng hạn thứ tự đưa bài vào học. Bản PhoBERT Doc được chọn dùng seed 43, Hybrid dùng 42. Seed 44 ở mục 9.3 thuộc thí nghiệm định vị khác.

Ngưỡng chính tối đa hóa chỉ số Youden, tức TPR − FPR trên tập kiểm định. Ngưỡng chặt hơn cho phép tối đa 5 cảnh báo nhầm trên 500 bài người viết riêng. Với QLoRA, khi siết ngưỡng, số báo nhầm trên 320 bài người giảm từ 30 xuống 6, nhưng số phát hiện đúng cũng giảm từ 840 xuống 620. Biên tập viên bớt phải kiểm tra 24 bài người, đổi lại bỏ sót thêm 220 bài có phần máy viết.

Bảng 11 thêm 500 bài người mới vào 320 bài cũ. QLoRA báo nhầm 11/820 = 1,34%. Mục tiêu 1% đặt trên dữ liệu kiểm định không bảo đảm đạt đúng 1% ở dữ liệu mới. Nếu ngoài thực tế phần lớn bài do người viết, precision cũng có thể thấp hơn đáng kể dù TPR và FPR giữ nguyên.

### 8.7–8.8. Độ dài, thể loại và vị trí chuyển

Bảng 12 chia theo độ dài và loại văn bản. Bảng 13 so sánh các mô hình viết khi tạo toàn bài và khi chỉ viết tiếp. Hình 4 cho thấy AUROC của Hybrid Lite giảm từ 0,975 ở nhóm chuyển sớm xuống 0,828 ở nhóm chuyển muộn. Nếu chỉ có đoạn kết do máy viết, tín hiệu của nó dễ bị lấn át trong điểm chung. Các nhóm gồm những bài khác nhau nên chưa tách riêng được tác động của độ dài.

## 9. Boundary experiments — Chấm vị trí bắt đầu

### 9.1. Đọc MAE, Acc@k và Sentence F1

Trong ví dụ thư viện, b = 3 và b̂ = 2. Sai số tuyệt đối |3 − 2| = 1 câu. Dấu | | quanh một số lấy độ lớn, bỏ dấu âm. Nếu ba bài lệch lần lượt 0, 1 và 5 câu thì MAE = (0 + 1 + 5)/3 = 2 câu. Tập D_mixed trong công thức là 518 bài hỗn hợp. MAE càng thấp càng tốt.

Acc@0 yêu cầu đúng chính xác. Acc@1 chấp nhận đúng hoặc lệch một câu về hai phía. Acc@2 cho phép lệch tối đa hai câu. Trong ba bài vừa nêu, Acc@0 = 1/3 còn Acc@1 = 2/3. Ký hiệu k ở đây là khoảng sai số chấp nhận được, khác k trong bước tạo dữ liệu.

Sentence F1 chấm từng câu trên tổng số 14.701 câu. Với ví dụ sáu câu, nếu đánh dấu từ câu 3 thì bắt đúng cả ba câu máy viết và nhận nhầm một câu người. Precision ở cấp câu là 3/4, recall là 3/3, F1 là 6/7. Pure accuracy chỉ xét 719 bài thuần và yêu cầu dự đoán đúng đầu hoặc cuối bài. Các chỉ số này có mẫu số khác nhau.

### 9.2. Đọc Bảng 14–15

| Cách đặt dấu | MAE giảm là tốt | Đúng hoặc lệch tối đa một câu |
|---|---:|---:|
| Đoán giữa bài | 2,0309 | 46,14% |
| PhoBERT ban đầu, một điểm cắt | 2,3378 | 49,23% |
| SeqXGPT, một điểm cắt | 1,6834 | 56,56% |
| SeqXGPT Lite, một điểm cắt | 1,5560 | 65,44% |
| SeqXGPT Lite, raw | 1,5174 | 65,64% |

Đoán giữa bài không cần đọc nội dung. Đây là mốc so sánh hợp lý vì trung vị vị trí chuyển trong dữ liệu huấn luyện đúng bằng nửa bài. Với ví dụ thư viện, phương pháp này tình cờ đúng tuyệt đối. Nó lại luôn đặt dấu ở giữa ngay cả khi toàn bài do người viết.

Trong các cách chỉ cho phép một mốc theo quy tắc step, Lite đạt 339/518 bài trong phạm vi một câu. Nếu chỉ tối ưu MAE trong Bảng 15 thì Lite raw còn thấp hơn. Không nên gọi step là tốt nhất cho mọi tiêu chí.

### 9.3. Kết quả mới của PR #22 trong Bảng 16

Một epoch là một lượt đi qua dữ liệu huấn luyện. Một seed khởi đầu một lần huấn luyện độc lập. Checkpoint là trạng thái đã lưu để dùng lại. BCE là mức phạt khi dự đoán lệch nhãn, đặc biệt lớn khi mô hình rất tự tin mà đoán sai. Nhóm chọn checkpoint có BCE thấp trên D_valid trước khi đọc kết quả D_test.

| Seed | Số epoch chạy | Epoch giữ lại | BCE kiểm định | F1 câu | MAE | Acc@1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 4 | 1 | 0,9313 | 0,7850 | 3,8977 | 20,27% |
| 43 | 5 | 2 | 1,2468 | 0,8217 | 3,0212 | 33,59% |
| 44 | 5 | 2 | 0,6387 | 0,8595 | 2,1853 | 53,09% |

Chọn seed 44 vì 0,6387 là BCE kiểm định thấp nhất. Trong 518 bài hỗn hợp, mô hình này đặt đúng 138 mốc, đặt 275 mốc trong phạm vi một câu, tính cả 138 mốc đúng. Nó thường xuyên ở gần hơn cách đoán giữa bài theo Acc@1, nhưng các lần lệch xa khiến MAE vẫn cao hơn. MAE phạt lệch mười câu gấp năm lần lệch hai câu, còn Acc@1 tính cả hai trường hợp là trượt.

Trung bình ba lần là 3,0347 ± 0,6991 câu. Phần sau dấu ± là độ lệch chuẩn giữa ba lần chạy. Nếu chỉ báo cáo 2,1853 thì người đọc không thấy hai lần còn lại kém ổn định tới đâu.

Khi so bản mới được chọn với bản cũ trên cùng các bài, MAE giảm 0,1525 câu. Khoảng tin cậy 95% của hiệu mới trừ cũ là [−0,3441; 0,0185]. Cả giảm và tăng nhẹ đều phù hợp với kết quả này. Hai lần chạy còn khác seed nên chưa tách được tác dụng riêng của cách huấn luyện mới. Độ chính xác trên bài thuần giảm 4,31 điểm phần trăm. Phép thử đảo nhãn ở mục 13.3 cũng chưa đạt kỳ vọng.

### 9.4. Khi phần máy viết bắt đầu muộn

Hình 5 dùng các bản ban đầu. Với PhoBERT, sai số tăng từ 1,61 câu khi chuyển sớm lên 3,13 khi chuyển muộn. Lite tăng từ 1,43 lên 1,67. Muốn biết dấu thường sớm hay muộn cần xem hiệu có dấu b̂ − b, vì MAE đã bỏ chiều của lỗi.

## 10. Generalization and robustness — Đổi nguồn và sửa câu chữ

Bảng 17 chia theo mô hình viết. ID gồm 389 bài thuộc nhóm quen với Qwen và Sailor2. OOD gồm 848 bài thuộc nhóm giữ lại để thử với Llama và Gemma. Mỗi nhóm có cả bài người để làm đối chứng. Chỉ Qwen và Llama đóng góp bài hỗn hợp. Vì vậy 398 bài hỗn hợp OOD chỉ phản ánh khả năng tìm chỗ chuyển với Llama. PhoBERT mới lệch trung bình 2,2161 câu ở đây, so với 1,6181 của Lite. QLoRA đạt AUROC 0,965 trên bài OOD ở cấp tài liệu, không phải độ chính xác tìm câu.

Bảng 18–20 và Hình 6 mở rộng sang ST1 gồm 911 đoạn văn học, ST2 gồm 1.000 bài tin tức với các mô hình thương mại và ST3 gồm 3.872 mẫu liên quan đến viết lại. Trên ST3, Hybrid có AUROC trung bình 0,947 nhưng macro-F1 chỉ 0,524. Bài máy vẫn thường xếp trên bài người, song nhiều điểm cùng rơi xuống dưới ngưỡng cũ. Với seed 42, recall giảm từ 79,4% xuống 56,9%. Các lần viết lại có số mẫu khác nhau sau lọc nên không thể quy mọi thay đổi cho thao tác biên tập.

## 11. Error analysis — Đọc một lỗi thật

Bảng 21 ghi lại các bài dùng kiểm tra phần mềm. Với bài Wikipedia bảy câu do người viết, website hiển thị 49,9/100 nên không cảnh báo cả bài. Nhánh định vị lại cho b̂ = 0, tức đánh dấu từ câu 1. Kết luận cấp bài đúng trong khi gợi ý cấp câu sai cả đoạn. Dấu gạch ngang trong bảng nghĩa là nhật ký không lưu vị trí, không phải vị trí bằng 0. Các ví dụ này giúp tìm hiểu lỗi, không dùng để ước lượng tỉ lệ lỗi chung.

## 12. The website — Phiên bản đang chạy

Hình 7 minh họa thao tác dán bài và xem kết quả. Website đặt ngưỡng của mô hình tại điểm hiển thị 50/100. Người đọc chỉ nên hiểu số này cho biết bài ở phía nào của ngưỡng và cách ngưỡng bao xa trên thang hiển thị. Các điểm từng câu và dấu bắt đầu là thông tin riêng.

| Chế độ ở Bảng 22 | Phát hiện bài | Định vị | Đã kiểm tra |
|---|---|---|---|
| Fast | PhoBERT Doc | PhoBERT Boundary ban đầu | Chạy thật trên CPU, 4/4 yêu cầu qua Docker hoàn tất |
| Lite | Hybrid Lite | SeqXGPT Lite | Đã thử phần kết nối, chưa xác nhận toàn bộ mô hình chạy thật trên máy thử |
| Full | Hybrid | SeqXGPT | Đã thử phần kết nối, cần GPU phù hợp để chạy đầy đủ |

Docker đóng gói chương trình cùng môi trường chạy. Bốn yêu cầu chạy xong cho thấy đường xử lý hoạt động, không có nghĩa bốn dự đoán đúng. PR #22 chưa thay mô hình Fast. QLoRA cũng chưa nằm trong ba cấu hình này. Website nhận từ 50 từ và ba câu, trong khi dữ liệu chính bắt đầu ở 150 từ và sáu câu. Ví dụ ngắn ở mục 1 chỉ minh họa cách đếm.

## 13. Difficulties, ethics and threats to validity — Các phép kiểm tra và giới hạn

### 13.1–13.2. Dấu vết ngoài ý muốn và cách chia tập

Một quy trình cũ khiến nhiều câu viết tiếp mở đầu bằng “Ở”. Mô hình có thể học dấu vết này. Nhóm sửa cách kết thúc lời nhắc và kiểm tra quanh chỗ ghép. Lần đánh giá cũ cũng từng xếp cả 320 bài người vào ID. Khi đó OOD không có bài người để so cặp, nên không thể diễn giải AUROC OOD. Nhóm tính lại theo nhóm đã ghi sẵn. Các kết quả gộp vẫn dùng cùng bài.

Hình 8 là lịch sử của bản cũ, seed 42, tốt nhất ở epoch 4. Khi lỗi trên dữ liệu học tiếp tục giảm nhưng lỗi trên tập kiểm định tăng, mô hình có thể đang học quá sát các ví dụ đã thấy. Bảng 16 dùng lịch huấn luyện mới, nên seed 42 ở đó chọn epoch 1.

### 13.3. Phép thử đảo nhãn

Hãy hình dung tráo đáp án giữa các câu trong tập học nhưng giữ nguyên đáp án tập kiểm định. Nếu điểm dự đoán không còn thông tin về nguồn viết, khả năng xếp một câu máy trên một câu người sẽ gần 0,5. Thực tế AUROC cấp câu đạt 0,5770 trên 749 bài kiểm định. Khi lấy mẫu lại 1.000 lần theo bài, khoảng 95% là [0,5498; 0,6024], không chứa 0,5.

Nhóm đã chạy đối chứng nhưng chưa giải thích được phần tín hiệu còn lại. Kết quả này chưa chứng minh dữ liệu bị rò rỉ. Có thể kiểm tra tiếp bằng nhiều lần tráo, một mô hình chỉ biết vị trí câu và một đối chứng dùng bộ mã hóa có sẵn trước khi học thêm. Đây là các đề xuất chưa có kết quả.

### 13.4–13.5. Cách sử dụng kết quả

Một cảnh báo chỉ gợi ý đoạn cần kiểm tra. Nó không xác định được danh tính người viết hay chứng minh gian lận. Dữ liệu thiên về tin tức, các bài hỗn hợp được ghép có chủ đích, và nhiều phiên bản cùng bài có thể mắc lỗi giống nhau. Không nên lấy điểm kiểm tra này làm cam kết cho mọi thể loại.

## 14. Conclusion and future work — Điều đã làm được

Trong các lần chạy đã đo, QLoRA xếp hạng tốt nhất ở nhóm mô hình viết chưa gặp. SeqXGPT Lite định vị tốt nhất trong các cách dùng một điểm cắt theo quy tắc step. Fast là cấu hình đã chạy thật trên máy thử. Ba kết luận dùng ba tiêu chí riêng.

Để xử lý người – máy – người – máy, cần dữ liệu có nhiều điểm chuyển thật, đầu ra cho phép nhiều đoạn và phép đo số đoạn tìm đúng hoặc bỏ sót. Lịch sử sửa bài sẽ giúp biết nguồn từng đoạn. Hiện chưa có thí nghiệm chứng minh khả năng này.

## 15. References — Cách tra nguồn

Số trong ngoặc vuông trỏ đến tài liệu theo thứ tự xuất hiện. Khi đọc một phương pháp, tìm tên bài gốc trong mục 15. Khi kiểm tra điểm số do nhóm đo, xem bản ghi ở Phụ lục D. Một bài báo mô tả mô hình không xác nhận kết quả chạy riêng của nhóm.

## A. Dữ liệu và phạm vi tái sử dụng

Bảng 23–25 liệt kê nguồn, điều kiện sử dụng ghi trên trang dữ liệu, độ dài và phân bố nguồn sinh. Mã bài dùng để ghép kết quả, mã bài gốc dùng để giữ các phiên bản liên quan trong cùng tập. Khoảng ký tự lưu vị trí câu trong chuỗi. Độ dài theo từ tách bằng khoảng trắng khác số token mà từng mô hình đọc.

## B. Đọc cấu hình huấn luyện

Bảng 26–27 ghi lại cách huấn luyện. Encoder chuyển chữ thành dãy số, head chuyển dãy số thành dự đoán. Learning rate là mức điều chỉnh trọng số sau một lần cập nhật. Bản mới dùng 2 × 10⁻⁵ = 0,00002 cho encoder và 10⁻³ = 0,001 cho head. Warm-up 10% tăng dần mức học trong phần đầu. Weight decay hạn chế trọng số tăng quá lớn.

Batch là một nhóm ví dụ được xử lý cùng nhau. Accumulation 4 tích lũy thông tin của bốn bước trước khi cập nhật. Dropout tạm bỏ ngẫu nhiên một phần tín hiệu khi học. Patience 3 cho phép ba lượt liên tiếp không cải thiện trước khi dừng. Stride là khoảng dịch giữa hai cửa sổ. Cửa sổ 256 token với stride 128 chồng nhau 128 token.

## C. Cách đọc khoảng sai số và bảng bổ sung

Bảng 28–33 ghi ngưỡng riêng từng mô hình, số báo nhầm, chênh lệch và khoảng bất định. Hình 9 so sánh khoảng ước lượng tỉ lệ báo nhầm với mục tiêu 1%. Khoảng Wilson trong Bảng 33 dùng cho một tỉ lệ tính từ số lần đúng trên tổng số lần thử.

Bootstrap lấy lại các bài có hoàn lại nên một bài có thể xuất hiện nhiều lần trong một lượt. Khi so hai mô hình theo cặp, cả hai dùng chính các bài được rút ở lượt đó. Hiệu A − B âm là có lợi cho A khi xét MAE, nhưng bất lợi khi xét F1. Khoảng tin cậy phản ánh độ bất định do mẫu bài với mô hình đã cố định. Độ lệch chuẩn qua seed phản ánh sự khác biệt do huấn luyện lại. Hai đại lượng không thay thế nhau.

## D. Tìm bằng chứng trong kho mã nguồn

| Nội dung cần kiểm tra | Tệp nên mở |
|---|---|
| Kế hoạch và phạm vi | [PROJECT_PLAN.md](PROJECT_PLAN.md) |
| Số liệu các lần chạy ban đầu | [Kết quả gốc](../reports/tv5_results/main_summary.json) |
| Cách chuyển điểm câu thành một mốc | [smoothing.py](../src/models/smoothing.py) |
| Cách tính chỉ số | [metrics.py](../src/evaluation/metrics.py) |
| Bảng 16 và 17 | [Từng lần chạy](../reports/tv5_review_v2/main_summary.json) và [trung bình](../reports/tv5_review_v2/seed_summary.json) |
| So sánh trên cùng bài | [Bản mới và bản cũ](../reports/tv5_review_v2/v2_vs_v1.json) và [đối chiếu SeqXGPT](../reports/tv5_review_v2/paired_summary.json) |
| Kết quả đảo nhãn | [sanity_check.json](../reports/tv5_review_v2/sanity_check.json) |
| Cách hiển thị kết quả | [app/main.py](../app/main.py) |

Bảng 34–35 trong báo cáo liệt kê thêm mã huấn luyện, đường dẫn đầu vào và đầu ra. Các bản tổng hợp đủ để đối chiếu các số đã công bố. Việc chạy lại mô hình cần thêm trọng số và dữ liệu dự đoán chi tiết không nằm trong PR #22.
