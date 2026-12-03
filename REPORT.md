# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (cấu hình chuẩn xuyên suốt các vòng: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh cố định (10 ảnh/đoạn từ 3 đoạn ghi `R04`, `R05`, `R06`), tổng 109 box gồm `car`: 91, `truck`: 8, `pedestrian`: 10 (SHA-256 của `labels/test.xml`: `59e51090e42d6910b9533a7bf8f94b5ccaf503d8eb2a7e1857f6d04e66345a15`). Tổng dữ liệu train sau 3 vòng là 50 ảnh / 164 box (`round0`: 20 ảnh – 42 `car`, 4 `truck`, 6 `pedestrian`; `round1`: 15 ảnh – 59 `car`, 3 `truck`, 4 `pedestrian`; `round2`: 15 ảnh – 41 `car`, 1 `truck`, 4 `pedestrian`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng lệnh `python tools/al.py init --seed 42` để chọn ngẫu nhiên có kiểm soát 20 ảnh trải đều qua 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`, mỗi đoạn 2–3 ảnh) và đảm bảo các ảnh cùng đoạn cách nhau ít nhất 3 giây, tránh trùng lặp bối cảnh liên tiếp để tập train ban đầu đa dạng hơn.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  1. Rơ-moóc khung lưới che xe kéo phía trước (ví dụ `d19_060.jpg`, `d19_167.jpg`) bỏ hẳn rơ-moóc, không gán khi không nhìn rõ thân xe kéo.
  2. Xe bán tải lắp thùng kín/thùng chuyên dụng cao phía sau (ví dụ `d19_196.jpg`) gán `truck`, còn bán tải thùng hở thấp chuẩn gán `car`.
  3. Với vật nhỏ ở xa, vẽ ôm sát đúng mép thật — nếu hiện màu cam (`< 16 px`) thì xóa bỏ thay vì kéo rộng box lên đủ 16 px (áp dụng nghiêm ở `round2` sau khi nhận ra ở các vòng đầu có xu hướng mở rộng box xe nhỏ làm lỏng biên).

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.616 | 0.816 | 0.734 | 0.773 | 0.810 | 0.363 | 0.674 |
| round0 | 20 | 0.682 | 0.860 | 0.844 | 0.852 | 0.934 | 0.569 | 0.542 |
| round1 | 35 | 0.676 | 0.873 | 0.817 | 0.844 | 0.930 | 0.543 | 0.554 |
| round2 | 50 | 0.753 | 0.886 | 0.853 | 0.869 | 0.920 | 0.696 | 0.643 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 7 / 0 / 8 / 16 | `d19_060.jpg` (uncertainty `0.9484`), `d19_167.jpg` (`0.9350`): xuất hiện rơ-moóc khung lưới tối màu che xe kéo giữa làn đường cạnh xe bán tải trắng và xe tải phía xa trong điều kiện ánh sáng tương phản mạnh, khiến model vòng 0 sinh nhiều box `car` thừa và độ tin cậy dao động quanh 0,5. |
| round2 | 15 / 15 | 23 / 18 / 1 / 4 / 11 | `d19_196.jpg` (`0.8622`) có xe bán tải lắp thùng kín màu trắng đi ngang ngã tư ngược sáng mạnh + bóng râm đậm làm model phân vân giữa `car` và `truck`; `d19_192.jpg` (`0.7947`) có người đi bộ đứng sát cột đèn giao thông giao với dãy xe cắt ngang phía sau. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Sau 3 lượt train tích lũy lên 50 ảnh (`round2`), `mAP50` tăng từ `0.616` (`baseline`) → `0.682` (`round0`) → `0.676` (`round1`) → `0.753` (`round2`, tăng `+0.137`). Theo từng lớp từ `baseline` đến `round2`: `car` AP50 tăng `0.810 → 0.934 → 0.930 → 0.920` (`+0.110`), `truck` AP50 tăng `0.363 → 0.569 → 0.543 → 0.696` (`+0.333`), còn `pedestrian` AP50 đạt `0.674 → 0.542 → 0.554 → 0.643` (giảm nhẹ `-0.031` so với COCO nhưng hồi phục `+0.101` so với `round0`). Precision tổng tăng đều qua mọi vòng (`0.816 → 0.860 → 0.873 → 0.886`) và F1 tăng từ `0.773` lên `0.869`. Riêng ở `round1`, `mAP50` giảm nhẹ `-0.006` nhưng Precision và F1 lớp `truck` tăng mạnh nhờ xóa 16 box thừa (như rơ-moóc), tạo đà bật lên mạnh ở `round2` khi siết chặt 18 box lỏng và xóa 11 box thừa / `< 16 px`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**:
  - **Cải thiện nhiều nhất (`truck`, `+0.333` AP50):** Baseline COCO thường nhận nhầm xe bán tải thông thường và rơ-moóc thành `truck` (FP = 10, Precision chỉ `0.333`). Sau khi học theo guideline của bài lab và được sửa/xóa nhãn thừa qua vòng 1–2, model tách rạch ròi `car`/`truck` hơn, kéo FP của `truck` từ 10 xuống còn 1, Precision tăng lên `0.857` và F1 tăng từ `0.435` lên `0.800`.
  - **Kém nhất (`pedestrian`, `-0.031` so với baseline):** Đạt AP50 `0.643` (Recall chỉ `0.400`, FN = 6/10) do mất cân bằng dữ liệu nặng (cả 50 ảnh train chỉ có 14 box `pedestrian` so với 142 box `car`), người đi bộ kích thước hẹp, dễ bị khuất bóng cây/xe nên khi fine-tune với ít mẫu bị quên một phần biểu diễn sẵn có của COCO.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Bỏ sót (FN):** `d19_042.jpg` — bỏ sót `pedestrian` (box test `[367, 130, 381, 164]`, cao 34 px) đứng dưới tán cây tối đậm bên phải cạnh biển STOP (và 1 `car` nhỏ cao 16 px ở xa). *Giả thuyết:* người mặc đồ tối trùng màu bóng râm dày đặc tạo độ tương phản thấp, đứng sát thân cây/biển báo và số mẫu `pedestrian` trong tập train quá ít (14 box). *(Ngoài ra có thể đối chiếu thêm `d19_266.jpg` bỏ sót 2 người đứng xếp hành lý sát cốp xe đen bị che khuất một phần).*
  - **Nhận nhầm (FP):** `d19_070.jpg` — model dự đoán nhầm `car` (conf `0.310`, IoU `0.88` với nhãn thật `truck` `[324, 122, 480, 194]`) lên xe dịch vụ màu trắng có thùng dụng cụ & thang chuyên dụng ở mép phải. *Giả thuyết:* đầu cabin xe giống bán tải `car`, trong khi tập train bị lệch mạnh về `car` (142 box `car` so với chỉ 8 box `truck`), nên model thiên lệch gán thêm nhãn `car` cho xe bán tải lắp thùng chuyên dụng. *(Tương tự ở `d19_272.jpg` dự đoán nhầm `car` conf `0.445`, IoU `0.78` lên xe dịch vụ màu trắng bị che một phần).*
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**: Vòng 0 phân bố đều qua 7 đoạn ghi (2–3 ảnh/đoạn), gồm nhiều khung hình đường thoáng, ánh sáng rõ. Ngược lại, vòng 1 và 2 model chọn tập trung vào các đoạn khó (vòng 1 gom 6/15 ảnh ở `R07`; vòng 2 tập trung `R01`, `R08`, `R03`) chứa cảnh ngược sáng mạnh, bóng râm sâu, rơ-moóc khung lưới, bán tải lắp thùng chuyên dụng, xe đỗ chồng lớp và người đứng sát vật cản — đồng thời điểm bất định cao nhất giảm dần qua các vòng (`0.9484` → `0.8622` → `0.5335`).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**: Quy mô test rất nhỏ (30 ảnh, trong đó chỉ có 8 box `truck` và 10 box `pedestrian`) nên chỉ cần thay đổi 1–2 dự đoán đúng/sai là AP50 của `truck`/`pedestrian` đã dao động hơn 10% (phương sai cao, dễ nhiễu khi so sánh giữa các vòng). Ngoài ra, 3 đoạn ghi (`R04`, `R05`, `R06`) chỉ đại diện một vài tuyến đường ban ngày trời quang, có sự tương quan khung hình trong cùng tuyến nên chưa đo được khả năng tổng quát hóa sang ban đêm, trời mưa, cao tốc hay góc camera khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**: Tôi dừng ở `round2` (50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning bắt buộc, `mAP50` đạt `0.753` (`+0.137` so với baseline), độ bất định của các ảnh đứng đầu vòng kế tiếp đã giảm xuống `0.5335` và xuất hiện ảnh 0 box nhận điểm `0.5000` cho thấy lợi ích biên đang chậm lại. Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp `round3` kết hợp ưu tiên chọn thêm ảnh chứa `pedestrian` và `truck` để khắc phục mất cân bằng lớp; (2) mở rộng bộ test độc lập từ nhiều đoạn ghi hơn để giảm phương sai phép đo; (3) thử nghiệm ở nhánh riêng với `yolo26s.pt` hoặc unfreeze sâu hơn (tách khỏi chuỗi so sánh chính) để cải thiện phát hiện người đi bộ nhỏ và vùng tối.
