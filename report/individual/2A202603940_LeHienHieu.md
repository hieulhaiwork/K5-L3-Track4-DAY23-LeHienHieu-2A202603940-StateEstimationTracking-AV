# Day 23 · Báo cáo · nhánh AV

- Họ tên: Le Hien Hieu
- MSSV: 2A202603940
- Nhánh chính: AV
- Nền tảng chạy: `python 3.12.10 · numpy 2.5.5 · Windows AMD64`
- Dùng AI thế nào (nếu có): Tôi trực tiếp rà soát toàn bộ solution.py, kiểm tra logic triển khai và đối chiếu từng số liệu trong báo cáo với results.json cùng các tệp results/*.csv. Dựa trên phần rà soát này, tôi xác định các TODO và bonus cần hoàn thiện, xây dựng dự đoán trước khi chạy và sử dụng Codex hỗ trợ triển khai, thực hiện các thí nghiệm A–D cho AV. Sau đó, tôi tiếp tục dùng Antigravity để kiểm tra độc lập kết quả, khôi phục sạch thư mục nhánh phụ không thuộc phạm vi nộp (src/robot/), bổ sung phân tích lỗi diagnose và trình xem, đánh giá chuyên sâu thí nghiệm D cùng bonus ORU, đồng thời thực hiện kiểm chứng tái lập cuối cùng.

Trừ khi ghi rõ khác, các metric dưới đây là trung bình trên 4 seed của split và mật độ được nêu. Số liệu trích trực tiếp từ [results.json](../../src/av/results.json) và các tệp CSV trong `src/av/results/`.

## 1. TODO

Kết quả `python -m pytest -q tests`: `24 passed in 1.19s` (gồm cả test bonus `oru_reupdate`; cả 7 TODO đều đạt `ok` qua `python run_lab.py check --mssv 2A202603940`).

Một TODO thấy khó nhất và lỗi đầu tiên dễ mắc: **TODO 4 (`associate`)** vì phải giữ đúng thứ tự ưu tiên giữa **số cặp hợp lệ tối đa** và **tổng cost nhỏ nhất**. Với ma trận `[[0.49, 0.51], [0, 0.49]]` và ngưỡng `0.5`, nếu chạy `linear_sum_assignment` trước rồi mới lọc hậu kỳ thì thuật toán có thể chọn hai ô ngoài đường chéo (`0.51` và `0`) và làm rơi mất cặp `(0, 1)`, chỉ còn 1 cặp; giải pháp đúng là áp gate trước và thay ô không hợp lệ bằng mức phạt `penalty` đủ lớn để luôn ghép được cả hai cặp trên đường chéo. Bộ test qua ngay ở lần chạy đầu tiên sau khi cài đủ thư viện.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (`predictions.A.text`):
> Dự đoán cấu hình σa = 4, σR×1 sẽ cho HOTA cao nhất trên tuning normal. Tăng nhiễu quá trình giúp lọc bám xe máy đổi hướng, còn giữ nhiễu đo danh định giúp gate hạn chế bóng ma từ LiDAR.

| | cấu hình | HOTA tuning normal | HOTA eval normal | NIS_mean eval normal |
|---|---|---:|---:|---:|
| mặc định | `σa 1 · σR×1` | 0.3928 | 0.4351 | 2.7437 |
| chọn | `σa 4 · σR×2` | 0.6028 | 0.6235 | 0.9478 |

- **NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 2 (số chiều phép đo):** `NIS_mean = 0.9478` (eval, normal, trung bình 4 seed), thấp hơn 2 bậc tự do là **1.0522** và nằm dưới ngưỡng `1.6` (80 % của 2), nên `nis_check` kết luận `underconfident`. Ngoài việc `Q` và `R` lớn làm `S` rộng, trong tracker NIS chỉ tính trên các cặp đã qua gate $\chi^2$ (`9.21`) và được gán ghép; gate cắt bỏ phần đuôi innovation lớn và phép gán ưu tiên cặp có cost nhỏ, làm NIS trung bình đo được bị kéo thấp xuống (ngược lại, các pha ghép nhầm lại đẩy NIS lên). Vì vậy hiệu chỉnh theo NIS và tối ưu HOTA không hoàn toàn trùng nhau.
- **So hai ô cùng tỉ lệ `σa / r_scale = 2` trên lưới A (tuning, normal):** giữa `σa 2 · σR×1` và `σa 4 · σR×2`, HOTA tăng từ **0.4536** lên **0.6028** và `NIS_mean` giảm từ **2.6467** xuống **1.0205**. Dù tỉ lệ `σa / r_scale` giữ nguyên làm Kalman gain ở trạng thái ổn định gần nhau, hiệp phương sai khởi tạo phần vận tốc ($10^2 I$) cố định và ma trận $S = H P H^T + R$ của cấu hình `σa 4 · σR×2` lớn hơn hẳn, làm độ rộng gate theo mét nở ra; hai cấu hình vì vậy đi qua tập cặp được ghép và quỹ đạo cập nhật khác nhau.
- **Đối chiếu dự đoán:** Dự đoán đúng về `σa = 4` (tăng `σa` giúp mô hình CV bám tốt hơn khi xe máy đổi hướng), nhưng sai ở `σR`: cấu hình tốt nhất dùng `σR×2` chứ không phải `σR×1`. Khi giữ `σa = 4`, tăng `σR` từ `×1` lên `×2` giúp HOTA tuning normal tăng từ **0.5059** lên **0.6028** và IDSW giảm từ **70.00** xuống **11.50**, vì `R` lớn hơn nới gate $\chi^2$ theo khoảng cách, không làm rơi phép đo đúng khi xe ngoặt hoặc mới xuất hiện lại.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (`predictions.B.text`):
> Dự đoán ByteTrack tăng HOTA eval normal nhiều nhất so với Hungarian một tầng vì các phản hồi LiDAR điểm thấp vẫn nối được track khi xe buýt che khuất. Hiệu ứng sẽ rõ hơn ở dense do nhiều xe bị che.

| bậc | HOTA eval normal | IDF1 eval normal | IDSW eval normal | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.6011 | 0.6871 | 6.75 | 0.5843 |
| `Mahalanobis · greedy · 1 tầng` | 0.5905 | 0.6765 | 10.00 | 0.5913 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.5949 | 0.6765 | 9.50 | 0.5837 |
| `+ ByteTrack 2 tầng` | 0.6235 | 0.7115 | 8.50 | 0.6235 |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.6397 | 0.7398 | 4.00 | 0.6220 |

- **Cặp B chỉ khác một thành phần tăng HOTA nhiều nhất và cơ chế:** Giữ Mahalanobis và Hungarian, bật `+ ByteTrack 2 tầng` làm HOTA tăng **+0.0286** ở eval normal (`0.5949 → 0.6235`) và **+0.0398** ở eval dense (`0.5837 → 0.6235`), khớp dự đoán ở cả hai mật độ. Cơ chế là tầng 2 tận dụng các phép đo điểm thấp (`0.1 <= score < 0.5`) với gate chặt hơn (`5.99`) để nối các track đã xác nhận khi xe bị che một phần hoặc ở rìa LiDAR: trên eval normal, FN giảm từ **1168.50** xuống **1023.25** và IDSW giảm từ **9.50** xuống **8.50** (trên eval dense, FN giảm **1406.75 → 1229.75** và IDSW giảm **10.25 → 5.50**).
- **Hungarian so với greedy (`Mahalanobis · 1 tầng`):** Hungarian chỉ nhỉnh hơn greedy **+0.0044** HOTA ở eval normal (`0.5905 → 0.5949`) và thậm chí thấp hơn **-0.0076** ở eval dense (`0.5913 → 0.5837`). Sau gate $\chi^2$, hầu hết mỗi hàng chỉ còn tối đa 1 ứng viên (và ngược lại) vì các xe giữ khoảng cách trên 3 làn, nên hai thuật toán cho kết quả trùng nhau ở phần lớn khung; khi có hai xe máy sát nhau tranh chấp, tối ưu tổng cost cục bộ từng khung cũng chưa chắc giữ đúng ID xuyên chuỗi.
- **`dense` có đổi kết luận không:** Không đổi kết luận chính về thành phần đóng góp lớn nhất — ByteTrack vẫn là bước nhảy mạnh nhất trên `dense` (`+0.0398`, mạnh hơn cả `normal`). Tuy nhiên ở câu hỏi phụ so sánh `cost` khi đã bật Hungarian + ByteTrack 2 tầng, `dense` đảo chiều nhẹ: trên `normal`, `Euclid 2 m` vượt `Mahalanobis` (`0.6397` so với `0.6235`, IDSW `4.00` so với `8.50`) vì gate cố định 2 m không bị phình ra khi track coasting; nhưng sang `dense` (`0.6220` so với `0.6235`) và ở bậc `greedy · 1 tầng` (`0.5843` so với `0.5913`), Mahalanobis lại nhỉnh hơn nhờ gate thích nghi theo hình dạng `P` và khoảng cách đo khi nhiều xe máy đi gần nhau.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (`predictions.C.text`):
> Dự đoán tăng max_age từ 10 lên 40 bước với n_init = 3 sẽ giảm IDSW trên tuning normal vì một track có thêm thời gian chờ xe xuất hiện lại. HOTA có thể giảm nếu các dự đoán cũ nhận nhầm detections của xe khác.

| | cấu hình | HOTA tuning normal | HOTA eval normal | FP eval normal | IDSW eval normal | FN eval normal |
|---|---|---:|---:|---:|---:|---:|
| mặc định | `n_init 3 · max_age 10` | 0.6028 | 0.6235 | 8.00 | 8.50 | 1023.25 |
| chọn | `n_init 1 · max_age 10` | 0.6180 | 0.6348 | 23.25 | 25.00 | 921.75 |

- **Đánh đổi quan sát được:**
  - Giảm `n_init` từ 3 xuống 1 (giữ `max_age = 10`) giúp xuất track ngay từ lần phát hiện đầu tiên, giảm FN eval normal từ **1023.25** xuống **921.75** (-101.50) và tăng HOTA eval normal thêm **+0.0113** (`0.6235 → 0.6348`), nhưng đánh đổi bằng FP tăng từ **8.00** lên **23.25** (bóng ma LiDAR xuất hiện ngắn cũng được xác nhận) và IDSW tăng từ **8.50** lên **25.00** (khi một phép đo lệch tạo ngay track confirmed mới thay vì chờ).
  - Tăng `max_age` từ 10 lên 40 ở `n_init = 3` trên tuning normal làm HOTA giảm **0.6028 → 0.5893** (đúng dự đoán) nhưng IDSW lại **tăng** từ **11.50** lên **22.00** (trái dự đoán). Nguyên nhân: trong 4 s không có phép đo, track coasting bị trôi vị trí và phình `P`, trở thành ứng viên "ma" giành mất detection của xe khác khi xe đi gần nhau, trong khi quãng che phía sau xe buýt dừng 7 s (70 bước) vẫn dài hơn 40 bước.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng tổng hợp từ [diagnose_tuning.csv](../../src/av/results/diagnose_tuning.csv) (cấu hình chốt D `oru`, 4 seed tuning, mật độ `normal`):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `726201` | 37 | 17 | 14 | 6 | 36 | 1 | 11 | 3 | 539 |
| `894735` | 19 | 9 | 7 | 3 | 18 | 1 | 13 | 4 | 409 |
| `298543` | 3 | 1 | 1 | 1 | 3 | 0 | 0 | 1 | 371 |
| `599116` | 12 | 5 | 6 | 1 | 7 | 5 | 4 | 0 | 333 |
| **Tổng (4 seed)** | **71** | **32** | **28** | **11** | **64** | **7** | **28** | **8** | **1652** |

- **Loại đổi ID nhiều nhất và giải thích:** Nhóm mất dấu tức thời `swap_0gap` chiếm tỉ lệ lớn nhất (**32/71 = 45.1 %**), bám sát là khoảng mất dấu ngắn `gap_2_10` (**28/71 = 39.4 %**), còn `gap_11plus` chỉ chiếm **11/71 = 15.5 %**. Theo đối tượng và ngữ cảnh, **64/71 (90.1 %)** lần đổi ID xảy ra ở xe máy (`bike`), **28/71 (39.4 %)** gắn với cờ `pair_bikes` (hai xe máy đi song song gần nhau) và **8/71 (11.3 %)** có cờ `after_occlusion`. Với `n_init = 1` và chỉ dùng vị trí 2D `(px, py)` trong hệ world, chỉ cần hai xe máy chạy gần nhau với khoảng cách ngang xấp xỉ sai số đo hoặc mất dấu vài khung là track dễ nhảy sang nhau hoặc sinh track mới thay thế.
- **Ví dụ cụ thể từ [diagnose_tuning_events.csv](../../src/av/results/diagnose_tuning_events.csv) và trình xem (`view_tuning0_normal.html`, seed `726201`):**
  - Cặp xe máy song song `actor 17` và `actor 18` (`pair_bike = True`): ở `t = 1.2–1.9 s`, hai xe chỉ cách nhau **1.22 m** (`p17 = [20.87, -1.55]`, `p18 = [21.17, -2.73]` tại `t = 1.3 s`); `actor 17` đổi ID **`8 → 12`** tại `t = 1.3 s` (`gap_steps = 1`) rồi đảo qua lại liên tiếp `12 ↔ 8` ở `t = 1.4, 1.7, 1.8, 1.9, 2.1 s`.
  - Về sau ở `t = 23.0 s` (`t = 23.0 s`), khoảng cách giữa hai xe thu hẹp còn **0.91 m** (`p17 = [97.74, -1.68]`, `p18 = [97.74, -2.59]`) đúng lúc `actor 18` vừa bị che khuất (`occluded = 0.66`, `gap_steps = 13`, `after_occlusion = True`), khiến `actor 18` đổi **`12 → 8`** và `actor 17` đổi **`8 → 12`** ngay cùng khung.
- **Thông tin tracker cần thêm để sửa lỗi này:** Tracker hiện chỉ thấy tâm 2D từ LiDAR mà không có đặc trưng phân biệt giữa hai vật gần nhau. Để xử lý, cần bổ sung (1) đặc trưng ngoại hình/hình học (vector ReID từ camera, kích thước 3D và hướng yaw của box, hoặc cường độ phản xạ LiDAR), (2) mô hình chuyển động phi tuyến/đa mô hình (CTRV hoặc IMM) cho xe máy lượn làn tốt hơn mô hình CV thuần túy, hoặc (3) gán đa giả thuyết (JPDA/MHT) khi hai xe ở trong vùng chồng lấn gate của nhau.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (`predictions.D.text`):
  > Dự đoán bật ORU sẽ cải thiện nhẹ HOTA trên tuning normal và lợi ích nhỏ hơn ở dense. Phép đo nội suy cập nhật vận tốc sau nhiều khung mất dấu, nhưng chỉ có ích sau khi ghép lại đúng xe và khi quỹ đạo đủ gần đường thẳng.
- **Lượt thử trên tuning và lý do chọn `--final`:** Thử một cấu hình `oru` (tệp [D-oru.json](../../src/av/configs/D-oru.json)) thay đổi đúng một khóa `oru: true` so với `C-chosen` (`sigma_a=4.0, r_scale=2.0, n_init=1, max_age=10`). Trên tuning normal, HOTA tăng **+0.0072** (`0.6180 → 0.6252`) và IDSW giảm từ **17.75** xuống **14.25**, trong khi trên tuning dense HOTA giảm **-0.0075** (`0.5601 → 0.5526`). Chốt nhãn `oru` chạy `D --final` một lần trên eval để kiểm chứng giả thuyết ở cả `normal` và `dense`.
- **Nội dung tệp JSON ([src/av/configs/D-oru.json](../../src/av/configs/D-oru.json)):**
  ```json
  {
    "oru": true
  }
  ```

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| `C-chosen` | 0.6180 | 0.5601 | 0.6348 | 0.6425 | 25.00 |
| `oru` (đã `--final`) | 0.6252 | 0.5526 | 0.6306 | 0.6323 | 20.25 |

*(Chỉ số bổ sung trên eval: `IDF1` normal `0.7205 → 0.7166`, dense `0.7548 → 0.7346`; `IDSW` eval dense `16.00 → 18.00`; `MOTA` eval normal `0.6460 → 0.6450`, dense `0.6333 → 0.6263`.)*

- **Kết luận và cơ chế:** Khác với kết quả khích lệ trên tuning normal, trên eval bật ORU làm **giảm HOTA** ở cả `normal` (**-0.0042**: `0.6348 → 0.6306`) lẫn `dense` (**-0.0102**: `0.6425 → 0.6323`), dù IDSW ở eval normal giảm từ **25.00** xuống **20.25**. Như vậy giả thuyết cải thiện HOTA ở `normal` không giữ được khi sang tập eval độc lập; cơ chế nằm ở độ dài quãng che thực tế ngắn và nhiễu nội suy thẳng được phân tích ở mục 8.

## 7. Metric

Trong thí nghiệm B (eval, normal, trung bình 4 seed), khi đổi cost từ **Mahalanobis** sang **Euclid 2 m** (cùng dùng Hungarian và ByteTrack 2 tầng):
- **MOTA giảm** từ **0.6200** xuống **0.6094** (-0.0106),
- nhưng **IDF1 lại tăng** từ **0.7115** lên **0.7398** (+0.0283) và **HOTA tăng** từ **0.6235** lên **0.6397** (+0.0162).

Lý do hai nhóm metric kể hai câu chuyện trái ngược: với Euclid gate cứng 2 m, số lần bỏ sót **FN tăng từ 1023.25 lên 1054.00** (+30.75), trong khi **IDSW giảm từ 8.50 xuống 4.00** (-4.50) và **FP giữ nguyên 8.00**. Công thức MOTA trừ đều 1 đơn vị cho mỗi FN, FP và IDSW, nên phần tăng +30.75 FN lấn át hoàn toàn phần giảm -4.50 IDSW khiến MOTA đi xuống. Ngược lại, IDF1 ghép toàn cục mỗi GT với một track ID xuyên suốt chuỗi nên hưởng lợi lớn từ việc giảm gãy/tráo ID (`IDFP` giảm `135.50 → 50.00`, `IDP` tăng `0.9216 → 0.9722`), kéo `AssA` tăng mạnh (`0.6511 → 0.6976`) và đẩy HOTA lên theo.

## 8. Bonus (không bắt buộc) · ORU (`oru_reupdate`)

- Đã hoàn thiện `oru_reupdate` trong [solution.py](../../src/av/av_lab/solution.py), qua toàn bộ unit test (`24 passed`), bật `"oru": true` trong thí nghiệm D, và đo trên cả tuning lẫn eval (`normal` và `dense`).
- **Độ dài quãng bị che thực tế khi ORU kích hoạt (`gap >= 2`):** Đo trực tiếp trên 4 seed tuning của cấu hình chốt (`max_age = 10`):
  - `normal`: tổng **1825** lần kích hoạt ORU; trung vị **2.0** bước, trung bình **2.53** bước, phân vị 90 % là **4.0** bước, tối đa **11** bước; trong đó **1278/1825 (70.0 %)** chỉ có `gap = 2` (mất đúng 1 khung), **1615/1825 (88.5 %)** có `gap <= 3`, và chỉ **89/1825 (4.9 %)** có `gap >= 5`.
  - `dense`: tổng **2547** lần kích hoạt; trung vị **2.0** bước, trung bình **2.52** bước, phân vị 90 % là **4.0** bước, tối đa **11** bước; trong đó **1780/2547 (69.9 %)** có `gap = 2`, **2244/2547 (88.1 %)** có `gap <= 3`, và chỉ **121/2547 (4.8 %)** có `gap >= 5`.
- **Vì sao ORU không giúp (và làm giảm HOTA) trong kịch bản này:**
  1. **Quãng che dài thực sự bị cắt trước khi ORU chạy:** Xe buýt dừng đón khách tới 7 s (70 bước), vượt xa `max_age = 10`, nên track bị xóa trước khi vật xuất hiện lại; các lần nối lại được đa phần chỉ mất 1–2 khung (`gap = 2..3`), vốn chưa làm vận tốc trôi nhiều để cần ORU.
  2. **Các bước đo ảo làm co `P` sớm và nhạy nhiễu vận tốc 2 điểm:** Với `gap = 2`, ORU chạy lại 2 lần update liên tiếp trên đoạn nối thẳng từ `z_last` đến `z_new` với cùng ma trận `R`. Việc update bằng điểm nội suy làm giảm hiệp phương sai `P` giả tạo (thể hiện qua `NIS_mean` eval tăng từ `0.9373 → 0.9910` ở `normal` và `0.9878 → 1.0252` ở `dense`, đồng thời `RMSE_pos` eval normal tăng nhẹ `0.2635 → 0.2665`), khiến các khung ngay sau đó kém linh hoạt trước chuyển động thật.
  3. **Xe máy lượn và ghép nhầm ở `dense`:** Nội suy tuyến tính sai khi xe máy đổi hướng trong lúc mất dấu hoặc khi ghép nhầm sang xe bên cạnh ở mật độ `dense`, làm sai hướng vận tốc ước lượng (`RMSE_vel` eval dense tăng `1.1883 → 1.2052`, `IDSW` tăng `16.00 → 18.00`), kéo `AssA` giảm (`0.6747 → 0.6606`), `IDF1` giảm (`0.7548 → 0.7346`) và `HOTA` giảm (`0.6425 → 0.6323`).
