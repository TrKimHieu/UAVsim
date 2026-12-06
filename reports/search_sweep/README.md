# Tìm bãi đáp: nhiều hạt giống, thang giao tiếp (uavsim 0.2.0)

Bài toán và giao thức: `docs/SPEC.md`. Mỗi ô là **trung bình ± khoảng tin cậy 95% theo hạt giống huấn luyện** (t, n = 3 hạt giống mỗi dòng),
đánh giá trên **cùng bộ thế giới đánh giá cố định** (128 episode mỗi hạt giống), chính sách tất định. Dòng có † (đường quét luống, `random`...)
không phụ thuộc hạt giống: khoảng tin cậy là Wilson theo số episode. Dữ liệu thô từng hạt giống: `raw/<điều kiện>_s<hạt giống>/` (`eval.json`, `train_log.csv`, `config.json`);
bảng đầy đủ mỗi điều kiện: `find.md`, `team_none.md`, `team.md`, `team_learned.md`, `team_oracle.md`; biểu đồ: `ladder.png`.
Ngân sách mỗi lần huấn luyện: 40 phút trên GPU T4 Kaggle, 256 env song song, 3 UAV ở các vị trí xuất phát khác nhau, khu vực 200 m, 150 s.

## 1. Một UAV (hai phase: khảo sát rồi bay tới bãi đáp)

| đối tượng | tới được bãi đáp | phát hiện lần đầu (s) | độ phủ |
|---|---|---|---|
| chính sách học được | 40.4% ± 10.7% | 53.7 ± 15.3 | 41.2% ± 2.3% |
| quét luống viết tay † | 72.7% ± 7.6% | 72.8 | 54.5% |
| lang thang mượt † | ~5% | – | 33.9% |

Chính sách học được **hơn hẳn** lang thang mượt và **kém rõ rệt** quét luống (khoảng tin cậy không chồng nhau). Quét luống dùng vị trí và hướng thật của UAV.

## 1b. Một UAV sau khi thêm hướng mũi (`heading`, 0.2.1; `find_heading.md`, `raw_heading/`)
Cùng cấu hình, cùng ngân sách 40 phút, cùng thế giới đánh giá; chỉ thêm (cos yaw, sin yaw) vào quan sát (3 hạt giống mới).

| quan sát | tới được bãi đáp | phát hiện lần đầu (s) | độ phủ |
|---|---|---|---|
| không có `heading` (0.2.0) | 40.4% ± 10.7% | 53.7 ± 15.3 | 41.2% ± 2.3% |
| **có `heading` (0.2.1)** | **57.8% ± 5.1%** | 45.6 ± 10.7 | 44.7% ± 2.7% |
| quét luống viết tay † | 72.7% ± 7.6% | 72.8 | 54.5% |

- Thêm hướng mũi tăng khoảng **17 điểm** và khoảng tin cậy không chồng nhau (n = 3): đây là một cổ chai thật của quan sát.
- **Chưa đạt tiêu chí "đạt mức tốt"** (≥ 65% với cận dưới ≥ 60%): cận dưới hiện là ~53% và vẫn thấp hơn quét luống. Chẩn đoán bắt chước (`diagnostics/`) cho thấy hướng mũi cần nhưng chưa đủ; còn lại là biểu diễn bản đồ/trạng thái kế hoạch và ngân sách.
- Các bảng ở mục 2 và 3 (nhiều UAV) vẫn là bản **không có** `heading` và chưa chạy lại.

## 2. Ba UAV: thang giao tiếp (bản không có `heading`)

| bậc | thành công mỗi UAV | ≥1 UAV tới | cả đội tới | trùng lặp vùng khảo sát |
|---|---|---|---|---|
| không liên lạc | 37.5% ± 29.1% | 72.9% ± 34.8% | 6.5% ± 14.8% | 29.4% |
| trong tầm 60 m, giao thức cài cứng | 49.4% ± 12.7% | 74.0% ± 16.2% | 21.6% ± 2.2% | 35.7% |
| tin nhắn học được, trong tầm 60 m | 48.3% ± 6.6% | 75.5% ± 9.6% | 19.3% ± 10.0% | 36.0% |
| hoàn hảo, mọi khoảng cách | 76.3% ± 19.4% | 82.6% ± 19.6% | 66.4% ± 17.8% | 42.4% |
| *quét luống viết tay (cùng bậc: không / 60 m / hoàn hảo)* † | 41.9% / 62.2% / 99.0% | 99.2% / 99.2% / 100% | 0.8% / 14.1% / 96.9% | 22.6% / 22.9% / 30.5% |

Đọc kết quả:
- **Giao tiếp có giá trị đo được.** Từ "không liên lạc" tới "hoàn hảo", "cả đội tới" tăng từ 6% lên 66% (khoảng tin cậy không chồng nhau). Với đường quét luống viết tay, thang này còn dốc hơn (1% → 97%).
- **Giao thức cài cứng trong tầm 60 m** giúp "cả đội tới" (6.5% → 21.6%) nhưng chỉ có tác dụng nhỏ lên "≥1 UAV tới".
- **Kênh tin nhắn học được không hơn giao thức cài cứng**, và so với "không liên lạc" cũng chưa tách khỏi nhiễu (xem mục 3).
- **Chính sách học được vẫn kém quét luống viết tay** ở hầu hết dòng, trừ "cả đội tới" ở bậc 60 m (21.6% so với 14.1%): nguyên nhân chưa được kiểm (có thể do chính sách học được chủ động tụ lại gần bãi đáp).
- **Trùng lặp vùng khảo sát cao hơn quét luống** (29-42% so với 23-31%): các UAV học được chưa chia vùng tốt, kể cả khi liên lạc hoàn hảo.

## 3. Cắt tin nhắn (bậc học được; `comm_ablation.md`)
Cùng ba checkpoint, cùng thế giới đánh giá, ba điều kiện:

| điều kiện | thành công mỗi UAV | ≥1 UAV tới | cả đội tới |
|---|---|---|---|
| bình thường | 49.3% ± 4.9% | 77.9% ± 12.9% | 21.1% ± 8.9% |
| tin nhắn = 0 | 45.8% ± 1.3% | 70.8% ± 6.2% | 20.6% ± 3.0% |
| tin nhắn của env khác (xáo trộn) | 45.8% ± 6.6% | 72.4% ± 11.4% | 18.8% ± 5.1% |

Bỏ tin nhắn làm tụt trung bình khoảng 3.5 điểm mỗi UAV và 6-7 điểm "≥1 UAV tới", nhưng **các khoảng tin cậy chồng nhau hoàn toàn** với n = 3.
Kết luận trung thực: **chưa có bằng chứng đáng tin rằng chính sách dùng kênh tin nhắn**; nếu có thì tác động nhỏ. Kết quả "tin nhắn học được ≈ giao thức cài cứng" có thể do cả hai đều quan sát vị trí hàng xóm trong tầm (`others`) chứ không phải do tin nhắn; việc này chưa được kiểm riêng.
Với hạng mục "học giao tiếp" của yêu cầu, **bài toán này chưa chứng minh được điều đó trong ngân sách 40 phút**.

## 4. Hạn chế (đọc trước khi trích số liệu)
- **n = 3 hạt giống**: khoảng tin cậy còn rộng (nhiều ô ±10-35 điểm); SPEC yêu cầu ≥ 5. Chênh dưới ~20 điểm giữa hai bậc học được thường chưa tách khỏi nhiễu.
- Mỗi lần huấn luyện 40 phút: chính sách chưa hội tụ chắc chắn (xem `train_log.csv`); kênh tin nhắn học được là bậc khó nhất và có thể cần nhiều thời gian hơn nhiều, hoặc phần thưởng khuyến khích chia vùng rõ hơn.
- Quét luống dùng thông tin đặc quyền (vị trí, hướng thật), nên chỉ là mốc tham chiếu về độ khó, không phải đối thủ công bằng.
- Vùng khảo sát bỏ qua che khuất; cảm biến bãi đáp là bộ phát hiện lý tưởng hoá; hằng số vật lý và cảm biến chưa hiệu chỉnh (`docs/SPEC.md` mục 9).
- Chỉ kiểm khu vực 200 m, 3 UAV, một mật độ cây; chưa kiểm tổng quát hoá.
- Các lần chạy dùng hai tài khoản Kaggle (cùng mã, cùng dataset nguồn); không có khác biệt cấu hình giữa hai bên.

## 5. Chạy lại
```
python experiments/make_sweep.py --owner <tài khoản> --tasks find,team,team_none,team_oracle,team_learned --seeds 0,1,2
python experiments/aggregate.py "reports/search_sweep/raw/team_s*/exp/team"
python experiments/ablate_msg.py <stage_100.pt của từng hạt giống team_learned>
python experiments/plot_sweep.py reports/search_sweep
```
