# Báo cáo: Đội 3 UAV cùng tìm bãi đáp rồi cùng hạ cánh

*Tạo tự động bởi `experiments/train_team_survey.py`. Mọi số liệu dưới đây lấy từ lần chạy này (`eval_final.json`, `train_log.csv`).*

## 1. Nhiệm vụ

```text
3 UAVs spawn 25-30 m above ground at least 55 m from a shared pad, search and share 20x20 coverage maps + pad position within comm_range = 60 m, and all 3 must touch down softly without colliding with trees, terrain, or each other.
```

## 2. Thiết lập

- Thế giới: miền 200 m (lưới 1.0 m), độ cao địa hình 30 m, mật độ cây 0.05 cây/m², va chạm `slide`, độ cao hành trình 25–30 m.
- Số UAV: 3; bước điều khiển 10 Hz; giới hạn mỗi episode 180 s; tầm liên lạc `comm_range = 60 m`.
- Cảm biến: `pad`, `lidar3d` (72 tia lọc mặt đất); hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Quan sát đưa vào mạng: 15 khóa (327 số, gồm `others` và bộ nhớ/hoạch định `Guidance`).
- Mạng: `DualActorCritic` (MLP [256, 256] tanh, tách nhánh tìm bãi và hạ cánh), dùng chung cho cả 3 UAV.
- **Bay thuận mũi, không xoay vòng vòng**: mũi mỗi UAV bám hướng bay (`k_yaw = 1,0 1/s`, lệnh yaw tối đa `0,6`), hết tốc độ `4,5 m/s` chỉ về phía mũi và còn `1,2 m/s` khi cua gắt, đứng yaw khi cách điểm đáp dưới `4 m`. Đường bay lượn chữ S nông (`±10°`, chu kỳ `4 s`, ba UAV lệch pha nhau) để các tia lidar cách nhau `15°` quét kín cả vật cản nằm đúng hướng va chạm.
- Thưởng: phạt `yaw_rate` áp dụng đầy đủ ở cả pha tìm bãi lẫn hạ cánh, thêm phạt nhẹ khi bay hành trình lệch mũi quá `30°` hoặc bay lùi (`w_nose = 0,10`).
- Huấn luyện: DAgger 45 phút (theo `policies.team_pilot`) → PPO 90 phút (128 thế giới × 3 UAV, `freeze_landing=True`, `lr=1e-4`, `clip=0.12`, `target_kl=0.01`, `caps_t=0.05`, `caps_s=0.03`), hạt giống 0.
- Phần cứng: Tesla T4. Mốc được chọn trên thế giới kiểm định (`888`), trong các mốc có `mean_yaw_rate ≤ 15 °/s`: **ppo_025**.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

## 4. Đánh giá (chính sách tất định, thế giới mới, hạt giống khác)

Đánh giá trên thế giới cố định `EVAL_WORLD_SEED = 777000`: 256 episode mỗi cột, cùng thế giới và hạt giống, chính sách tất định.

| | Model (`best.pt`) | Model, tắt liên lạc | Script viết tay |
|---|---|---|---|
| Cả đội hạ cánh (`team_success_all`) | 96,5% | 90,6% | 94,9% |
| Từng UAV hạ cánh (trung bình) | 98,6% | 96,4% | 97,8% |
| UAV 0 / 1 / 2 | 99,2% / 98,4% / 98,0% | 96,5% / 96,1% / 96,5% | 98,8% / 97,3% / 97,3% |
| Va chạm (mỗi UAV) | 0,4% | 0,4% | 0,4% |
| – thân cây / tán cây / đồng đội | 0,0% / 0,4% / 0,0% | 0,0% / 0,4% / 0,0% | 0,0% / 0,4% / 0,0% |
| Chạm đất lỗi | 0,0% | 0,0% | 0,0% |
| Hết giờ | 1,0% | 3,3% | 1,8% |
| Thời gian hạ cánh thành công | 73,33 s | 88,38 s | 77,11 s |
| Thấy bãi lần đầu | 31,90 s | 36,75 s | 34,27 s |
| Độ phủ cuối (`coverage_at_end`) | 80,9% | 86,1% | 79,1% |
| Vùng quét trùng (`overlap`) | 38,4% | 47,5% | 37,2% |
| Vận tốc chạm đất, trung bình / lớn nhất | 0,11 / 0,33 m/s | 0,10 / 0,29 m/s | 0,10 / 0,10 m/s |
| Sai số tới tâm bãi | 1,10 m | 1,10 m | 1,10 m |

Sai số chuẩn của tỉ lệ cả đội: khoảng ±1,2–1,9 điểm phần trăm mỗi cột; của hiệu giữa model và script viết tay: khoảng ±1,9 điểm.

### Kiểm toán độ cao và độ thuận mũi

Trung bình trên 3 UAV, cùng các episode ở bảng trên. Bước hành trình là bước có `vh > 1,5 m/s`; pha cuối là lúc thấp hơn 3,5 m. Đội bay tìm bãi trên tán cây (25–30 m) nên phần lớn thời gian ở trên 14 m.

| | Model (`best.pt`) | Model, tắt liên lạc | Script viết tay |
|---|---|---|---|
| Mũi đi trước, `cos(mũi, vận tốc) > 0,7` | 99,89% | 99,91% | 99,75% |
| Bay lùi, `cos < 0` | 0,01% | 0,00% | 0,00% |
| Yaw rate trung bình / pha cuối (°/s) | 9,3 / 0,1 | 9,6 / 0,1 | 9,6 / 0,0 |
| Att rate trung bình / pha cuối (°/s) | 11,3 / 0,4 | 11,3 / 0,4 | 10,0 / 0,2 |
| Action rate trung bình / pha cuối | 0,067 / 0,009 | 0,069 / 0,009 | 0,062 / 0,009 |
| Góc nghiêng trung bình (°) | 9,0 | 9,3 | 8,1 |
| Tốc độ trung bình (m/s) | 3,80 | 4,09 | 3,32 |
| Độ cao trung bình (m) | 23,7 | 24,3 | 23,9 |
| Thời gian trên 14 m | 84,9% | 87,0% | 85,9% |

### Phân tích nhanh

- **Liên lạc:** tắt liên lạc (`comm_range = 0`: không gộp bản đồ, không nhận vị trí bãi, không thấy đồng đội qua `others`) thì tỉ lệ cả đội giảm 5,9 điểm (96,5% → 90,6%), vùng quét trùng 38,4% → 47,5%.
- **So với script viết tay:** model hơn 1,6 điểm, tức 4 đội trên 256 (96,5% so với 94,9%), nằm trong sai số, chưa thể nói bên nào hơn.

### Các mốc trên thế giới kiểm định

| Mốc | Cả đội | Từng UAV | Va chạm | Hết giờ | Vận tốc chạm đất |
|---|---|---|---|---|---|
| dagger | 93,0% | 96,6% | 1,0% | 2,3% | 0,10 m/s |
| ppo_025 | 95,3% | 98,2% | 0,8% | 1,0% | 0,10 m/s |
| ppo_050 | 93,0% | 97,1% | 1,8% | 1,0% | 0,10 m/s |
| ppo_075 | 93,0% | 97,1% | 1,6% | 1,3% | 0,11 m/s |
| ppo_100 | 95,3% | 98,4% | 1,0% | 0,5% | 0,10 m/s |

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới riêng)

Cùng một episode (seed 2003) cho cả 4 mốc, tua nhanh khoảng 7×. Mốc `0` là mạng sau DAgger, trước PPO (`checkpoints/dagger.pt`; còn `checkpoints/stage_000.pt` là mạng khởi tạo, chưa học gì).

| Mốc `0` (dagger) | Mốc `25` (ppo_025) |
|---|---|
| ![mốc 0](gifs/stage_000.gif) | ![mốc 25](gifs/stage_025.gif) |
| thấy bãi 28,40 s, xong 101,10 s | thấy bãi 23,20 s, xong 84,20 s |

| Mốc `50` (ppo_050) | Mốc `100` (ppo_100) |
|---|---|
| ![mốc 50](gifs/stage_050.gif) | ![mốc 100](gifs/stage_100.gif) |
| thấy bãi 30,90 s, xong 82,50 s | thấy bãi 30,20 s, xong 79,30 s |

Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.

Đây là lượt đầu tiên mà cả 4 mốc đều hạ cánh đủ 3 UAV và đủ ngắn để xem, nên GIF chỉ minh họa cách bay, **không đại diện cho tỉ lệ thành công**. Các mốc chọn hướng quét khác nhau, nên thời gian của một lượt không cho biết mốc nào tốt hơn; muốn so sánh hãy xem bảng kiểm định ở trên.

## 6. Hạn chế (đọc trước khi trích số liệu)

- **Chính sách lai**, không phải học hoàn toàn từ đầu: bộ hoạch định viết tay đề xuất lệnh (quan sát `plan`), mạng ra lệnh cuối. Độ cao bay và điểm chạm trên bãi của mỗi UAV do số thứ tự của nó quyết định.
- **Một hạt giống huấn luyện** (seed 0): chưa biết kết quả dao động bao nhiêu giữa các lần huấn luyện.
- Nhánh hạ cánh được giữ nguyên (`freeze_landing`) trong lúc PPO tinh chỉnh, để giữ chạm đất êm.
- Lúc tìm bãi, UAV bay **trên** tán cây (khoảng 25–30 m), nên không so trực tiếp được với bản mức 2 bay dưới tán.
- Liên lạc là lý tưởng trong tầm `60 m` (không mất gói, không trễ, cây và địa hình không che sóng); cảm biến bãi đáp là bộ phát hiện lý tưởng hóa.
