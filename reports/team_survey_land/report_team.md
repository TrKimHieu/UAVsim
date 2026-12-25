# Mức 3: 3 UAV cùng tìm bãi đáp rồi cùng hạ cánh

Huấn luyện: DAgger 45 phút, PPO 90 phút, 128 thế giới × 3 UAV, Tesla T4, hạt giống 0. Mốc được chọn trên thế giới kiểm định (`888`): **ppo_050**.

Đánh giá trên thế giới cố định `EVAL_WORLD_SEED = 777000`: 256 episode mỗi cột, cùng thế giới và hạt giống, chính sách tất định.

| | Model (`best.pt`) | Model, tắt liên lạc | Script viết tay |
|---|---|---|---|
| Cả đội hạ cánh (`team_success_all`) | 92,6% | 80,9% | 94,1% |
| Từng UAV hạ cánh (trung bình) | 96,7% | 92,3% | 98,0% |
| UAV 0 / 1 / 2 | 96,5% / 97,3% / 96,5% | 94,1% / 92,6% / 90,2% | 97,7% / 97,3% / 99,2% |
| Va chạm (mỗi UAV) | 1,4% | 2,1% | 1,0% |
| – thân cây / tán cây / đồng đội | 0,0% / 1,4% / 0,0% | 0,0% / 1,3% / 0,8% | 0,0% / 1,0% / 0,0% |
| Chạm đất lỗi | 0,0% | 0,0% | 0,0% |
| Hết giờ | 1,8% | 5,6% | 0,9% |
| Thời gian hạ cánh thành công | 64,57 s | 82,38 s | 65,58 s |
| Thấy bãi lần đầu | 27,43 s | 37,32 s | 28,47 s |
| Độ phủ cuối (`coverage_at_end`) | 80,3% | 86,1% | 79,7% |
| Vùng quét trùng (`overlap`) | 35,5% | 47,4% | 35,3% |
| Vận tốc chạm đất, trung bình / lớn nhất | 0,10 / 0,26 m/s | 0,10 / 0,26 m/s | 0,10 / 0,10 m/s |
| Sai số tới tâm bãi | 1,10 m | 1,10 m | 1,10 m |

Sai số chuẩn của tỉ lệ cả đội: khoảng ±1,7 điểm phần trăm mỗi cột.

## Đọc kết quả thế nào

- **Chính sách lai**, không phải học hoàn toàn từ đầu: bộ hoạch định viết tay đề xuất lệnh (quan sát `plan`), mạng ra lệnh cuối. Độ cao bay và điểm chạm trên bãi của mỗi UAV do số thứ tự của nó quyết định.
- **Một hạt giống huấn luyện** (seed 0): chưa biết kết quả dao động bao nhiêu giữa các lần huấn luyện.
- Nhánh hạ cánh được giữ nguyên (`freeze_landing`) trong lúc PPO tinh chỉnh, để giữ chạm đất êm.
- Lúc tìm bãi, UAV bay **trên** tán cây (khoảng 25–30 m), nên không so trực tiếp được với bản mức 2 bay dưới tán.
- **Liên lạc:** tắt liên lạc (`comm_range = 0`: không gộp bản đồ, không nhận vị trí bãi, không thấy đồng đội qua `others`) thì tỉ lệ cả đội giảm 11,7 điểm (92,6% → 80,9%), vùng quét trùng 35,5% → 47,4%.
- **So với script viết tay:** model kém 1,6 điểm, tức 4 đội trên 256 (92,6% so với 94,1%), nằm trong sai số, chưa thể nói bên nào hơn.

## Các mốc trên thế giới kiểm định

| Mốc | Cả đội | Từng UAV | Va chạm | Hết giờ | Vận tốc chạm đất |
|---|---|---|---|---|---|
| dagger | 96,9% | 99,0% | 1,0% | 0,0% | 0,11 m/s |
| ppo_025 | 96,9% | 96,9% | 0,0% | 3,1% | 0,10 m/s |
| ppo_050 | 96,9% | 99,0% | 0,5% | 0,5% | 0,11 m/s |
| ppo_075 | 90,6% | 96,4% | 1,0% | 2,6% | 0,10 m/s |
| ppo_100 | 96,9% | 97,4% | 0,0% | 2,6% | 0,11 m/s |

## Tiến trình huấn luyện (GIF tua nhanh)

Cùng một episode (seed 2003) cho cả 4 mốc, tua nhanh khoảng 7×. Mốc `0` là mạng sau DAgger, trước PPO.

| Mốc `0` (dagger) | Mốc `25` (ppo_025) |
|---|---|
| ![mốc 0](gifs/stage_000.gif) | ![mốc 25](gifs/stage_025.gif) |
| thấy bãi 34,00 s, xong 78,60 s | thấy bãi 25,60 s, xong 90,00 s |

| Mốc `50` (ppo_050) | Mốc `100` (ppo_100) |
|---|---|
| ![mốc 50](gifs/stage_050.gif) | ![mốc 100](gifs/stage_100.gif) |
| thấy bãi 20,70 s, xong 66,60 s | thấy bãi 39,20 s, xong 74,60 s |

Ô màu: vùng đã quét, theo màu UAV quét. Đường trắng: hai UAV đang nghe được nhau. Đĩa vàng chữ H: bãi đáp. Khung nhỏ: phóng to bãi đáp. Cột bên phải: độ cao và trạng thái từng UAV.

Đây là lượt đầu tiên mà cả 4 mốc đều hạ cánh đủ 3 UAV và đủ ngắn để xem, nên GIF chỉ minh họa cách bay, **không đại diện cho tỉ lệ thành công**. Các mốc chọn hướng quét khác nhau, nên thời gian của một lượt không cho biết mốc nào tốt hơn; muốn so sánh hãy xem bảng kiểm định ở trên.
