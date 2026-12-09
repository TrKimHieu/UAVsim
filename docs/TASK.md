# Bài toán: UAV hạ cánh xuống bãi đáp

Repo chỉ chứa **một nhiệm vụ**: một UAV xuất hiện ở vị trí ngẫu nhiên trong rừng đồi núi sinh ngẫu nhiên và phải hạ cánh **thành công** xuống bãi đáp. Mã nhiệm vụ: `LandTask` ([`uavsim/mission.py`](../uavsim/mission.py)); tham số: `LandCfg`.

## Mỗi episode

| | Giá trị mặc định |
|---|---|
| Thế giới | miền 200 m × 200 m, địa hình gồ ghề (relief 30 m), mật độ cây 0,05 cây/m², sinh mới mỗi lần |
| Bãi đáp | bán kính 2 m (`pad_r`), đặt ở chỗ **phẳng, không thân cây, không tán phía trên**; vị trí rút ngẫu nhiên từ một tập chỗ trống, nên chính sách không thể học thuộc |
| Vị trí xuất phát | cách bãi đáp 8–25 m theo mặt phẳng (`start_dist`), cao 8–14 m so với đất (`start_agl`), đường thẳng tới bãi đáp không bị cây chắn |
| Hướng mũi | quay về phía bãi đáp, lệch ngẫu nhiên ±0,8 rad |
| Gió | gió nền theo độ cao + giật (Ornstein-Uhlenbeck) |
| Giới hạn | 40 s mỗi episode, điều khiển 10 Hz |

UAV **luôn thấy bãi đáp lúc xuất phát**; việc tìm bãi đáp chưa biết vị trí không thuộc repo này.

## Thành công và thất bại

Thành công khi UAV **chạm đất** (độ cao so với đất < 0,65 m) thoả cả ba điều kiện:

- cách tâm bãi đáp **< 2 m** theo phương ngang;
- tốc độ ngang **< 1,2 m/s**;
- tốc độ thẳng đứng **< 2,0 m/s**.

Episode kết thúc thất bại khi chạm đất sai chỗ hoặc quá nhanh, hoặc va thân cây / tán cây / mặt đất bằng thân máy. Hết 40 s mà chưa chạm đất là **hết giờ**. Số liệu báo cáo luôn là ba tỉ lệ: thành công, va chạm, hết giờ.

## Quan sát và hành động

- **Hành động** (4 số trong [-1, 1]): tiến, sang trái, tốc độ quay yaw, lên/xuống.
- **Quan sát** (11 số): `proprio` (7: vận tốc 3, nghiêng 2, độ cao so với đất, tốc độ yaw) + `pad_est` (3: vị trí bãi đáp lần phát hiện gần nhất, trong hệ thân máy) + `pad_known` (1).
- Cảm biến bãi đáp là bộ phát hiện **lý tưởng hoá** (nón nhìn trước-xuống, bị cây che), không phải xử lý ảnh.

## Phần thưởng

Mỗi bước: tiến gần bãi đáp (giảm khoảng cách 3D) − 0,01 (phạt thời gian) − phạt hạ quá nhanh khi dưới 3 m. Kết thúc: **+20** khi hạ cánh thành công, **−10** khi hỏng. Khoảng cách chỉ dùng để định hình thưởng, không đưa vào quan sát nào ngoài `pad_est`.

## Đánh giá

Chính sách tất định, trên **thế giới đánh giá cố định** (`EVAL_WORLD_SEED = 777000`, khác thế giới huấn luyện), mặc định 64 env × 2 lượt = 128 episode, so với hai đường cơ sở:

| Đường cơ sở | Ý nghĩa |
|---|---|
| `random` | lệnh ngẫu nhiên đều: mức sàn |
| `scripted_lander` | script viết tay: bay tới chỗ nhớ của bãi đáp, hạ theo dốc, giảm tốc sát đất; chứng tỏ bài giải được |

Kết quả tham chiếu (1 hạt giống, 40 phút trên Kaggle T4): chính sách học được **89,1%**, script **77,3%**, ngẫu nhiên **0%** (`reports/task2_land/`, checkpoint `models/land_stage100.pt`).

## Giới hạn

- Một hạt giống: chưa có khoảng tin cậy giữa các lần huấn luyện.
- Hằng số vật lý (`k_vel`, `v_max`, kéo cản...) và cảm biến là giá trị điển hình, **chưa hiệu chỉnh trên máy thật**. Công cụ `uavsim/calibrate.py` có sẵn nhưng repo chưa có nhật ký bay thật.
- Rừng là thân trụ + tán ellipsoid; va chạm với tán chỉ báo cờ.
- Chạm đất mô phỏng đơn giản (không nảy, không ma sát, không ground effect).
