# Đặc tả env tìm bãi đáp (uavsim 0.2.1)

Tài liệu này là hợp đồng của bài toán. Mã trong `uavsim/` phải khớp với nó; test trong `tests/` kiểm các mục có đánh dấu **[test]**.
Mọi con số vật lý/cảm biến dưới đây là **giá trị điển hình, chưa hiệu chỉnh trên phần cứng thật** (xem mục 9).

## 1. Bài toán

Một hoặc nhiều UAV được thả ở các vị trí khác nhau trong một khu rừng đồi núi (miền vuông `size` m, mặc định 200 m). Một bãi đáp phẳng,
thoáng, không cây nằm ở một vị trí chưa biết. UAV bay trên tán rừng (cruise AGL 25-30 m), **chỉ biết bãi đáp ở đâu khi cảm biến phát hiện nó**.
Nhiệm vụ: (1) khảo sát khu vực để phát hiện bãi đáp; (2) khi biết bãi đáp ở đâu thì bay tới đó (và hạ cánh, xem `LandTask`).
Với nhiều UAV: phối hợp để khảo sát nhanh, tránh khảo sát lại vùng đã có người khảo sát, và báo vị trí bãi đáp khi có người tìm thấy.

Mô hình hình thức: **Dec-POMDP** với D agent đồng nhất về vai trò, quan sát cục bộ, hành động liên tục, và một kênh liên lạc có giới hạn
(mục 4). Một bước điều khiển = 0,1 s (5 bước vật lý 0,02 s); một episode tối đa 150 s.

## 2. Thế giới và động học
- Địa hình lưới độ cao nội suy song tuyến, cây là thân trụ hữu hạn + tán elipsoid; va chạm tính chính xác giải tích. **[test]** (`test_physics`, `test_terrain`, `test_collision`).
- UAV: vòng điều khiển vận tốc bậc nhất (hằng số thời gian 0,25 s), vận tốc ngang tối đa 8 m/s, tốc độ quay yaw tối đa 2 rad/s. **[test]** khớp nghiệm giải tích.
- Gió ngẫu nhiên theo episode. Hình học 2D huấn luyện và 3D hiển thị cùng một nguồn (`World.save` → `isaac/build_usd.py`).

## 3. Cảm biến bãi đáp (`Sensors._pad`)
Nón nhìn **hướng trước-xuống**: trục nghiêng 35° dưới trục thân, nửa góc mở 65°, tầm 40 m. Bãi đáp bị tán cây che với xác suất bằng độ truyền
sáng (Beer-Lambert) trên đường nhìn; thân cây chắn hẳn. Đầu ra: vector tới bãi đáp trong hệ thân + nhiễu Gauss 0,15 m mỗi trục, hoặc không có.
**Vùng khảo sát** của tác vụ dùng đúng nón và tầm này (`Sensors.pad_footprint`), không tính che khuất: nó là cận trên lạc quan của vùng
cảm biến thực sự phát hiện được. **[test]** `test_coverage_uses_the_sensor_cone`.

## 4. Giao tiếp (`CommCfg`)
Mỗi bước, `A[i, j]` = i nghe được j. Bốn bậc:

| mode | ai nghe ai | hợp nhất tự động | dùng để |
|---|---|---|---|
| `none` | không ai | không | cận dưới |
| `oracle` | tất cả, mọi khoảng cách | bản đồ + vị trí bãi đáp | cận trên (không thực tế) |
| `range` | j trong tầm `range` (60 m), mất gói `drop` | bản đồ + vị trí bãi đáp, một bước nhảy mỗi bước | giao thức cài cứng thực tế |
| `learned` | như `range` | **không**: mỗi UAV gửi `msg_dim` số (kênh hành động thêm, qua tanh), nghe trung bình tin của các hàng xóm | học giao tiếp |

Vị trí tương đối của các UAV trong tầm nghe luôn quan sát được (`others`). Tin nhắn gửi ở bước t tới ở quan sát bước t (trễ một bước điều khiển). **[test]** `test_comm_ladder_links`, `test_range_comm_merges_maps_and_pad_but_none_does_not`, `test_learned_comm_adds_message_channels_and_delivers_the_mean`.
Một kết quả "học được giao tiếp" chỉ hợp lệ khi **cắt tin nhắn** (thay bằng 0 hoặc xáo trộn giữa các agent) làm kết quả tụt xuống; chưa có thí nghiệm đó trong repo.

## 5. Tác vụ khảo sát (`FindPadTask`, `TeamFindPadTask`)
- **Quan sát mỗi agent** (dict): `proprio` (7), `pos` (2, x y chuẩn hoá), `heading` (2, cos/sin yaw; `FindCfg.heading`), `visited` (grid², **bản đồ niềm tin riêng của UAV**), `pad_est` (3), `pad_known` (1),
  với D > 1: `others` (3 (D-1): dx, dy trong hệ thân / 100 m và cờ trong tầm), với `learned`: `msg` (msg_dim), cộng cảm biến `pad`.
- **Hành động**: (tiến, trái, tốc độ yaw) trong [-1, 1], cộng `msg_dim` kênh tin nhắn khi `learned`.
- **Phần thưởng** (mỗi agent): `cover_gain × (own_share × ô mình khảo sát lần đầu + (1 − own_share) × ô cả đội khảo sát lần đầu)` (tính theo bản đồ **thật**, không theo niềm tin: khảo sát lại ô đã có người khảo sát không được thưởng)
  + `found_bonus` cho cả đội ở lần phát hiện đầu tiên (+ `finder_bonus` cho UAV phát hiện, khi D > 1)
  + tiến gần tới vị trí bãi đáp **UAV đó tin** + `reach_bonus` khi tới + `-time_penalty`.
- **Kết thúc / thành công** (mỗi agent): thành công khi đã biết bãi đáp và cách nó < `reach_r` (5 m) theo phương ngang; agent đã tới thì đứng yên. Va chạm kết thúc agent đó. Hết 150 s thì cắt cụt.
- **Chỉ số**: tỉ lệ thành công mỗi agent, ≥1 UAV tới, cả đội tới, thời gian tới lần phát hiện đầu và tới bãi đáp, độ phủ cuối, **trùng lặp** (`1 − |hợp| / Σ ô từng UAV khảo sát`), tỉ lệ cặp liên lạc được, va chạm.
- Vị trí bãi đáp: chọn ngẫu nhiên mỗi episode trong bể các khoảng trống (độ dốc < 7°, không thân/tán trong 4 m / dưới 18 m), cách trọng tâm các UAV ≥ 55 m.

## 6. Đường cơ sở bắt buộc
`random`, `random_walk` (lang thang mượt), `lawnmower` (quét luống chia dải theo số UAV; dùng vị trí và hướng thật của UAV, nên là mốc tham chiếu chứ không phải đối thủ công bằng).
Đường cơ sở chứng minh bài toán giải được: `lawnmower` phải đạt ≥ 75% **[test]** `test_lawnmower_finds_the_pad_and_beats_a_random_walk`.

## 7. Giao thức đánh giá
1. **Thế giới đánh giá cố định** `EVAL_WORLD_SEED` (`experiments/missions.py`): cùng cho mọi hạt giống huấn luyện và mọi phương pháp; thế giới huấn luyện lấy từ seed khác.
2. Chính sách **tất định**; ≥ 128 episode mỗi (phương pháp × hạt giống).
3. **Đơn vị lặp lại là hạt giống huấn luyện**, ít nhất 5. Báo cáo trung bình ± nửa độ rộng khoảng tin cậy 95% (phân phối t theo hạt giống): `experiments/aggregate.py`. Gộp các episode của một lần chạy sẽ đánh giá thấp độ bất định (cùng một mạng).
4. So sánh hai phương pháp chỉ có ý nghĩa khi khoảng tin cậy không chồng nhau; một hạt giống không đủ (đã thấy lệch tới 13 điểm giữa hai lần chạy cùng cấu hình).
5. Mọi lần chạy ghi `config.json` (siêu tham số, phiên bản torch, GPU), `train_log.csv`, `eval.json`, checkpoint.

## 8. Chuẩn API
`uavsim.gym_api`: `UAVGymEnv` (Gymnasium), `UAVVectorEnv`, `UAVParallelEnv` (PettingZoo). Phải qua `check_env` và `parallel_api_test` với mọi tác vụ, kể cả
tác vụ có kênh tin nhắn. **[test]** `tests/test_gym_api.py`. Quy ước kết thúc theo Gymnasium 1.x (terminated/truncated, autoreset cùng bước với `info["final_obs"]`).
Tính xác định: cùng `seed` cho cùng quỹ đạo; cảm biến và render dùng luồng ngẫu nhiên riêng, không đổi quỹ đạo. **[test]**

## 9. Giới hạn đã biết (đừng bỏ qua khi trích số liệu)
- Hằng số vật lý, cảm biến, tán lá, xác suất xuyên lá là giá trị điển hình hoặc giả định; chưa hiệu chỉnh/xác thực trên máy bay thật.
- Bộ phát hiện bãi đáp là mô hình lý tưởng hoá (không phải xử lý ảnh).
- Vùng khảo sát bỏ qua che khuất; ô lưới thô (10 m) so với tầm cảm biến.
- Miền 200 m với 1-3 UAV; chưa kiểm tổng quát hoá sang miền khác, số UAV khác, địa hình khác, mật độ cây khác.
- Chưa có thí nghiệm cắt tin nhắn cho bậc `learned` và chưa có kết quả nhiều hạt giống (xem `reports/`).
- `lawnmower` dùng thông tin đặc quyền (vị trí, hướng).
