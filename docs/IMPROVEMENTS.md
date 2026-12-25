# Nhật ký chỉnh sửa & cải thiện UAVsim (so với bản gốc `6639831`)

Tài liệu này ghi lại toàn bộ các thay đổi đã áp dụng lên `UAVsim` so với commit gốc `6639831` (*README in Gymnasium environment-page style; register UAVLand-v0*), lý do kỹ thuật của từng thay đổi và kết quả benchmark tương ứng.

---

## Tổng quan lộ trình cải thiện

| Phiên bản | Mục tiêu chính | Kết quả Eval (128 ep, thế giới mới) |
|---|---|---|
| **Bản gốc (`land_s0`, commit `6639831`)** | Baseline PPO + `LandTask` ban đầu | Thành công `67.2%`, va chạm `10.2%`, lỗi hạ cánh `22.6%`, thời gian `7.4 s` |
| **Ưu tiên 1 (`land_p1_s0`)** | Ổn định pha hạ cánh, lọc nhiễu `PadTracker`, thêm `pad_close`, `prev_action`, `tau_att` | Thành công **`89.8%`**, va chạm `10.2%`, lỗi hạ cánh **`0.0%`**, thời gian **`5.5 s`** |
| **Ưu tiên 2 (`land_p2_s0..s2`)** | Giảm va chạm cây (`lidar2d` 24 tia + phạt khoảng cách cây), giảm rung lắc (`tau_cmd`, `w_att_rate`, `w_tilt`), bù gió (`k_vel_i` + `motion_hist`), nâng cấp PPO (`SquashedGaussian`, `RunningNorm`, `ReturnNorm`, clipped V-loss, KL early stop), đánh giá đa hạt giống (seed `0, 1, 2`) | **3-seed mean ± std (384 ep)**: Thành công **`93.75 ± 1.91%`** (đỉnh Seed 1: **`96.09%`**), va chạm **`5.73 ± 2.05%`**, lỗi hạ cánh **`0.26%`**, sai số tâm **`0.34 ± 0.07 m`**, thời gian **`4.76 ± 0.17 s`**, `att_rate = 114.2 °/s` |
| **Ưu tiên 3 (`land_p3_s0`, v0.4.0)** | `lidar3d` 2 vòng lọc bỏ mặt đất (`32` tia), `action_slew = 0.25`, `yaw_rate_max = 0.8`, giáo trình 2 pha, `cosine LR`, `max_log_std: -0.35 → -1.5`, train 50 phút (seed 0) | **Seed 0 (128 ep)**: Thành công **`94.53%`**, va chạm **`4.69%`**, lỗi hạ cánh **`0.00%`**, sai số tâm **`0.202 m`**, thời gian **`4.95 s`**, `action_rate = 0.321`, `att_rate = 78.7 °/s`, `yaw_rate = 11.5 °/s`, `tilt = 18.9°` |
| **Giai đoạn 4 (`land_p4_s0`)** | `lidar3d` 3 vòng (`20×3 = 60` tia, `-16/-1/+14°`), `tau_att = 0.20 s`, `tau_cmd = 0.10 s`, `action_slew = 0.15`, `yaw_rate_max = 0.6`, `w_near_pad_speed = 0.10`, nới đệm cây (`1.8 m`) | **Seed 0 (128 ep)**: Thành công **`96.09%`**, va chạm **`3.91%`**, hết giờ **`0.00%`**, sai số tâm **`0.352 m`**, thời gian **`4.96 s`**, `action_rate = 0.223`, `att_rate = 48.3 °/s`, `yaw_rate = 14.9 °/s`, `tilt = 16.5°` |
| **Giai đoạn 5 (`land_p5_s0`, v0.4.1)** | `PadTracker` lọc trung bình tích lũy (`min_alpha = 0.05`), `lidar3d` 3 vòng (`24×3 = 72` tia, `obs_dim = 110`), phạt êm riêng vùng hạ cánh cuối (`agl < 3.5 m`, `dh < 3 m`), `tau_att = 0.22 s`, `tau_cmd = 0.11 s`, `action_slew = 0.14`, `end_max_log_std = -2.3` | **Seed 0 (128 ep)**: Thành công **`91.41%`**, va chạm **`7.03%`**, hết giờ **`0.00%`**, sai số tâm **`0.340 m`**, thời gian **`5.11 s`**, `action_rate = 0.210`, `att_rate = 42.2 °/s` (pha cuối `35.3 °/s`), `yaw_rate = 11.4 °/s` (pha cuối `7.8 °/s`), `tilt = 15.3°` |
| **Giai đoạn 6 (`land_v042_caps_s0`, v0.4.2)** | Tách linh hoạt né cây (`tau_att=0.18`, `tau_cmd=0.08`, `action_slew=0.20`, `yaw_rate_max=0.75`) + `lidar3d` `-16/-2/+12°` proximity encoding (`3.5`) + rào cản cây lồi không bão hòa (`crash_tree: 12→22`) + phễu giảm tốc mềm Pha 2 + `PadTracker` trung bình tích lũy thật (`1/N`) + lịch `std_anneal` 2 pha + **CAPS** điều biến theo vùng (`smooth_weight`) | **Seed 0 (128 ep)**: Thành công **`96.88%`**, va chạm **`3.12%`** (`3.12%` thân, `0.00%` tán), chạm lỗi `0.00%`, sai số tâm **`0.250 m`**, `vz = 1.27 m/s`, `action_rate = 0.152` (pha cuối **`0.095`**), `att_rate = 45.6 °/s` (pha cuối **`30.6 °/s`**), `yaw_rate = 8.5 °/s` (pha cuối **`3.6 °/s`**) · **256 ep**: Thành công **`97.27%`**, va chạm **`2.34%`** |

---

## Chi tiết thay đổi — Giai đoạn 1 (Ưu tiên 1: Ổn định & Chính xác hạ cánh)

### 1. Mô hình vật lý thái độ bay (`uavsim/config.py`, `uavsim/sim.py`)
- **Bản gốc**: `pitch` và `roll` được tính tức thời từ gia tốc lệnh `atan2(a_cmd, G)` ở mỗi bước `dt = 0.02 s`, gây nhảy bậc thang mỗi khi đổi lệnh điều khiển.
- **Thay đổi**:
  - Thêm `Cfg.tau_att: float = 0.0` (giữ `0.0` làm mặc định để tương thích 100% với các test vật lý gốc).
  - Trong `Sim._physics`, khi `tau_att > 0`, áp dụng bộ lọc bậc 1: `pitch += (1 - exp(-dt / tau_att)) * (pitch_des - pitch)` (tương tự cho `roll`).
  - Bật `tau_att = 0.10 s` cho task `land` trong `experiments/missions.py` (sau đó nâng lên `0.15 s` ở Giai đoạn 2).

### 2. Lọc nhiễu định vị bãi đáp & tín hiệu cự ly gần (`uavsim/mission.py`)
- **Bản gốc**: `PadTracker.update` ghi đè thẳng phép đo mới nhất có nhiễu `pad_sigma = 0.15 m`/trục; `pad_est` chia tuyến tính cho `pad_range = 40 m` nên khi cách pad `1–2 m`, tín hiệu chỉ còn `0.025–0.05`.
- **Thay đổi**:
  - Thêm lọc EMA (`ema_alpha = 0.35`) trong `PadTracker.update` sau lần phát hiện đầu tiên để triệt nhiễu vị trí.
  - Thêm `PadTracker.rel_body_close(scale=5.0)` trả về `tanh(rel_body / 5.0)` (`pad_close`, 3 chiều) giúp mạng nhạy hơn ~8 lần khi căn tâm gần pad.

### 3. Lịch sử hành động & Reward Shaping hạ cánh (`uavsim/env.py`, `uavsim/mission.py`)
- **Bản gốc**: Không lưu hành động trước; `LandTask.reward` chỉ có `prog - 0.1 * too_fast_v + bonus - crash - time_penalty`, không phạt tốc độ ngang gần mặt đất hay độ giật hành động.
- **Thay đổi**:
  - `UAVEnv`: Lưu `last_action` và `prev_action` ở mỗi bước `step()` và reset về `0` khi `reset()`.
  - `LandTask.obs_spec` / `observe`: Thêm `pad_close` (3) và `prev_action` (4).
  - `LandCfg` & `LandTask.reward`: Thêm phạt mượt hành động (`w_action_rate`), phạt tốc độ xoay yaw (`w_yaw_rate`), phạt tốc độ ngang và dọc khi `agl < 3.0 m` (`w_hspeed = 0.25`, `w_vspeed = 0.20`), phạt hạ thấp ngoài bán kính pad (`w_offpad_low = 0.10`), và thưởng căn tâm (`center_bonus = 5.0`).

---

## Chi tiết thay đổi — Giai đoạn 2 (Ưu tiên 2: Né cây, Bù gió, Chống rung camera & Nâng cấp PPO)

### 4. Giảm rung lắc camera & bộ điều khiển PI bù gió (`uavsim/config.py`, `uavsim/sim.py`)
- **Vấn đề ở `land_p1_s0`**: Lệnh 10 Hz đổi dạng bậc thang qua 5 bước vật lý (`0.02 s`) làm `a_cmd`, `pitch`, `roll` và camera gắn cứng trên thân UAV vẫn rung; vòng điều khiển vận tốc thuần P bị trôi tĩnh dưới gió nền `0–4 m/s`.
- **Thay đổi**:
  - Thêm `Cfg.tau_cmd: float = 0.0` (bộ lọc thông thấp bậc 1 trên lệnh đầu vào, bật `tau_cmd = 0.08 s` cho `land`) và nâng `tau_att` lên `0.15 s` để triệt giật bậc thang ở cả gia tốc lẫn góc nghiêng camera.
  - Thêm `Cfg.k_vel_i: float = 0.0` và `Cfg.vel_int_max: float = 2.5` (khâu tích phân PI có chống bão hòa anti-windup trong vòng điều khiển vận tốc, bật `k_vel_i = 1.0` cho `land`) giúp tự triệt trôi tĩnh do gió ổn định.

### 5. Nhận thức lịch sử chuyển động (`motion_hist`) & Giảm va chạm cây (`lidar2d` + phạt khoảng cách cây)
- **`uavsim/mission.py`**:
  - Thêm `motion_hist` (2 bước quá khứ × 10 chiều = 20 số, kết hợp khung hiện tại trong `proprio`/`prev_action` tạo chuỗi 3 khung `[t, t-1, t-2]`, gồm `[vb_x, vb_y, vb_z, pitch, roll, yaw_rate, last_action(4)]` đã chuẩn hóa), tự động reset chuẩn theo `mask` khi episode mới bắt đầu. Giúp policy nhận biết xu hướng chuyển động và tự bù gió giật (`gust_sigma = 0.5 m/s`).
  - Nâng cấp `LandCfg` & `LandTask.reward`:
    - Cân bằng phần thưởng hạ cánh & thời gian: `bonus = 25.0`, `center_bonus = 5.0`, `crash = 12.0`, `time_penalty = 0.04` (tránh cả hai bẫy: tự đâm sớm lẫn treo lơ lửng trên pad tới hết giờ).
    - Trọng số ổn định có kẹp biên an toàn: `w_action_rate = 0.05`, `w_att_rate = 0.005` (phạt `pitch_rate² + roll_rate²`), `w_yaw_rate = 0.015`, `w_tilt = 0.03` (phạt góc nghiêng khi `agl < 3.0 m` và `dh < 4.0 m`), `w_offpad_low = 0.05`.
    - Thêm `w_tree_clear = 0.08` phạt khi tiến gần thân cây (`trunk < 1.2 m`) hoặc tán cây (`crown < 1.10`).
- **`experiments/missions.py` & `uavsim/viz.py`**:
  - Gắn cảm biến `lidar2d` 24 tia ngang (cách nhau `15°`, tầm `16 m`) vào task `land` (`sensors=("pad", "lidar2d")`) — né thân/tán cây ở độ cao bay mà không bị tia chúc xuống nhận nhầm mặt đất phẳng của bãi đáp thành vật cản khi đang hạ cánh.
  - Tổng chiều quan sát `obs_dim = 62` (`proprio` 7 + `pad_est` 3 + `pad_close` 3 + `pad_known` 1 + `prev_action` 4 + `motion_hist` 20 + `lidar2d` 24).
  - Cập nhật `uavsim/viz.py` hỗ trợ vẽ thêm cả `lidar3d` khi sử dụng.

### 6. Nâng cấp thuật toán PPO (`uavsim/rl/ppo.py`)
- **Bản gốc**: Gaussian không giới hạn chỉ `.clamp(-1, 1)` bên ngoài `logp`, không chuẩn hóa động `obs`/`reward`, không value clipping, không KL early stopping.
- **Thay đổi**:
  - **`RunningNorm`**: Chuẩn hóa online Welford cho vector quan sát (chỉ cập nhật khi rollout, đóng băng khi eval, lưu/nạp cùng checkpoint).
  - **`ReturnNorm`**: Chuẩn hóa phần thưởng theo độ lệch chuẩn return chiết khấu giúp ổn định `value_loss` (log `train_log.csv` vẫn ghi reward gốc để dễ so sánh).
  - **`SquashedGaussian` (`tanh`-normal)**: Áp dụng `tanh` cùng hiệu chỉnh Jacobian chính xác, ổn định số học cho `logp`, kèm kẹp `log_std ∈ [-2.5, 0.0]` và mềm hóa `mean = 4 * tanh(raw / 4)`.
  - **Clipped Value Loss & KL Early Stopping**: Bật `clip_v = True` và dừng sớm epoch khi `approx_kl > 1.5 * target_kl` (`target_kl = 0.03`).

### 7. Thước đo độ ổn định & Quy trình chạy đa hạt giống (`experiments/missions.py`, `experiments/run.py`, `experiments/run_seeds.py`)
- Bổ sung 5 chỉ số định lượng độ ổn định & độ chính xác vào `evaluate()`, `eval.json`, và `report.md`:
  - `mean_touch_dist_m`: sai số khoảng cách ngang tới tâm bãi đáp lúc hạ cánh thành công (m).
  - `mean_action_rate`: độ biến thiên hành động trung bình `||a_t - a_{t-1}||`.
  - `mean_att_rate_deg_s`: tốc độ rung góc nghiêng trung bình `sqrt(pitch_rate² + roll_rate²)` (°/s).
  - `mean_yaw_rate_deg_s`: tốc độ lắc ngang yaw trung bình `|yaw_rate|` (°/s).
  - `mean_tilt_deg`: góc nghiêng thân trung bình (°).
- Cải thiện xuất GIF trong `experiments/run.py`: ghi đầy đủ 10 Hz (tốc độ thực 1×) trong 15 giây đầu thay vì bỏ cách khung hình, giúp quan sát độ mượt camera chính xác hơn.
- Tạo mới `experiments/run_seeds.py` để chạy liên tục nhiều seed (`0, 1, 2`) và xuất bảng tổng hợp `mean ± std` (`summary.json`, `summary.md`).

### 8. Kiểm thử bổ sung (`tests/test_physics.py`, `tests/test_mission.py`)
- `test_attitude_lag_smooths_step_response`: kiểm tra bộ lọc bậc 1 `tau_att`.
- `test_command_filter_and_integral_wind_rejection`: kiểm tra bộ lọc lệnh `tau_cmd` và triệt trôi gió của khâu tích phân `k_vel_i`.
- `test_land_task_exposes_pad_close_and_prev_action`: kiểm tra `pad_close`, `prev_action`, và `motion_hist`.
- `test_ppo_squashed_gaussian_and_running_norm_roundtrip`: kiểm tra huấn luyện PPO mới + lưu/nạp checkpoint (`obs_norm`, `rew_norm`, `SquashedGaussian`) tái lập hành động tất định khớp tuyệt đối.

---

## Kết quả Benchmark Đa hạt giống — Ưu tiên 2 (`seed 0, 1, 2`, 40 phút/seed, Tesla T4)

Mỗi seed đánh giá tất định trên **128 episode thế giới mới** (`EVAL_WORLD_SEED = 777000`, tổng **384 episode**):

| Chính sách | Thành công (%) | Va chạm (%) | Hết giờ (%) | Thời gian (s) | Sai số tâm (m) | Action rate | Att rate (°/s) | Yaw rate (°/s) | Góc nghiêng (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO Ưu tiên 2 (TB ± SD)** | **93.75 ± 1.91** | **5.73 ± 2.05** | 0.26 ± 0.37 | **4.76 ± 0.17** | **0.34 ± 0.07** | 0.56 ± 0.06 | 114.24 ± 15.61 | 27.61 ± 1.18 | 23.41 ± 0.39 |
| — Seed 0 | 91.41 | 8.59 | 0.00 | 4.62 | 0.26 | 0.53 | 110.00 | 28.99 | 23.90 |
| — Seed 1 | **96.09** | **3.91** | 0.00 | 4.66 | 0.34 | 0.51 | 97.59 | 27.73 | 23.38 |
| — Seed 2 | 93.75 | 4.69 | 0.78 | 5.00 | 0.43 | 0.65 | 135.11 | 26.11 | 22.94 |
| `scripted_lander` (viết tay) | 80.21 ± 1.95 | 16.67 ± 3.01 | 0.00 ± 0.00 | 8.69 ± 0.20 | 0.18 ± 0.01 | 0.05 ± 0.00 | 33.55 ± 1.48 | 4.82 ± 0.35 | 14.42 ± 0.66 |
| `random` | 0.26 ± 0.37 | 84.64 ± 1.61 | 14.58 ± 1.33 | – | – | 1.55 ± 0.00 | 164.31 ± 0.20 | 45.16 ± 0.22 | 19.60 ± 0.02 |

### Ghi chú đánh giá độ ổn định
- **Độ tin cậy & chính xác**: Đạt bước tiến lớn — thành công `93.75% ± 1.91%`, va chạm giảm từ `10.2% → 5.73%`, sai số tâm `0.34 m`, lỗi chạm đất trượt gần như `0%`.
- **Độ mượt camera / thân bay**: Chưa phải mức êm nhất tuyệt đối do PPO tối ưu hạ cánh rất nhanh (`4.76 s`, góc nghiêng trung bình `23.4°`, `att_rate = 114 °/s`, `yaw_rate = 27.6 °/s`), trong khi `scripted_lander` bay chậm hơn (`8.69 s`) nhưng rất êm (`att_rate = 33.6 °/s`, `yaw_rate = 4.8 °/s`). Hướng tối ưu tiếp theo để đạt độ êm tối đa mà không mất độ chính xác là **fine-tune pha 2** từ checkpoint `stage_100.pt` với trọng số phạt mượt cao hơn + giới hạn tốc độ đổi lệnh (`slew-rate limit`) hoặc thêm gimbal 2 trục cho camera.

---

## Chi tiết thay đổi — Giai đoạn 3 (Ưu tiên 3: Tối ưu cực đại — Né cây 3D lọc mặt đất + Triệt rung camera + Giáo trình 2 pha)

### 9. Lidar 3D lọc bỏ mặt đất (`uavsim/sensors.py`, `experiments/missions.py`)
- Thêm `SensorCfg.lidar3d_obstacles_only: bool = False`. Khi bật `True`, `Sensors._lidar3d` loại bỏ các tia trúng địa hình (`kind == 1`), chỉ giữ thân cây (`kind == 2`) và tán cây (`kind == 3`).
- Cấu hình cho task `land`: 2 vòng `lidar3d` (`lidar3d_az = 16`, `lidar3d_el = (-18°, +4°, 2)` = 32 tia, tầm `16 m`, `obs_dim = 70`). Vòng `-18°` nhìn thấy tán/thân cây bên dưới đường hạ cánh mà không nhận nhầm mặt đất bãi đáp là tường vật cản.

### 10. Giới hạn tốc độ đổi lệnh & tốc độ xoay (`uavsim/config.py`, `uavsim/env.py`, `experiments/missions.py`)
- Thêm `Cfg.action_slew: float = 0.0` (giới hạn độ thay đổi tối đa mỗi kênh hành động trong 1 bước `0.1 s` tại `UAVEnv.step`, lưu `raw_action` để reward vẫn phạt chính lệnh thô trước khi kẹp).
- Bật cho `land`: `action_slew = 0.25`, `tau_att = 0.16 s`, `tau_cmd = 0.08 s`, `yaw_rate_max = 0.8 rad/s`, `k_vel_i = 1.0`.

### 11. Giáo trình 2 pha mượt hóa & căn tâm (`uavsim/mission.py`, `uavsim/rl/ppo.py`)
- `LandTask.set_progress(frac)` tự động tăng mượt trọng số ổn định từ `frac = 0.55 → 0.85`:
  - `w_action_rate`: `0.05 → 0.18`, `w_att_rate`: `0.005 → 0.030`, `w_yaw_rate`: `0.02 → 0.10`, `w_tilt`: `0.03 → 0.10`, thêm `w_cruise_tilt_final = 0.03`.
  - `time_penalty`: giảm `0.04 → 0.015` (giảm áp lực bay gấp sau khi đã học hạ cánh tốt).
  - Thêm phễu căn tâm gần mặt đất `center_funnel` (`w_center_approach: 0.02 → 0.06` khi `agl < 3.5 m`) + nâng `center_bonus = 8.0`.
- Nâng cấp `PPO.train()`:
  - **Cosine LR schedule** (`3e-4 → 1.5e-5`).
  - **Giảm dần `max_log_std`** (`std_anneal = True`, từ `-0.35` xuống `-1.5`, tức `std <= 0.223` ở cuối train) để tinh chỉnh quỹ đạo sát cây và hạ cánh cực êm.

---

## Kết quả Benchmark Ưu tiên 3 (`land_p3_s0`, 50 phút, Tesla T4) so sánh trực tiếp trên Seed 0

| Phiên bản (cùng Seed 0, 128 ep eval thế giới mới) | Thành công (%) | Va chạm (%) | Lỗi hạ cánh (%) | Thời gian (s) | Sai số tâm (m) | Action rate | Att rate (°/s) | Yaw rate (°/s) | Góc nghiêng (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bản gốc (`land_s0`) | 67.2 | 10.2 | 22.6 | 7.36 | – | – | – | – | – |
| Ưu tiên 1 (`land_p1_s0`) | 89.8 | 10.2 | 0.0 | 5.53 | – | – | – | – | – |
| Ưu tiên 2 (`land_p2/s0`) | 91.41 | 8.59 | 0.00 | 4.62 | 0.255 | 0.529 | 110.0 | 29.0 | 23.9 |
| **Ưu tiên 3 (`land_p3_s0`, v0.4.0)** | 94.53 | 4.69 | 0.00 | 4.95 | 0.202 | 0.321 | 78.7 | 11.5 | 18.9 |
| **Giai đoạn 4 (`land_p4_s0`)** | **96.09** | **3.91** | 0.00 | 4.96 | 0.352 | 0.223 | 48.3 | 14.9 | 16.5 |
| **Giai đoạn 5 (`land_p5_s0`, v0.4.1)** | 91.41 | 7.03 | 0.00 | 5.11 | 0.340 | 0.210 | 42.2 | 11.4 | 15.3 |
| **Giai đoạn 6 (`land_v042_caps_s0`, v0.4.2, 128 ep)** | **96.88** | **3.12** | **0.00** | 5.28 | 0.250 | **0.152** | 45.6 | **8.5** | 17.1 |
| **Giai đoạn 6 (`land_v042_caps_s0`, v0.4.2, 256 ep)** | **97.27** | **2.34** | **0.00** | 5.24 | 0.251 | **0.153** | 45.9 | **8.5** | 17.1 |

### Phân tích kỹ thuật Giai đoạn 6 (v0.4.2 — Khám phá nguyên nhân dao động 5 Hz & giải pháp CAPS)
- **Phát hiện Jacobian mất ổn định**: Khi thử bản `land_v042_s0` chưa có CAPS, dù đã đạt `97.66%` thành công / `2.34%` va chạm (256 ep), pha hạ cánh cuối vẫn dao động `72.7 °/s`. Đo trực tiếp đạo hàm `∂a_t/∂prev_action` tại bước 42 trên bãi đáp cho kết quả **`[-2.335, -2.368]`** (`|λ| > 1`, vòng lặp phản hồi âm mạnh tự duy trì dao động 5 Hz hình thành từ Pha 1 để triệt nhiễu khám phá).
- **Hiệu quả của CAPS (`caps_t = 0.15`, `caps_s = 0.10`) điều biến theo `LandTask.smooth_weight()`**: Đưa đường chéo Jacobian về vùng ổn định **`[-0.953, -0.938]`**, kéo `term_action_rate` giảm **69%** (`0.303 → 0.095`), `term_att_rate` giảm **58%** (`72.7 → 30.6 °/s`, và dưới `agl = 1 m` chỉ còn `2–4 °/s`), `term_yaw_rate` còn **`3.6 °/s`**, sai số tâm **`0.250 m`**, trong khi vẫn giữ trọn tỉ lệ thành công **`96.88%` (128 ep) / `97.27%` (256 ep)** và va chạm **`3.12%` (128 ep) / `2.34%` (256 ep)**.
| `scripted_lander` (viết tay, trên env P3) | 81.25 | 14.84 | 3.91 | 8.93 | 0.161 | 0.050 | 33.5 | 4.8 | 14.2 |

- Tất cả các chỉ số trên **Seed 0** đều cải thiện đồng thời: thành công tăng từ `91.41% → 94.53%`, va chạm giảm gần một nửa (`8.59% → 4.69%`), sai số tâm giảm xuống `20.2 cm`, tốc độ lắc yaw giảm `60%` (`29.0 → 11.5 °/s`), action rate giảm `39%` (`0.529 → 0.321`), độ rung góc nghiêng giảm `29%` (`110.0 → 78.7 °/s`), và `std` cuối train siết gọn về `0.224`.

---

## Mức 3 (v0.7.0): 3 UAV cùng tìm bãi đáp rồi cùng hạ cánh (`TeamSurveyLandTask`)

Bài toán khác với `LandTask` ở trên, nên các con số dưới đây không so được với bảng của mức 1.

### Đã làm gì

- **Bộ nhớ riêng của từng UAV (`uavsim/guidance.py`)**: nhớ 100 khung `lidar3d`, giữ 160 điểm gần nhất, tính khoảng trống theo 48 hướng (`free_dist`). Chỉ dùng cảm biến của chính UAV đó và những gì nghe được từ đồng đội trong 60 m (có test).
- **Tìm bãi có phối hợp**: bản đồ đã quét được gộp giữa các UAV nghe được nhau (`belief`); mỗi UAV nhường vùng gần đồng đội hơn (`search_goal`).
- **Bộ hoạch định `plan`**: thử 98 vận tốc, mô phỏng độ trễ lệnh thật, chấm độ thoáng, tiến độ và khoảng cách tới đồng đội. Mỗi UAV giữ một độ cao riêng và đáp vào một điểm riêng cách tâm bãi 1,1 m.
- **Mạng `DualActorCritic`**: một mạng chung cho 3 UAV, có nhánh tìm bãi và nhánh hạ cánh. Mạng nhận `plan` làm quan sát và ra lệnh cuối, nên đây là chính sách **lai**.
- **Huấn luyện**: DAgger 45 phút theo `team_pilot`, rồi PPO 90 phút (11,5 triệu agent-bước) với bước học nhỏ và nhánh hạ cánh giữ nguyên (`freeze_landing`).

### Kết quả (seed 0, 256 đội, `EVAL_WORLD_SEED = 777000`)

| | Model | Model, tắt liên lạc | Script viết tay |
|---|---:|---:|---:|
| Cả đội hạ cánh (%) | **92,6** | 80,9 | 94,1 |
| Từng UAV hạ cánh (%) | 96,7 | 92,3 | 98,0 |
| Va chạm mỗi UAV (%) | 1,4 | 2,1 | 1,0 |
| – tán cây / đồng đội (%) | 1,4 / 0,0 | 1,3 / 0,8 | 1,0 / 0,0 |
| Hết giờ (%) | 1,8 | 5,6 | 0,9 |
| Vùng quét trùng (%) | 35,5 | 47,4 | 35,3 |
| Thấy bãi lần đầu (s) | 27,4 | 37,3 | 28,5 |
| Thời gian hạ cánh (s) | 64,6 | 82,4 | 65,6 |
| Vận tốc chạm đất, trung bình / lớn nhất (m/s) | 0,10 / 0,26 | 0,10 / 0,26 | 0,10 / 0,10 |
| Att rate pha hạ cánh cuối (°/s) | 0,58 | 0,56 | 0,19 |

### Phân tích

- **Liên lạc đóng góp thật.** Cùng một model, tắt liên lạc thì mất 11,7 điểm ở tỉ lệ cả đội. Phần lớn là do hết giờ (1,8% lên 5,6%): các UAV quét lại chỗ của nhau và phải tự tìm bãi. Va chạm với đồng đội cũng xuất hiện (0% lên 0,8%) vì không còn biết đồng đội ở đâu. Va chạm tán cây gần như không đổi.
- **PPO chưa thêm được gì đo được.** Trong 90 phút PPO, tỉ lệ thành công của từng UAV lúc huấn luyện đứng yên quanh 98%. Trên thế giới kiểm định (64 đội), bản chỉ học bắt chước đã đạt 96,9%, bằng mốc `ppo_050` được chọn. Trên 256 đội, model kém script viết tay 4 đội, nằm trong sai số.
- **Lý do có thể (chưa kiểm chứng):** mạng đã bắt chước rất sát script viết tay nên còn ít chỗ để cải thiện, và bước học PPO được đặt nhỏ để không làm hỏng chính sách ban đầu.
- **Chạm đất êm** nhờ giữ nguyên nhánh hạ cánh. Ở mức 2, PPO không khóa nhánh này đã làm chạm đất mạnh hơn.

### Hạn chế

1. Một hạt giống huấn luyện: chưa có độ lệch chuẩn giữa các lần chạy.
2. Tập kiểm định chỉ có 64 đội, không đủ để phân biệt các mốc 96,9% với nhau.
3. UAV bay trên tán cây (khoảng 25–30 m) lúc tìm bãi; chưa thử đội bay dưới tán.
4. Liên lạc là lý tưởng trong tầm 60 m: không mất gói, không trễ, cây và địa hình không che sóng.
5. Độ cao và điểm đáp do số thứ tự của UAV quyết định, không phải do mạng tự thỏa thuận.

### Hướng tiếp theo

- Huấn luyện thêm seed 1 và 2, và chấm mốc trên nhiều đội hơn.
- Xem lại các episode va tán cây và hết giờ của model để biết script viết tay sai ở đâu, vì mạng đang thừa hưởng các lỗi đó.
- Thử liên lạc mất gói hoặc có trễ, và so nhiều giá trị `comm_range`.

---

## Hạn chế còn tồn tại & Lưu ý (Limitations)

1. **Ưu tiên 3 mới chạy 1 seed (`seed 0`)**: Khác với Ưu tiên 2 đã kiểm chứng 3 seed (`0, 1, 2` — `93.75 ± 1.91%`), bản Ưu tiên 3 mới benchmark trên `seed 0` (`94.53%`), chưa có độ lệch chuẩn qua nhiều seed.
2. **Độ mượt camera so với controller viết tay**: `att_rate` đã giảm xuống `78.7 °/s` (`yaw_rate = 11.5 °/s`), nhưng vẫn cao hơn `scripted_lander` (`33.5 °/s`, `4.8 °/s`) do PPO bay nhanh hơn gần gấp đôi (`4.95 s` vs `8.93 s`). Ngoài ra, camera trong `uavsim/viz.py` gắn cứng vào khung thân UAV (chưa có gimbal 2 trục bù `pitch/roll`).
3. **Vẫn còn `4.69%` va chạm cây**: Chủ yếu xảy ra khi khoảng cách spawn ban đầu có tán/nhánh cây hẹp hoặc khi gió giật mạnh đẩy lệch quỹ đạo ở cự ly gần.
4. **Cảm biến & Sim2Real**:
   - Cảm biến `pad` (`Sensors._pad`) vẫn là bộ phát hiện hình học lý tưởng hóa (nhiễu Gaussian `0.15 m`), chưa phải phát hiện bãi đáp từ ảnh RGB của camera.
   - Chưa có Domain Randomization cho các tham số động lực học (`k_vel`, `k_drag`, `tau_att`, `tau_cmd`, `mass`).
5. **Tương thích checkpoint**: Checkpoint `models/land_stage100.pt` trên nhánh `feat/land-v0.4.0` đã được cập nhật sang cấu hình mới (`obs_dim = 70`), không còn dùng cho cấu hình `obs_dim = 11` ở nhánh `main`.

---

## Hướng cải thiện tiếp theo cho bản 0.4.0

Dựa trên kết quả `land_p3_s0` (94,53% thành công, 4,69% va chạm, `att_rate = 78,7 °/s`, `yaw_rate = 11,5 °/s`, sai số tâm `0,202 m`), các điểm có thể làm tiếp để tăng độ ổn định và độ tin cậy của chính bài toán `LandTask` (`8–25 m`) gồm:

1. **Chạy đủ 3 hạt giống (`seed 0, 1, 2`) cho bản 0.4.0**:
   - Dùng `experiments/run_seeds.py` để lấy trung bình và độ lệch chuẩn qua 384 episode đánh giá, thay vì mới có số liệu 1 seed (`seed 0`).
2. **Giảm thêm độ rung thái độ và camera (`att_rate`: `78,7 °/s` → gần mức `33,5 °/s` của `scripted_lander`)**:
   - Giảm nhẹ `v_max` hoặc giới hạn tốc độ ngang khi còn cách bãi đáp `< 4 m` (tránh bay lao nhanh rồi phanh gấp sát đất làm pitch/roll giật mạnh).
   - Hoặc tách riêng gimbal 2 trục bù `pitch/roll` cho phần render camera onboard trong `uavsim/viz.py` mà không làm chậm phản ứng điều khiển bay.
3. **Giảm nốt `4,69%` va chạm cây**:
   - Thử bổ sung thêm 1 vòng tia `lidar3d` hướng lên nhẹ (ví dụ `+12°` hoặc `+15°`) hoặc tăng nhẹ tầm/mật độ tia ở bán cầu trước để UAV nhìn rõ tán cây chìa ra phía trên khi đổi hướng gấp.
   - Tăng nhẹ phạt khoảng cách gần tán/thân cây ở giai đoạn 2 (`set_progress`) khi UAV vẫn đang ở độ cao có cây.
4. **Thử nghiệm với cảm biến và vật lý gần thực tế hơn**:
   - **Domain Randomization**: ngẫu nhiên hóa nhẹ các hằng số `k_vel`, `k_drag`, `tau_att`, `tau_cmd` theo từng episode để chính sách không phụ thuộc vào một bộ thông số cố định.
   - **Cảm biến bãi đáp có trễ / mất khung hình (dropout) hoặc chuyển dần sang phát hiện từ ảnh**: thay thế dần cảm biến `pad` lý tưởng hóa bằng mô hình có xác suất mất dấu hoặc đầu vào thị giác (`camera`).

---

## Danh sách file thay đổi so với bản gốc (`6639831`)
- Đã sửa: `uavsim/config.py`, `uavsim/sim.py`, `uavsim/env.py`, `uavsim/sensors.py`, `uavsim/mission.py`, `uavsim/viz.py`, `uavsim/rl/ppo.py`, `experiments/missions.py`, `experiments/run.py`, `tests/test_physics.py`, `tests/test_mission.py`
- Tạo mới: `experiments/run_seeds.py`, `docs/IMPROVEMENTS.md`
