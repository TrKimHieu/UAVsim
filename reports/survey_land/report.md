# Báo cáo: Bay xa, khảo sát tìm bãi đáp rồi hạ cánh (`UAVSurveyLand-v0`, `v0.5.2`)

*Cập nhật ngày 2026-12-25 từ kết quả huấn luyện `survey_night` (`outputs/survey_night/run/eval_final.json`, `progress.log`, `train_log.csv`).*

## 1. Nhiệm vụ

```text
LandTask with the pad **out of sight**: the UAV starts inside/under the canopy (Cfg.cruise_agl 8-14 m, matching LandTask v0.4.2),
at least `min_pad_dist` m from a pad whose position it does not know, so it must survey through the forest (dodging trunks and crowns
with lidar3d under the `max_agl` ceiling), detect the pad with the forward-down pad sensor, fly to it and land exactly as in LandTask
(same success test, same obstacle-avoidance & terminal-landing reward). Needs altitude_control (the UAV owns its altitude).
A cell counts as surveyed when its centre lies in the pad sensor's cone (`Sensors.pad_footprint`, no occlusion), the same cone the detector uses.
obs: LandTask's + pos (2) + heading (2) + visited (grid^2) + Guidance features (`free_dist` 96, `search_goal` 3, `terrain` 3, `plan` 4).
reward: LandTask's + yaw_back (while searching) + cover_gain per new cell + found_bonus at first detection - convex penalty above max_agl.
```

## 2. Thiết lập

- Thế giới: miền 200 m (lưới 1.0 m), độ cao địa hình 30 m, mật độ cây 0.05 cây/m², va chạm `slide`, độ cao bay mặc định [8.0, 14.0] m (`max_agl = 14.0 m`).
- Số UAV: 1; bước điều khiển 10 Hz; giới hạn mỗi episode 180 s.
- Cảm biến: `pad`, `lidar3d` (24×3 = 72 tia `-16°/-2°/+12°`, bỏ mặt đất, tầm 16 m); hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Bộ nhớ & dẫn đường (`uavsim/guidance.py`): `Guidance` chỉ đọc dữ liệu hợp lệ của chính UAV (`lidar3d` 100 frame gần nhất, odometry, `agl`, `pad_est`) để tính `free_dist` (khoảng trống hành lang 48 hướng), `search_goal` (vùng chưa phơi sáng), `terrain` (độ dốc mặt đất) và `plan` (gợi ý từ `survey_pilot`), nâng tổng chiều mã hoá `Encoder(ego_survey=True)` lên **319 số** (`lidar_prox_scale = 3.5`).
- Mạng: `DualActorCritic` (`dual_survey=True`), hai nhánh MLP `[256, 256]` tanh độc lập theo `obs["pad_known"]` kèm chuẩn hoá quan sát riêng từng pha (`obs_norm` / `obs_norm_l`).
- Quy trình huấn luyện (`experiments/train_survey.py`):
  1. **DAgger (60 phút)** bắt chước `policies.survey_pilot` trên GPU (`RTX 3050 6GB`, 256 env song song) → đạt **92,2%** trên tập val (`seed 888`, 64 ep).
  2. **PPO + CAPS (240 phút, `lr=1e-4`, `horizon=64`, `minibatches=4`, `critic_warmup=12`, `progress_start=0.65`, `caps_t=0.05`, `caps_s=0.03`)** tinh chỉnh từ checkpoint DAgger; chấm chọn mốc tốt nhất trên tập val (`seed 888`): `ppo_025` (`96,9%`), **`ppo_050` (`95,3%` thành công, `0,0%` va chạm — được chọn làm `best.pt`)**, `ppo_075` (`90,6%`), `ppo_100` (`87,5%`).
- Phần cứng: NVIDIA GeForce RTX 3050 6GB Laptop GPU, `torch 2.6.0+cu124`.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

## 4. Đánh giá (chính sách tất định, thế giới mới `EVAL_WORLD_SEED = 777000`, 256 episode)

64 env × 4 lượt = **256 episode** mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện và thế giới validation (`seed 888`).

| đối tượng | thành công | va chạm | hết giờ | thời gian (s) | sai số tâm (m) | action rate | att rate (°/s) | yaw rate (°/s) | góc nghiêng (°) |
|---|---|---|---|---|---|---|---|---|---|
| **đã huấn luyện (`best.pt` / `ppo_050`)** | **94,14%** | **0,78%** | **5,08%** | 76,8 | 0,23 | 0,12 | 34,8 | 39,7 | 12,3 |
| `survey_pilot` (viết tay, có bộ nhớ) | 86,72% | 1,56% | 11,72% | 70,9 | 0,04 | 0,09 | 23,0 | 39,0 | 10,1 |

| đối tượng | trúng thân | trúng tán | chạm đất lỗi | vh chạm (m/s) | vz chạm (m/s) | term action | term att (°/s) | term yaw (°/s) | thấy bãi (s) | độ phủ cuối (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **đã huấn luyện (`best.pt` / `ppo_050`)** | **0,78%** | **0,00%** | **0,00%** | 0,17 | 1,04 | **0,040** | **9,49** | 8,46 | 68,9 | **59,9%** |
| `survey_pilot` (viết tay, có bộ nhớ) | 0,00% | 1,56% | 0,00% | 0,03 | 0,56 | 0,015 | 3,01 | 1,78 | 61,9 | 55,2% |

*(Tham chiếu các baseline không có bộ nhớ `Guidance` trước đó trên cùng `EVAL_WORLD_SEED = 777000`, 128 ep: `scripted_survey_lander` đạt `3,9%`, `random` đạt `0,0%`.)*

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới cố định `seed = 999`)

*Bốn GIF dưới đây dùng chung `seed = 999` để theo dõi tiến bộ qua các mốc của `best.pt`: `0%` (khởi tạo ngẫu nhiên) → `25%` (sau 60 phút DAgger) → `50%` (`ppo_025`, +60 phút PPO) → `100%` (`best.pt` / `ppo_050`, +120 phút PPO).*

**0% — khởi tạo (chưa huấn luyện)** (459 khung hình; 180,0 s mô phỏng; thất bại / hết giờ)

![khởi tạo (chưa huấn luyện)](gifs/stage_000.gif)

**25% — sau DAgger 60 phút (`dagger.pt`)** (210 khung hình; 80,7 s mô phỏng; thành công)

![sau DAgger 60 phút](gifs/stage_025.gif)

**50% — PPO 60 phút (`ppo_025.pt`)** (211 khung hình; 81,0 s mô phỏng; thành công)

![PPO 60 phút](gifs/stage_050.gif)

**100% — mô hình chọn lọc cuối (`best.pt` / `ppo_050.pt`)** (208 khung hình; 79,8 s mô phỏng; thành công)

![kết thúc (best.pt)](gifs/stage_100.gif)

Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = mục tiêu/bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.

## 6. Hạn chế (đọc trước khi trích số liệu)

- Kiến trúc là **Hybrid (`Guidance` planner + `DAgger` + `PPO`)**: quan sát có `free_dist`, `search_goal`, `terrain`, `plan` (tính từ cảm biến & odometry hợp lệ của UAV, không đọc dữ liệu đặc quyền), không phải end-to-end thuần từ lidar đơn khung.
- Một lần huấn luyện, một hạt giống (`seed 0`): không có khoảng tin cậy đa seed.
- Vật lý, cảm biến, tán lá và thông số bãi đáp là mô hình đơn giản hoá, chưa hiệu chỉnh trên máy bay thật.
