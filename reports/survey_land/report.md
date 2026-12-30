# Báo cáo: Bay xa, khảo sát tìm bãi đáp rồi hạ cánh (`UAVSurveyLand-v0`, `v0.5.3`)

*Cập nhật ngày 2026-12-30 từ kết quả huấn luyện trên Colab Tesla T4 (`eval.json`, `train_log.csv`, `config.json` trong thư mục này).*

## 1. Nhiệm vụ

```text
LandTask with the pad **out of sight**: the UAV starts inside/under the canopy (Cfg.cruise_agl 8-14 m, matching LandTask v0.4.2),
at least `min_pad_dist` m from a pad whose position it does not know, so it must survey through the forest (dodging trunks and crowns
with lidar3d under the `max_agl` ceiling), detect the pad with the forward-down pad sensor, fly to it and land exactly as in LandTask
(same success test, same obstacle-avoidance & terminal-landing reward). Needs altitude_control (the UAV owns its altitude).
A cell counts as surveyed when its centre lies in the pad sensor's cone (`Sensors.pad_footprint`, no occlusion), the same cone the detector uses.
obs: LandTask's + pos (2) + heading (2) + visited (grid^2) + Guidance features (`free_dist` 96, `search_goal` 3, `terrain` 3, `plan` 4).
reward: LandTask's (its yaw-rate penalty included: no spinning to search) + cover_gain per new cell + found_bonus at the first detection
- convex penalty above max_agl - w_nose for cruising off the nose.
```

## 2. Thiết lập

- Thế giới: miền 200 m (lưới 1.0 m), độ cao địa hình 30 m, mật độ cây 0.05 cây/m², va chạm `slide`, độ cao bay mặc định [8.0, 14.0] m (`max_agl = 14.0 m`).
- Số UAV: 1; bước điều khiển 10 Hz; giới hạn mỗi episode 180 s.
- Cảm biến: `pad`, `lidar3d` (24×3 = 72 tia `-16°/-2°/+12°`, bỏ mặt đất, tầm 16 m); hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Bộ nhớ & dẫn đường (`uavsim/guidance.py`): `Guidance` chỉ đọc dữ liệu hợp lệ của chính UAV (`lidar3d` 100 frame gần nhất, odometry, `agl`, `pad_est`) để tính `free_dist` (khoảng trống hành lang 48 hướng), `search_goal` (vùng chưa phơi sáng), `terrain` (độ dốc mặt đất) và `plan` (lệnh gợi ý của `survey_pilot`), nâng tổng chiều mã hoá `Encoder(ego_survey=True)` lên **319 số** (`lidar_prox_scale = 3.5`).
- **Bay thuận mũi, không xoay vòng vòng**: `survey_pilot` không còn `spin = 1.0`. Mũi bám hướng bay (`k_yaw = 1,0 1/s`, lệnh yaw tối đa `0,6`), hết tốc độ `4,5 m/s` chỉ về phía mũi và còn `1,2 m/s` khi cua gắt, đứng yaw khi cách bãi dưới `4 m`. Đường bay lượn chữ S nông (`±10°`, chu kỳ `4 s`, mũi bám theo) để các tia lidar cách nhau `15°` quét kín cả thân cây nằm đúng hướng va chạm.
- Thưởng: phạt `yaw_rate` áp dụng đầy đủ ở cả pha tìm bãi lẫn hạ cánh (bỏ khoản hoàn phạt của `v0.5.2`), thêm phạt nhẹ khi bay hành trình lệch mũi quá `30°` hoặc bay lùi (`w_nose = 0,10`).
- Mạng: `DualActorCritic` (`dual_survey=True`), hai nhánh MLP `[256, 256]` tanh độc lập theo `obs["pad_known"]` kèm chuẩn hoá quan sát riêng từng pha (`obs_norm` / `obs_norm_l`).
- Quy trình huấn luyện (`experiments/train_survey.py`):
  1. **DAgger (30 phút)** bắt chước `policies.survey_pilot` trên GPU (256 env song song) → đạt **88,7%** thành công / `2,3%` va chạm trên tập val (`seed 888`, 256 ep).
  2. **PPO + CAPS (100 phút, 8,60 triệu bước, `lr=1e-4`, `horizon=64`, `minibatches=4`, `critic_warmup=12`, `progress_start=0.65`, `caps_t=0.05`, `caps_s=0.03`)** tinh chỉnh từ checkpoint DAgger; chấm chọn mốc tốt nhất trên tập val (`seed 888`, 256 ep mỗi mốc, chỉ xét mốc có `mean_yaw_rate ≤ 15 °/s`), thành công / va chạm: `ppo_025` (`89,1%` / `1,2%`), `ppo_050` (`89,1%` / `2,0%`), **`ppo_075` (`89,5%` / `0,4%`, được chọn làm `best.pt`)**, `ppo_100` (`87,5%` / `0,8%`).
- Phần cứng: Google Colab, NVIDIA Tesla T4, `torch 2.14.1+cu130`.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

## 4. Đánh giá (chính sách tất định, thế giới mới `EVAL_WORLD_SEED = 777000`, 256 episode)

128 env × 2 lượt = **256 episode** mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện và thế giới validation (`seed 888`).

| đối tượng | thành công | va chạm | hết giờ | thời gian (s) | sai số tâm (m) | action rate | att rate (°/s) | yaw rate (°/s) | góc nghiêng (°) |
|---|---|---|---|---|---|---|---|---|---|
| **đã huấn luyện (`best.pt` / `ppo_075`)** | **90,23%** | **1,17%** | **8,59%** | 79,3 | 0,22 | 0,15 | 38,0 | **13,0** | 12,6 |
| `survey_pilot` (viết tay, có bộ nhớ) | 85,55% | 1,95% | 12,50% | 84,1 | 0,03 | 0,09 | 19,1 | 12,2 | 9,9 |

| đối tượng | trúng thân | trúng tán | chạm đất lỗi | vh chạm (m/s) | vz chạm (m/s) | term action | term att (°/s) | term yaw (°/s) | thấy bãi (s) | độ phủ cuối (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **đã huấn luyện (`best.pt` / `ppo_075`)** | **0,78%** | **0,39%** | **0,00%** | 0,19 | 0,97 | **0,030** | **8,47** | 2,51 | 70,5 | **56,7%** |
| `survey_pilot` (viết tay, có bộ nhớ) | 1,17% | 0,78% | 0,00% | 0,03 | 0,56 | 0,015 | 3,06 | 0,42 | 75,1 | 58,3% |

**Kiểm toán độ cao và độ thuận mũi** (cùng 256 episode; bước hành trình là bước có `vh > 1,5 m/s`):

| đối tượng | mũi đi trước, `cos(mũi, vận tốc) > 0,7` | bay lùi, `cos < 0` | tốc độ trung bình (m/s) | độ cao trung bình (m) | thời gian trên 14 m |
|---|---|---|---|---|---|
| **đã huấn luyện (`best.pt` / `ppo_075`)** | **98,55%** | 0,13% | 3,98 | 5,05 | 0,01% |
| `survey_pilot` (viết tay, có bộ nhớ) | 99,45% | 0,00% | 3,82 | 4,97 | 0,00% |

So với `v0.5.2` trên cùng `EVAL_WORLD_SEED`: `mean_yaw_rate` `39,7 → 13,0 °/s`, thành công `94,14% → 90,23%`, va chạm `0,78% → 1,17%`; phần giảm thành công chủ yếu là hết giờ (`5,08% → 8,59%`). Chấm lại độc lập trên CPU (64 env × 1 lượt, cùng `EVAL_WORLD_SEED`): `85,9%` thành công, `0%` va chạm, `mean_yaw_rate = 13,0 °/s`, mũi đi trước `98,8%`.

*(Tham chiếu các baseline không có bộ nhớ `Guidance` trước đó trên cùng `EVAL_WORLD_SEED = 777000`, 128 ep: `scripted_survey_lander` đạt `3,9%`, `random` đạt `0,0%`.)*

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới cố định `seed = 999`)

*Bốn GIF dưới đây dùng chung `seed = 999` để theo dõi tiến bộ qua các mốc của `best.pt`: `0%` (khởi tạo ngẫu nhiên) → `25%` (sau 30 phút DAgger) → `50%` (`ppo_050`, +50 phút PPO) → `100%` (`best.pt` / `ppo_075`, +75 phút PPO). Một episode chỉ để minh hoạ: thời gian tìm thấy bãi phụ thuộc nhiều vào hướng rẽ ban đầu.*

**0% — khởi tạo (chưa huấn luyện)** (296 khung hình; 114,9 s mô phỏng; trôi rồi va chạm)

![khởi tạo (chưa huấn luyện)](gifs/stage_000.gif)

**25% — sau DAgger 30 phút (`dagger.pt`)** (242 khung hình; 93,5 s mô phỏng; thành công)

![sau DAgger 30 phút](gifs/stage_025.gif)

**50% — PPO 50 phút (`ppo_050.pt`)** (279 khung hình; 108,3 s mô phỏng; thành công)

![PPO 50 phút](gifs/stage_050.gif)

**100% — mô hình chọn lọc cuối (`best.pt` / `ppo_075.pt`)** (82 khung hình; 29,2 s mô phỏng; thành công)

![kết thúc (best.pt)](gifs/stage_100.gif)

Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = mục tiêu/bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.

## 6. Hạn chế (đọc trước khi trích số liệu)

- Kiến trúc là **Hybrid (`Guidance` planner + `DAgger` + `PPO`)**: quan sát có `free_dist`, `search_goal`, `terrain`, `plan` (tính từ cảm biến & odometry hợp lệ của UAV, không đọc dữ liệu đặc quyền), không phải end-to-end thuần từ lidar đơn khung.
- Một lần huấn luyện, một hạt giống (`seed 0`): không có khoảng tin cậy đa seed.
- Vật lý, cảm biến, tán lá và thông số bãi đáp là mô hình đơn giản hoá, chưa hiệu chỉnh trên máy bay thật.
- Kiểu bay đã hợp với UAV thật hơn (không xoay liên tục, không bay lùi), nhưng `uavsim` vẫn không mô phỏng mô-men rotor 6-DoF và chính sách **chưa được chạy thử trong Isaac Sim**.
