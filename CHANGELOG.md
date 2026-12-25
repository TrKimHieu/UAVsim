# Changelog

## 0.5.2
- Hoàn thiện **`UAVSurveyLand-v0`** (`SurveyLandTask`) **bay luồn lách trong/dưới tầng rừng (`cruise_agl = (8, 14) m`, `max_agl = 14 m`)** bằng bộ nhớ lidar cục bộ và quy trình **DAgger → PPO** (không ảnh hưởng `UAVLand-v0` / `LandTask` / `models/land_stage100.pt`):
  - **Bộ nhớ lidar & dẫn đường (`uavsim/guidance.py`, `uavsim/mission.py`)**: bổ sung `Guidance` chỉ dùng cảm biến/odometry hợp lệ của UAV (`lidar3d` 100 frame gần nhất, `agl`, `pad_est`) để tạo `free_dist` (48 hướng hành lang trống, đóng khe `15°` giữa các tia lidar), `search_goal`, `terrain` và `plan` (`obs_dim = 319`); hoàn lại phạt `yaw_rate` khi đang tìm bãi (`unknown`) để UAV chủ động xoay quét; giữ nguyên toàn bộ cơ chế né cây `v0.4.2`, trần mềm `max_agl = 14 m`, sàn mềm `min_survey_agl = 3 m`, điều tốc sát vật cản và phạt va chạm 2 pha.
  - **DAgger + PPO (`uavsim/rl/ppo.py`, `experiments/train_survey.py`, `uavsim/policies.py`, `experiments/missions.py`)**: thêm `PPO.dagger()`, planner đối chứng `policies.survey_pilot`, và script `experiments/train_survey.py` (DAgger 60 phút → PPO 240 phút chọn mốc tốt nhất trên validation `seed 888` là `ppo_050`), kèm 3 unit test mới trong `tests/test_mission.py` (**85/85 passed**).
  - **Kết quả (`models/survey_land_stage100.pt`, `reports/survey_land`, `docs/media/survey_land.gif`, `README.md`)**: trên `EVAL_WORLD_SEED = 777000` (**256 episode**), `best.pt` (`ppo_050`) đạt **94,14%** thành công, **0,78%** va chạm (`0,78%` thân, `0,00%` tán), **0,00%** chạm đất lỗi, **5,08%** hết giờ, thấy bãi sau `68,9 s`, hoàn thành `76,8 s`, độ phủ `59,9%`, sai số tâm `0,23 m`, `vh = 0,17 m/s`, `vz = 1,04 m/s`, **`term_action_rate = 0,040`**, **`term_att_rate = 9,49 °/s`** (vượt teacher `survey_pilot` `86,72%` thành công / `1,56%` va chạm / `11,72%` hết giờ); báo cáo kèm đủ 4 GIF giai đoạn `0 - 25 - 50 - 100%` (`seed 999`) và `curves.png`.

## 0.5.1
- Huấn luyện và tối ưu hoàn chỉnh tác vụ **`UAVSurveyLand-v0`** (`SurveyLandTask`) qua 11 vòng thử nghiệm trên Colab Tesla T4, **giữ nguyên 100% `uavsim/mission.py` bản `v0.5.0`** (cả `LandTask` lẫn `SurveyLandTask` với `cover_gain = 0,3`, `found_bonus = 5`, không định hình thưởng phụ hay giáo trình spawn) và không ảnh hưởng checkpoint `models/land_stage100.pt`:
  - **Mã hoá tự tâm & Kiến trúc tách pha (`uavsim/rl/ppo.py`)**: thêm `Encoder(..., ego_survey=True)` chuyển lưới `visited` (400 chiều hệ thế giới) sang 99 đặc trưng hệ thân (`obs_dim = 213`: bản đồ chưa quét 7×7 cục bộ + 5×5 toàn cục, vector biên gần nhất & trọng tâm, mật độ 8 hướng, 4 khoảng cách biên, `pad_est`/`pad_close` cân bằng chân trời — tính thuần từ `obs`); thêm `DualActorCritic` (`dual_survey=True`) định tuyến mẫu `pad_known == 0` và `pad_known == 1` vào hai nhánh actor-critic độc lập kèm chuẩn hóa quan sát riêng từng pha (`obs_norm` / `obs_norm_l`), chuẩn hoá advantage và cân bằng loss/CAPS bất đối xứng (`caps_survey_scale`) theo từng pha, cùng `PPO.init_land_from()` và `PPO.bc_warmstart()` + `critic_warmup`.
  - **Quy trình BC → Critic Warmup → PPO (`uavsim/rl/ppo.py`, `experiments/missions.py`, `experiments/run.py`)**: khởi động hai nhánh từ `scripted_survey_lander` (16 rollout có nhiễu DART `σ = 0,12`, 8 epoch, cân bằng 50/50 hai pha) → 6 vòng `critic_warmup` hiệu chỉnh critic trước khi cập nhật actor → 90 phút PPO+CAPS (`gamma = 0,995`, `horizon = 128`, `minibatches = 8`, `lr = 2,2e-4 → 0,08×`, `clip = 0,18`, `target_kl = 0,022`, `bc_log_std_s = -0,95`, `bc_log_std_l = -1,40`, `max_log_std = -0,75`, `end_max_log_std = -2,35`, `std_anneal_start = 0,50`, `caps_t = 0,20`, `caps_s = 0,14`, `caps_survey_scale = 0,35`), giúp chính sách giữ quỹ đạo quét làn song song & hạ dọc mượt đồng thời dùng `lidar3d` né tán cây và mở rộng quét hết biên ngoài.
  - **Trực quan hoá & Báo cáo (`experiments/run.py`, `experiments/showcase.py`)**: bổ sung cờ `--bc-rollouts` và `--init-land-ckpt`, bảng chỉ số khảo sát (`time_to_first_detection_s`, `coverage_at_end`) trong `report.md`, và tự động chọn thời lượng/bước nhảy khung hình tua nhanh cho GIF episode 180 s.
  - **Kết quả (`models/survey_land_stage100.pt`, `reports/survey_land`, `docs/media/survey_land.gif`, `README.md`)**: trên `EVAL_WORLD_SEED = 777000`, `seed 0` (`survey_v11`, 8,85 triệu bước, 5 phút BC + 90 phút PPO trên Tesla T4) đạt **89,1%** (128 ep) / **89,5%** (256 ep) thành công, **5,1–5,5%** va chạm (**`0,0%` thân** trên 256 ep, `4,7–5,1%` tán), **0,0%** chạm đất lỗi (0/256), **5,5%** hết giờ (vượt `scripted_survey_lander` `67,2%` / `23,4%` va chạm và nhanh hơn ~40%: `56,8–62,0 s` vs `102,0 s`), sai số tâm `0,20–0,22 m`, `vh = 0,15–0,16 m/s`, `vz = 1,12–1,13 m/s`, và độ êm pha cuối vượt gấp 3 lần `v0.4.2` (`term_action_rate = 0,045–0,046`, `term_att_rate = 9,5–10,0 °/s`, `term_yaw_rate = 1,7 °/s`); báo cáo kèm trọn bộ 4 GIF giai đoạn `0 - 25 - 50 - 100%`.

## 0.5.0
- Thêm tác vụ nâng cao **bay xa, khảo sát, rồi hạ cánh** (`UAVSurveyLand-v0`): `SurveyLandTask(LandTask)` trong `uavsim/mission.py` (UAV xuất phát ở độ cao hành trình 25-30 m, cách bãi đáp ≥ 55 m, bãi chưa biết; lưới khảo sát 20×20 bằng `Sensors.pad_footprint`; quan sát thêm `pos`, `heading`, `visited`; thưởng thêm `cover_gain`/`found_bonus`, thưởng tiến về bãi tắt tới khi thấy bãi), `SurveyLandCfg`, hằng số dùng chung `SURVEY_PHYSICS`, `SURVEY_EPISODE_S`.
- `LandTask.reset` tách `_spawn(mask)` (cách đặt bãi + UAV) để tác vụ khảo sát thay; hành vi `LandTask` không đổi, checkpoint `models/land_stage100.pt` vẫn hợp lệ.
- `uavsim/policies.py`: thêm `lawnmower` (quét boustrophedon, 1 UAV, giữ độ cao) và `scripted_survey_lander` (mốc giải được: ~14/16 thành công).
- `experiments/missions.py`: spec `survey_land` (`--task survey_land`); `gym_api.py`: đăng ký `UAVSurveyLand-v0`; test mới trong `tests/test_mission.py`, `tests/test_gym_api.py`.
- Chưa huấn luyện PPO cho tác vụ này.

## 0.4.2
- Sửa: `gym.make("UAVLand-v0")` giờ dùng đúng môi trường huấn luyện (vật lý lọc lệnh, yaw 0,75 rad/s, cảm biến `pad` + `lidar3d`): cấu hình nằm một chỗ ở `uavsim/mission.py` (`LAND_PHYSICS`, `LAND_SENSOR_CFG`, `LAND_ENV`), `experiments/missions.py` dùng lại; có test so hai môi trường; checkpoint `models/land_stage100.pt` chạy trên `UAVLand-v0` (11/12 episode thành công trong kiểm tra nhanh).
- Cải thiện đồng thời khả năng né cây và triệt dao động 5 Hz ở pha hạ cánh cuối cho `LandTask` (chi tiết benchmark tại `docs/IMPROVEMENTS.md`):
  - **Chẩn đoán đánh giá (`uavsim/env.py`, `uavsim/mission.py`, `experiments/missions.py`, `experiments/run.py`)**: mở rộng `evaluate()` và bảng `report.md` thêm phân rã lỗi (`hit_trunk`, `hit_crown`, `bad_touchdown`), độ êm riêng pha hạ cánh cuối `agl < 3.5 m` (`term_action_rate`, `term_att_rate_deg_s`, `term_yaw_rate_deg_s`), vận tốc chạm đất (`mean_touch_vh_m_s`, `mean_touch_vz_m_s`), và hoàn thiện cờ `--smoke`.
  - **Né cây linh hoạt & Proximity Lidar (`uavsim/rl/ppo.py`, `uavsim/mission.py`, `experiments/missions.py`)**: khôi phục độ nhanh nhẹn (`tau_att = 0.18 s`, `tau_cmd = 0.08 s`, `action_slew = 0.20`, `yaw_rate_max = 0.75`), mở lại vòng dưới `lidar3d` (`24×3 = 72` tia, `-16°/-2°/+12°`) kèm mã hoá proximity phi tuyến (`lidar_prox_scale = 3.5` trong `Encoder`), rào cản né cây lồi không bão hòa (`u + 2u²`), `crash_tree` tăng theo Pha 2 (`12 → 22`), và giảm 85% phạt mượt khi ở sát cây.
  - **Hạ cánh êm không dao động 5 Hz (`uavsim/mission.py`, `uavsim/rl/ppo.py`)**: thêm điều chuẩn mượt chính sách **CAPS** (`caps_t = 0.15`, `caps_s = 0.10`) điều biến theo `LandTask.smooth_weight()`, phễu giảm tốc mềm theo độ cao Pha 2 (`vz_cap: 2.6 → 0.75 m/s`), `PadTracker` trung bình tích lũy thật (`ema_alpha = 1.0`, `min_alpha = 0.0`), bỏ xung đột bù gió ngang của `act_mag_term`, thưởng chạm đất nhẹ (`soft_touch_bonus = 4.0`) + căn tâm (`center_bonus = 12.0`), và lịch `std_anneal` 2 pha (`std_anneal_start = 0.45`, `end_max_log_std = -1.95`, `lr_final = 0.08`).
  - **Kết quả (`models/land_stage100.pt`, `reports/task2_land`, `README.md`)**: trên `EVAL_WORLD_SEED = 777000`, `seed 0` đạt **96.88%** thành công / **3.12%** va chạm (128 ep) và **97.27%** thành công / **2.34%** va chạm (256 ep), `mean_touch_dist = 0.250 m`, `term_action_rate = 0.095`, `term_att_rate = 30.6 °/s`, `term_yaw_rate = 3.6 °/s`, `mean_touch_vz = 1.27 m/s`.

## 0.4.1 (nhánh `feat/land-v0.4.1`)
- Giảm rung lắc pha hạ cánh cuối và mở rộng góc quét `lidar3d` cho `LandTask` (chi tiết benchmark tại `docs/IMPROVEMENTS.md`):
  - **Lọc định vị & Lidar 3D (`uavsim/mission.py`, `experiments/missions.py`)**: nâng cấp `PadTracker` dùng lọc trung bình tích lũy (`α = max(1/N, 0.05)`) triệt nhiễu tĩnh khi đến gần bãi đáp; nâng `lidar3d` lên 3 vòng `24×3 = 72` tia (`-12°/0°/+12°`, `obs_dim = 110`).
  - **Làm mượt pha hạ cánh cuối (`uavsim/mission.py`, `experiments/missions.py`, `uavsim/rl/ppo.py`)**: siết `tau_att = 0.22 s`, `tau_cmd = 0.11 s`, `action_slew = 0.14`, `yaw_rate_max = 0.55`; thêm phạt giảm tốc trước bãi (`w_near_pad_speed = 0.10`), phạt rung/xoay yaw riêng cho vùng hạ cánh cuối (`agl < 3.5 m`, `dh < 3 m`), tăng biên an toàn thân cây (`2.0 m`, `w_tree_clear = 0.25`), và hạ `end_max_log_std = -2.3`.
  - **Kết quả & Tài liệu (`models/land_stage100.pt`, `reports/task2_land`, `README.md`)**: `land_p5_s0` đạt `att_rate = 42.2 °/s` (pha hạ cánh cuối `35.7 °/s`), `yaw_rate = 11.4 °/s` (pha cuối `8.1 °/s`), thành công `91.41%`, va chạm `7.03%`, sai số tâm `0.34 m`.

## 0.4.0 (nhánh `feat/land-v0.4.0`)
- Nâng cấp ổn định bay, né vật cản và thuật toán PPO cho `LandTask` (xem chi tiết thông số, benchmark và hạn chế tại `docs/IMPROVEMENTS.md`):
  - **Vật lý & Điều khiển (`uavsim/config.py`, `uavsim/sim.py`, `uavsim/env.py`)**: thêm trễ thái độ `tau_att`, bộ lọc lệnh `tau_cmd`, giới hạn tốc độ đổi lệnh `action_slew`, và khâu tích phân PI bù gió `k_vel_i` (giữ mặc định `0.0` cho các task khác để tương thích ngược).
  - **Cảm biến & Nhiệm vụ (`uavsim/sensors.py`, `uavsim/mission.py`, `experiments/missions.py`)**: lọc EMA cho `PadTracker`, thêm `pad_close`, `prev_action`, `motion_hist`, gắn `lidar3d` lọc bỏ mặt đất (`lidar3d_obstacles_only=True`), và giáo trình 2 pha mượt hóa + căn tâm (`LandTask.set_progress`).
  - **PPO (`uavsim/rl/ppo.py`)**: `SquashedGaussian`, `RunningNorm` (obs/reward), clipped value loss, KL early stopping, `cosine LR`, và giảm dần `max_log_std`.
  - **Đánh giá & Tài liệu (`experiments/run.py`, `experiments/run_seeds.py`, `docs/IMPROVEMENTS.md`, `README.md`, `models/land_stage100.pt`, `reports/task2_land`)**: thêm 5 chỉ số ổn định/sai số tâm, script chạy đa hạt giống `run_seeds.py`, cập nhật `README.md`, `models/land_stage100.pt` và `reports/task2_land` theo kết quả `land_p3` seed 0 (`94.53%`), cùng benchmark `land_p1` (`89.8%`) và `land_p2` 3 seed (`93.75 ± 1.91%`).
- **Hạn chế đã ghi nhận**: Ưu tiên 3 mới benchmark 1 seed (`seed 0`); `att_rate` (`78.7 °/s`) còn cao hơn `scripted_lander` (`33.5 °/s`); cảm biến `pad` vẫn lý tưởng hóa.

## 0.3.0
- Repo thu về **một nhiệm vụ**: UAV spawn ngẫu nhiên và hạ cánh xuống bãi đáp (`LandTask`). Bỏ các tác vụ khảo sát, đội UAV, đuổi bắt (`FindPadTask`, `TeamFindPadTask`, `PursuitTask`, `CommCfg`), các đường cơ sở tương ứng, và các script/notebook sweep.
- Bỏ phần 3D (USD, Isaac, Blender, tài nguyên cây, `uavsim/export.py`) và test của nó; `usd-core` không còn là phụ thuộc.
- `experiments/run.py` và `showcase.py` chỉ còn tác vụ hạ cánh (`--task` mặc định `land`).
- README và docs viết lại theo hướng dẫn chạy và huấn luyện trên Kaggle: `docs/KAGGLE.md`, `notebooks/kaggle_land.ipynb`; README mở đầu theo kiểu trang môi trường của Gymnasium (mô tả, action/observation space, thưởng, trạng thái đầu, kết thúc, tham số).
- Đăng ký `gym.make("UAVLand-v0")` (và `gym.make_vec`) với cấu hình hạ cánh mặc định; `UAVForest-v0` vẫn còn.
- Cơ chế hạ cánh, quan sát, thưởng không đổi: checkpoint `models/land_stage100.pt` và kết quả 89,1% vẫn đúng.

## 0.2.1
- Quan sát của tác vụ khảo sát có thêm `heading` (cos yaw, sin yaw; `FindCfg.heading`): bản đồ và vị trí ở hệ thế giới còn lệnh ở hệ thân, nên thiếu hướng mũi làm chính sách không biết đi về phía ô chưa khảo sát (`reports/search_sweep/diagnostics`). Kết quả khảo sát trước 0.2.1 không so sánh được.
- `notebooks/tutorial.ipynb` (hạ cánh, chạy hết trên môi trường sạch), `models/land_stage100.pt`, `notebooks/kaggle/` (mẫu đã gỡ tên tài khoản), README có demo và hướng dẫn Kaggle/Colab.
- Sửa: các script trong `experiments/` import được trong Jupyter (`sys.stdout.reconfigure` không có ở stdout của Jupyter).
- `experiments/bc_diag.py`, `ablate_msg.py`, `plot_sweep.py`, `make_sweep.py --tag`; `scripts/make_bundle.py` dựng gói gửi người khác.

## 0.2.0
- Tác vụ khảo sát viết lại (`FindPadTask`/`TeamFindPadTask`): **vùng khảo sát = nón của cảm biến bãi đáp** (một nguồn: `Sensors.pad_footprint`) thay cho "ô cách UAV ≤ 25 m"; lưới 20×20.
  Kết quả huấn luyện khảo sát trước 0.2.0 **không so sánh được** với bản này (phần thưởng và quan sát khác).
- Niềm tin riêng từng UAV (bản đồ, vị trí bãi đáp) tách khỏi bản đồ thật dùng cho thưởng và chỉ số; thêm chỉ số trùng lặp và tỉ lệ cặp liên lạc.
- Lớp giao tiếp `CommCfg` (`none`, `oracle`, `range`, `learned`), tầm, mất gói, kênh tin nhắn học được (`Task.msg_dim`, `Task.message`; `UAVEnv.action_dim = base_action_dim + msg_dim`).
- Đường cơ sở `policies.lawnmower`; `experiments/aggregate.py` (trung bình ± khoảng tin cậy theo hạt giống); thế giới đánh giá cố định `EVAL_WORLD_SEED`.
- Trình vẽ: bãi đáp vẽ lên nền đất, vùng nhìn thấy thật của hai camera, cửa sổ FOV nhìn xuống.
- `docs/SPEC.md`.

## 0.1.0
- Mô phỏng lô torch, cảm biến, Gymnasium/PettingZoo, tác vụ điểm đến/hạ cánh/khảo sát/đuổi bắt, PPO, 5 tác vụ huấn luyện thử.
