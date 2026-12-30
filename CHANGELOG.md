# Changelog

## 0.7.1

Đội 3 UAV **bay thuận mũi, loại bỏ hoàn toàn kiểu xoay vòng vòng** của 0.7.0 (xoay trung bình 29 °/s tính cả chuyến), vốn chỉ bay được nhờ mô hình yaw tách rời trong `uavsim/sim.py` và không khớp UAV 6-DoF thật / Isaac Sim. Port giải pháp đã kiểm chứng ở nhánh `survey_land` 0.5.3 sang đội `(E, D, ...)`. Quan sát, vật lý (`sim.py`, `config.py`), cảm biến, `LandTask`, `SurveyLandTask` và `models/land_stage100.pt` không đổi.

- **Planner (`uavsim/guidance.py`)**: xoá `spin`; mũi mỗi UAV bám hướng bay (`k_yaw = 1,0 1/s`, lệnh tối đa `0,6`), hướng về điểm đáp riêng khi còn dưới `10 m`, đứng yaw khi còn dưới `4 m` hoặc gần như đứng yên. Tốc độ `6,5 → 4,5 m/s`, chỉ bay hết tốc về phía mũi, lệch mũi nhiều thì còn `1,2 m/s`. Các hướng thử bám quanh hướng bay hiện tại nên quỹ đạo là đường cong liên tục. Đường bay lượn chữ S nông (`±10°`, chu kỳ `4 s`, ba UAV lệch pha nhau) để quét kín khe `15°` của `lidar3d`.
- **Phối hợp giữ nguyên**: điểm đáp riêng, độ cao riêng, tránh đồng đội, chờ khi có đồng đội ngay phía dưới, chia sẻ bản đồ và vị trí bãi trong `60 m`. Đội vẫn bay tìm bãi **trên tán cây** (25–30 m).
- **Thưởng (`TeamSurveyLandTask`)**: xoá khoản hoàn phạt tốc độ xoay khi chưa biết bãi; thêm phạt nhẹ khi bay hành trình lệch mũi quá `30°` hoặc bay lùi (`w_nose = 0,10`).
- **Đánh giá & huấn luyện**: `evaluate` thêm `forward_flight_frac`, `backward_flight_frac`, `mean_agl_m`, `frac_above_14m`, `mean_speed_m_s`; `train_team_survey.py` lưu thêm `stage_000.pt`, chỉ chọn mốc có `mean_yaw_rate ≤ 15 °/s` (`--max-yaw`), báo cáo thêm bảng kiểm toán kiểu bay; test mới chặn kiểu xoay quay lại.
- **Kết quả** (`models/team_survey_land.pt`, `reports/team_survey_land/`): DAgger 45 phút + PPO 90 phút trên Colab T4, seed 0, chọn `ppo_025`, 256 đội trên `EVAL_WORLD_SEED`:
  - Model: cả đội **96,5%** (0.7.0: 92,6%), từng UAV 98,6%, va chạm 0,4% (đồng đội 0%), hết giờ 1,0%, chạm đất lỗi 0%, chạm đất 0,11 m/s (lớn nhất 0,33 m/s).
  - Kiểu bay: `mean_yaw_rate` **9,3 °/s** (pha cuối 0,1 °/s), bay mũi đi trước **99,9%**, `term_att_rate` 0,4 °/s, `term_action_rate` 0,009, góc nghiêng trung bình 9,0°.
  - Cùng model, tắt liên lạc: cả đội 90,6%, vùng quét trùng 47,5% (có liên lạc: 38,4%).
  - Script viết tay `team_pilot`: cả đội 94,9%. PPO nhỉnh hơn 1,6 điểm, vẫn nằm trong sai số.
  - Thời gian hạ cánh dài hơn (`64,6 → 73,3 s`) vì bay chậm hơn. Chưa kiểm chứng trong Isaac Sim.

## 0.7.0

Huấn luyện mức 3 (3 UAV). `LandTask`, `SurveyLandTask` và `models/land_stage100.pt` không đổi (so từng bit quỹ đạo với 0.6.0).

- `uavsim/guidance.py`: `Guidance` của nhánh `survey_land`, vector hoá theo UAV `(E, D, ...)`: bộ nhớ `lidar3d`, `free_dist`, bản đồ tìm kiếm gộp với `belief`, `terrain`, và bộ hoạch định `plan` có né đồng đội. Chỉ đọc thông tin của chính UAV đó và đồng đội nghe được.
- `TeamSurveyLandTask`: quan sát thêm `free_dist`, `search_goal`, `terrain`, `plan`; hoàn phạt tốc độ xoay khi chưa biết bãi.
- `uavsim/rl/ppo.py`: `DualActorCritic`, `PPO.dagger`, `critic_warmup`, CAPS theo pha, `freeze_landing`, học tiếp sau khi bị ngắt (`minutes_done`).
- `experiments/train_team_survey.py`, `notebooks/colab_team_survey.ipynb`, `scripts/pack_colab.py`, `policies.team_pilot`.
- `evaluate`: thêm `hit_uav`, `p95_touch_vz_m_s`, `max_touch_vz_m_s`.
- **Kết quả** (`models/team_survey_land.pt`, `reports/team_survey_land/`): DAgger 45 phút + PPO 90 phút trên Colab T4, seed 0, 256 đội trên `EVAL_WORLD_SEED`:
  - Model: cả đội **92,6%**, từng UAV 96,7%, va chạm 1,4%, hết giờ 1,8%, chạm đất 0,10 m/s (lớn nhất 0,26 m/s).
  - Cùng model, tắt liên lạc: cả đội 80,9%, va chạm 2,1%, vùng quét trùng 47,4% (có liên lạc: 35,5%).
  - Script viết tay `team_pilot`: cả đội 94,1%. PPO **chưa vượt** script viết tay; chênh lệch nằm trong sai số ±1,7 điểm.
- `experiments/showcase_team.py`: GIF cả đội tua nhanh khoảng 7× (vùng quét, liên lạc, độ cao, phóng to bãi đáp); `docs/media/team_survey_land.gif` và 4 GIF mốc `0/25/50/100`.
- `train_team_survey.py`: `rebuild_report` viết lại báo cáo từ `eval_final.json`; báo cáo thêm mục "Đọc kết quả thế nào" và bảng GIF.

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
