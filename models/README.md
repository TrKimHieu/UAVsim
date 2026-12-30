# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO + CAPS, MLP 256x256, hạt giống 0, 3,82 triệu bước, 50,2 phút trên Colab Tesla T4, uavsim 0.4.2).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **96,9%**, va chạm **3,1%** (`3,1%` thân cây, `0,0%` tán cây), chạm đất lỗi `0,0%`, hết giờ `0,0%`, sai số tâm `0,25 m`, vận tốc chạm đất `vh = 0,25 m/s`, `vz = 1,27 m/s`, `att_rate = 45,6 °/s` (pha hạ cánh cuối `30,6 °/s`), `yaw_rate = 8,5 °/s` (pha cuối `3,6 °/s`); kiểm tra mở rộng 256 episode: thành công **97,3%**, va chạm **2,3%**. Đường cơ sở (128 ep): script viết tay `72,7%` (va chạm `24,2%`), ngẫu nhiên `0%` (va chạm `95,3%`).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số, `lidar3d` mã hoá proximity phi tuyến `lidar_prox_scale = 3,5`). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).

---

`team_survey_land.pt`: chính sách mức 3, **3 UAV cùng tìm một bãi đáp rồi cùng hạ cánh** (`experiments/train_team_survey.py`, DAgger 45 phút theo `policies.team_pilot` rồi PPO 90 phút, chọn mốc `ppo_025`, hạt giống 0, Colab Tesla T4, uavsim 0.7.1). Một mạng `DualActorCritic` dùng chung cho cả 3 UAV. Đây là chính sách **lai**: bộ hoạch định viết tay đề xuất lệnh, mạng ra lệnh cuối. Từ 0.7.1 đội **bay thuận mũi, không xoay vòng vòng**; checkpoint 0.7.0 không dùng được với planner mới.

Đánh giá trên thế giới cố định (`EVAL_WORLD_SEED = 777000`, **256 đội**, chính sách tất định; nguồn: [`eval_final.json`](../reports/team_survey_land/eval_final.json)):

| | Model | Model, tắt liên lạc | Script viết tay |
|---|---|---|---|
| Cả đội hạ cánh (`team_success_all`) | **96,5%** | 90,6% | 94,9% |
| Từng UAV (trung bình; UAV 0 / 1 / 2) | 98,6% (99,2 / 98,4 / 98,0) | 96,4% (96,5 / 96,1 / 96,5) | 97,8% (98,8 / 97,3 / 97,3) |
| Va chạm mỗi UAV (tán cây / đồng đội) | 0,4% (0,4 / 0) | 0,4% (0,4 / 0) | 0,4% (0,4 / 0) |
| Hết giờ | 1,0% | 3,3% | 1,8% |
| Thời gian hạ cánh | 73,3 s | 88,4 s | 77,1 s |
| Vận tốc chạm đất, trung bình / lớn nhất | 0,11 / 0,33 m/s | 0,10 / 0,29 m/s | 0,10 / 0,10 m/s |
| Yaw rate trung bình (`mean_yaw_rate`) | **9,3 °/s** | 9,6 °/s | 9,6 °/s |
| Bay mũi đi trước (`forward_flight_frac`) | **99,9%** | 99,9% | 99,8% |

Sai số chuẩn khoảng ±1,2–1,9 điểm: model nhỉnh hơn script viết tay 1,6 điểm, **chưa đủ để khẳng định là hơn**. Đội bay tìm bãi trên tán cây (25–30 m). Chưa chạy thử trong Isaac Sim. Một hạt giống, một lần huấn luyện.

Quan sát (15 khóa, `Encoder` mã hóa thành 327 số): `proprio`, `pos`, `heading`, `visited`, `others`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d`, `free_dist`, `search_goal`, `terrain`, `plan`. Đổi `TeamSurveyLandTask` hoặc `Guidance` làm checkpoint này hết hiệu lực.

Nạp và đánh giá lại (chạy ở thư mục gốc của repo; 64 đội, trên CPU khá lâu):

```python
from experiments.missions import EVAL_WORLD_SEED, PROPRIO_SCALE, build, evaluate
from uavsim.rl import PPO

dev = "cuda"                                                          # "cpu" nếu không có GPU
env0, spec = build("team_survey_land", dev, 1, 0)                     # chỉ để dựng mạng
ppo = PPO(env0, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp)
ppo.load("models/team_survey_land.pt")

env, _ = build("team_survey_land", dev, 64, EVAL_WORLD_SEED, auto_reset=False)
env.reset(seed=EVAL_WORLD_SEED)
r = evaluate(env, ppo.policy(deterministic=True), batches=1)          # batches=4: đủ 256 đội như bảng trên
print(r["team_success_all"], r["agent0"]["collision"])
```

Tắt liên lạc: đặt `env.task.c.comm_range = 0.0` trước `env.reset(...)`. Xem một episode: `python experiments/showcase_team.py --ckpt models/team_survey_land.pt --gif outputs/showcase/team.gif`.
