# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO + CAPS, MLP 256x256, hạt giống 0, 3,82 triệu bước, 50,2 phút trên Colab Tesla T4, uavsim 0.4.2).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **96,9%**, va chạm **3,1%** (`3,1%` thân cây, `0,0%` tán cây), chạm đất lỗi `0,0%`, hết giờ `0,0%`, sai số tâm `0,25 m`, vận tốc chạm đất `vh = 0,25 m/s`, `vz = 1,27 m/s`, `att_rate = 45,6 °/s` (pha hạ cánh cuối `30,6 °/s`), `yaw_rate = 8,5 °/s` (pha cuối `3,6 °/s`); kiểm tra mở rộng 256 episode: thành công **97,3%**, va chạm **2,3%**. Đường cơ sở (128 ep): script viết tay `72,7%` (va chạm `24,2%`), ngẫu nhiên `0%` (va chạm `95,3%`).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số, `lidar3d` mã hoá proximity phi tuyến `lidar_prox_scale = 3,5`). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).

---

`survey_land_stage100.pt`: chính sách bay xa, khảo sát **trong tầng rừng (`8–14 m`, trần `14 m`)** tìm bãi đáp rồi hạ cánh theo đúng độ cao & cơ chế né cây `v0.4.2` (`experiments/train_survey.py`, **DAgger 60 phút theo `policies.survey_pilot` → PPO 240 phút chọn mốc `ppo_050`**, `Guidance` bộ nhớ 100 frame lidar + `DualActorCritic` 256×256 + `obs_norm_l`, hạt giống 0 trên `RTX 3050 6GB`, `uavsim 0.5.2`).
Đánh giá trên thế giới đánh giá cố định (`EVAL_WORLD_SEED = 777000`, **256 episode**, chính sách tất định):
- **Thành công**: **94,14%**, **va chạm**: **0,78%** (`0,78%` thân cây, `0,00%` tán cây), **chạm đất lỗi**: **0,00%**, **hết giờ**: `5,08%`, thấy bãi sau `68,9 s`, hoàn thành `76,8 s`, độ phủ cuối `59,9%`, sai số tâm `0,23 m`, vận tốc chạm `vh = 0,17 m/s`, `vz = 1,04 m/s`, **`term_action_rate = 0,040`**, **`term_att_rate = 9,49 °/s`**, `term_yaw_rate = 8,46 °/s` (vượt cả teacher `survey_pilot` `86,72%` thành công / `1,56%` va chạm / `11,72%` hết giờ).
Quan sát: 14 khoá của `UAVSurveyLand-v0` được `Encoder(ego_survey=True)` mã hoá thành **319** đặc trưng (`lidar_prox_scale = 3,5`, `dual_survey=True`, chuyển pha theo `obs["pad_known"]`).
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp).load("models/survey_land_stage100.pt")`.
