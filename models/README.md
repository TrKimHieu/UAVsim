# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO + CAPS, MLP 256x256, hạt giống 0, 3,82 triệu bước, 50,2 phút trên Colab Tesla T4, uavsim 0.4.2).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **96,9%**, va chạm **3,1%** (`3,1%` thân cây, `0,0%` tán cây), chạm đất lỗi `0,0%`, hết giờ `0,0%`, sai số tâm `0,25 m`, vận tốc chạm đất `vh = 0,25 m/s`, `vz = 1,27 m/s`, `att_rate = 45,6 °/s` (pha hạ cánh cuối `30,6 °/s`), `yaw_rate = 8,5 °/s` (pha cuối `3,6 °/s`); kiểm tra mở rộng 256 episode: thành công **97,3%**, va chạm **2,3%**. Đường cơ sở (128 ep): script viết tay `72,7%` (va chạm `24,2%`), ngẫu nhiên `0%` (va chạm `95,3%`).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số, `lidar3d` mã hoá proximity phi tuyến `lidar_prox_scale = 3,5`). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).

---

`survey_land_stage100.pt`: chính sách bay xa, khảo sát **trong tầng rừng (xuất phát `8–14 m`, trần `14 m`), bay thuận mũi, không xoay vòng vòng**, tìm bãi đáp rồi hạ cánh theo đúng cơ chế né cây `v0.4.2` (`experiments/train_survey.py`, **DAgger 30 phút theo `policies.survey_pilot` → PPO 100 phút chọn mốc `ppo_075`**, `Guidance` bộ nhớ 100 frame lidar + `DualActorCritic` 256×256 + `obs_norm_l`, hạt giống 0 trên Colab `Tesla T4`, `uavsim 0.5.3`).
Đánh giá trên thế giới đánh giá cố định (`EVAL_WORLD_SEED = 777000`, **256 episode**, chính sách tất định):
- **Thành công**: **90,23%**, **va chạm**: **1,17%** (`0,78%` thân cây, `0,39%` tán cây), **chạm đất lỗi**: **0,00%**, **hết giờ**: `8,59%`, thấy bãi sau `70,5 s`, hoàn thành `79,3 s`, độ phủ cuối `56,7%`, sai số tâm `0,22 m`, vận tốc chạm `vh = 0,19 m/s`, `vz = 0,97 m/s` (teacher `survey_pilot`: `85,55%` thành công / `1,95%` va chạm / `12,50%` hết giờ).
- **Kiểu bay**: **`mean_yaw_rate = 13,0 °/s`** (bản `0.5.2` xoay liên tục `39,7 °/s`), `term_yaw_rate = 2,51 °/s`, **`term_att_rate = 8,47 °/s`**, `term_action_rate = 0,030`, `mean_tilt = 12,6°`; **độ thuận mũi `98,6%`** số bước hành trình có `cos(mũi, vận tốc) > 0,7` (bay lùi `0,13%`); độ cao trung bình `5,0 m`, thời gian trên `14 m`: `0,01%`.
Quan sát: 14 khoá của `UAVSurveyLand-v0` được `Encoder(ego_survey=True)` mã hoá thành **319** đặc trưng (`lidar_prox_scale = 3,5`, `dual_survey=True`, chuyển pha theo `obs["pad_known"]`).
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp).load("models/survey_land_stage100.pt")`.
