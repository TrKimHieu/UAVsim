# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO + CAPS, MLP 256x256, hạt giống 0, 3,82 triệu bước, 50,2 phút trên Colab Tesla T4, uavsim 0.4.2).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **96,9%**, va chạm **3,1%** (`3,1%` thân cây, `0,0%` tán cây), chạm đất lỗi `0,0%`, hết giờ `0,0%`, sai số tâm `0,25 m`, vận tốc chạm đất `vh = 0,25 m/s`, `vz = 1,27 m/s`, `att_rate = 45,6 °/s` (pha hạ cánh cuối `30,6 °/s`), `yaw_rate = 8,5 °/s` (pha cuối `3,6 °/s`); kiểm tra mở rộng 256 episode: thành công **97,3%**, va chạm **2,3%**. Đường cơ sở (128 ep): script viết tay `72,7%` (va chạm `24,2%`), ngẫu nhiên `0%` (va chạm `95,3%`).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số, `lidar3d` mã hoá proximity phi tuyến `lidar_prox_scale = 3,5`). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).

---

`survey_land_stage100.pt`: chính sách bay xa, khảo sát tìm bãi đáp rồi hạ cánh (`experiments/run.py --task survey_land`, môi trường nguyên bản `v0.5.0`, BC warm-start từ `scripted_survey_lander` → 6 vòng `critic_warmup` → PPO + CAPS + `DualActorCritic` 256×256 + `obs_norm_l` tách pha + `Encoder(ego_survey=True)`, hạt giống 0, 8,85 triệu bước, 95,0 phút gồm 5 phút BC + 90 phút PPO trên Colab Tesla T4, uavsim 0.5.1).
Đánh giá trên thế giới đánh giá cố định (`EVAL_WORLD_SEED = 777000`, chính sách tất định):
- **128 episode**: thành công **89,1%** (114/128), va chạm **5,5%** (`0,8%` thân cây, `4,7%` tán cây), chạm đất lỗi **0,0%** (0/128), hết giờ `5,5%`, thấy bãi sau `46,7 s`, hoàn thành `56,8 s`, độ phủ cuối `52,5%`, sai số tâm `0,22 m`, vận tốc chạm `vh = 0,16 m/s`, `vz = 1,13 m/s`, `term_action_rate = 0,046`, `att_rate = 20,4 °/s` (pha cuối **10,0 °/s**), `yaw_rate = 8,9 °/s` (pha cuối **1,7 °/s**), `tilt = 13,6°`. Đường cơ sở (128 ep): `scripted_survey_lander` `67,2%` (va chạm `23,4%`, hết giờ `9,4%`, hoàn thành `102,0 s`), ngẫu nhiên `0,0%` (va chạm `50,0%`).
- **Kiểm tra mở rộng 256 episode**: thành công **89,5%** (229/256), va chạm **5,1%** (**`0,0%` thân cây**, `5,1%` tán cây), chạm đất lỗi **0,0%** (0/256), hết giờ `5,5%`, thấy bãi sau `50,4 s`, hoàn thành `62,0 s`, độ phủ cuối `54,0%`, sai số tâm `0,20 m`, `vh = 0,15 m/s`, `vz = 1,12 m/s`, `term_action_rate = 0,045`, `att_rate = 20,4 °/s` (pha cuối **9,5 °/s**), `yaw_rate = 9,0 °/s` (pha cuối **1,7 °/s**).
Quan sát: 10 khoá của `UAVSurveyLand-v0` được `Encoder(ego_survey=True)` mã hoá thành 213 đặc trưng tự tâm hệ thân (`dual_survey=True`: nhánh khảo sát 200 chiều, nhánh hạ cánh 116 chiều, chuẩn hóa riêng `obs_norm`/`obs_norm_l`, chuyển pha theo `obs["pad_known"]`).
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp).load("models/survey_land_stage100.pt")`.
