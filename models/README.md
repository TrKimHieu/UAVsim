# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO, MLP 256x256, hạt giống 0, 3,87 triệu bước, 50,2 phút trên Colab Tesla T4, uavsim 0.4.1).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **91,4%**, va chạm **7,0%**, hết giờ 0,0%, sai số tâm trung bình 0,34 m, `att_rate` 42,2 °/s, `yaw_rate` 11,4 °/s; script viết tay 71,1% (va chạm 26,6%), ngẫu nhiên 0% (va chạm 88,3%).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).
