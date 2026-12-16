# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO, MLP 256x256, hạt giống 0, 3,47 triệu bước, 50,1 phút trên Colab Tesla T4, uavsim 0.4.0).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **94,5%**, va chạm **4,7%**, hết giờ 0,8%, sai số tâm trung bình 0,2 m; script viết tay 81,2% (va chạm 14,8%), ngẫu nhiên 0% (va chạm 85,2%).
Quan sát: `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (70 số). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).
