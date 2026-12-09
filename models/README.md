# Checkpoint mẫu

`land_stage100.pt`: chính sách hạ cánh (`experiments/run.py --task land`, PPO, MLP 256x256, hạt giống 0, 4,7 triệu bước, 40 phút trên Kaggle T4, uavsim 0.2.0).
Đánh giá trên thế giới đánh giá cố định (128 episode, chính sách tất định): thành công **89,1%**, va chạm 7,0%; script viết tay 77,3%, ngẫu nhiên 0%.
Quan sát: `proprio`, `pad_est`, `pad_known` (11 số). Một hạt giống, một lần chạy: dùng để thử luồng chạy, không phải kết quả có sai số.
Nạp: `PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).load("models/land_stage100.pt")` (xem `notebooks/tutorial.ipynb`).
