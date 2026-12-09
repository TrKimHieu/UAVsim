# Changelog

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
