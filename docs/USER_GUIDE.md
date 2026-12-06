# Hướng dẫn sử dụng uavsim 0.2.1

Dành cho người nhận gói: cài đặt, chạy, huấn luyện, đọc kết quả, chạy trên Kaggle/Colab, viết tác vụ riêng. Bài toán và giao thức đánh giá nằm ở `docs/SPEC.md`;
các lệnh chạy nhanh và demo nằm ở `README.md`; một bài làm theo từng bước (hạ cánh, có checkpoint kèm theo) nằm ở `notebooks/tutorial.ipynb`.

## 1. Gói gồm gì
```
uavsim/            mô phỏng (config, world, terrain, sim, sensors, rays, task, mission, env, gym_api, viz, policies, rl/ppo.py)
experiments/       quy trình huấn luyện/đánh giá: missions.py (các tác vụ), run.py, showcase.py, aggregate.py, ablate_msg.py,
                   bc_diag.py, plot_sweep.py, make_notebooks.py, make_sweep.py
notebooks/kaggle/  notebook đã dùng để huấn luyện trên Kaggle (đã gỡ tên tài khoản; xem mục 7)
docs/media/        GIF demo
models/            checkpoint mẫu (hạ cánh, 89% trên 128 episode)
notebooks/tutorial.ipynb   bài làm theo từng bước
tests/             85 test: vật lý với nghiệm giải tích, cảm biến, tác vụ, API Gymnasium/PettingZoo
docs/              SPEC.md (đặc tả), USER_GUIDE.md (file này), ASSETS.md
reports/search_sweep/   kết quả mẫu: nhiều hạt giống, thang giao tiếp, cắt tin nhắn, chẩn đoán bắt chước
scripts/           tiện ích (demo, benchmark tốc độ, make_bundle.py dựng gói)
```
`isaac/` và `blender/` chỉ cần khi xuất cảnh 3D (USD, Blender); không cần để huấn luyện.

## 2. Cài đặt
```
pip install -e ".[gym,viz,dev]"      # Python >= 3.10. Thêm extra [usd] để chạy test xuất USD
python -m pytest tests -q            # ~4 phút trên CPU; mong đợi: không có test lỗi (2 test USD được bỏ qua nếu thiếu usd-core)
```
- Phiên bản đã dùng để huấn luyện: `requirements-lock.txt`. Bản mới hơn của torch vẫn chạy (đã thử torch 2.15 trên máy sạch).
- **GPU**: cài torch có CUDA rồi đặt `--device cuda`. Mô phỏng chủ yếu bị giới hạn bởi số lệnh gửi lên GPU, nên tăng số env song song (`--envs 256`) gần như không tốn thêm thời gian mỗi bước.
- **Windows**: nếu pip báo lỗi đường dẫn dài, đặt dự án ở thư mục ngắn (ví dụ `C:\uav`).

## 3. Các khái niệm cần nhớ
- **Hai lớp API.** `uavsim.UAVEnv` là env gốc dạng torch, chạy theo lô (E env × D UAV), nhanh nhất. `uavsim.gym_api` là bộ chuyển mỏng sang Gymnasium (`UAVGymEnv`, `UAVVectorEnv`, `gym.make("UAVForest-v0")`) và PettingZoo (`UAVParallelEnv`). Cả hai qua `check_env` và `parallel_api_test`.
- **Tác vụ (Task).** Mô phỏng, cảm biến và va chạm không biết gì về nhiệm vụ; `Task` thêm mục tiêu, quan sát phụ, phần thưởng và điều kiện kết thúc. Các tác vụ có sẵn nằm ở `uavsim/task.py` (điểm đích) và `uavsim/mission.py` (hạ cánh, khảo sát, đuổi bắt, nhiều UAV).
- **Quan sát** là dict `khoá → (E, D, ...)`; khoá và giới hạn nằm ở `env.obs_spec()`. **Hành động** (E, D, 3) = tiến, trái, tốc độ yaw trong [-1, 1] (thêm một kênh leo cao nếu `altitude_control=True`, thêm các kênh tin nhắn nếu tác vụ có `msg_dim`).
- **Kết thúc.** `terminated` = tác vụ xong hoặc va chạm; `truncated` = hết giờ. UAV đã kết thúc thì đứng yên và nhận thưởng 0 cho tới khi env reset.
- **Hạt giống.** `reset(seed=s)` tất định. Cảm biến và render dùng luồng ngẫu nhiên riêng nên không đổi quỹ đạo.

## 4. Huấn luyện một tác vụ
```
python experiments/run.py --task find --minutes 40 --envs 256 --device cuda --seed 0 --out outputs/find_s0
```
| tham số | ý nghĩa |
|---|---|
| `--task` | `pointgoal`, `land`, `find`, `pursuit`, `team` (liên lạc trong tầm 60 m), `team_none`, `team_oracle`, `team_learned` |
| `--minutes` / `--iters` | ngân sách huấn luyện theo thời gian hoặc số lần cập nhật |
| `--envs` | số env song song (mặc định 128 trên GPU, 32 trên CPU) |
| `--seed` | hạt giống huấn luyện; thế giới đánh giá thì cố định (`EVAL_WORLD_SEED`), không đổi theo hạt giống |
| `--eval-envs`, `--eval-batches` | số env và số lượt khi đánh giá (mặc định 64 × 2 = 128 episode mỗi dòng) |
| `--gif-seconds`, `--px` | độ dài và kích thước GIF các giai đoạn |
| `--lr`, `--horizon` | tốc độ học, độ dài rollout (mặc định 3e-4, 64) |

Thư mục kết quả: `config.json` (cấu hình, phiên bản torch, GPU), `train_log.csv` (mỗi lần cập nhật một dòng), `curves.png`, `eval.json` (so với các đường cơ sở),
`checkpoints/stage_{000,025,050,100}.pt`, `gifs/stage_*.gif` (các giai đoạn huấn luyện), `report.md` (báo cáo tiếng Việt có mã nguồn của tác vụ).

Tốc độ tham khảo (RTX 4050 Laptop): khảo sát 1 UAV ~1.9k bước/giây ở 256 env; hạ cánh ~0.5k; đuổi bắt ~28k. CPU: ~0.6k bước/giây (khảo sát, 16 env).
Sinh thế giới tốn ~0,25 giây mỗi thế giới nên số env lớn có thời gian dựng ban đầu (256 env ≈ 1 phút).

## 5. Đọc và so sánh kết quả
- **Một lần chạy không đủ.** Hai lần cùng cấu hình lệch nhau tới 13 điểm phần trăm (xem `reports/README.md`). Dùng ít nhất 5 hạt giống và báo trung bình ± khoảng tin cậy 95% theo hạt giống:
  ```
  python experiments/aggregate.py "outputs/find_s*" --out outputs/find_summary.md
  ```
  Các dòng viết tay (quét luống, lang thang) không phụ thuộc hạt giống; bảng đánh dấu † và dùng khoảng Wilson theo số episode.
- **Học giao tiếp có thật không?** Với `team_learned`, cắt hoặc xáo trộn tin nhắn rồi so: `python experiments/ablate_msg.py <stage_100.pt các hạt giống> --out ablation.md`. Trong kết quả mẫu, cắt tin nhắn chỉ làm tụt ~3,5 điểm và khoảng tin cậy chồng nhau (chưa có bằng chứng kênh được dùng).
- **Vì sao chính sách kém quét luống?** `experiments/bc_diag.py` cho mạng bắt chước chuyên gia quét luống (DAgger) có và không có hướng mũi, để tách lỗi quan sát khỏi lỗi tối ưu.
- Biểu đồ so sánh các bậc giao tiếp: `python experiments/plot_sweep.py reports/search_sweep`.

## 6. Xem và quay lại các episode
```
python experiments/showcase.py --task land --ckpt outputs/land/checkpoints/stage_100.pt --out outputs/showcase --n 2
```
Chạy từng hạt giống đánh giá, chỉ giữ các episode **thành công** rồi dựng lại có vẽ. Cách đọc hình: bãi đáp là đĩa vàng viền trắng chữ H trên nền đất; vùng trắng/xanh trên bản đồ là nơi
camera trước/camera nhìn xuống **thật sự** nhìn thấy (tính từ từng tia, cây che sẽ khoét lỗ); hai cửa sổ ở góc dưới là hai camera. GIF được chọn vì thành công, không đại diện cho tỉ lệ thành công.

## 7. Chạy trên Kaggle (hoặc Colab)
1. Tạo dataset riêng tư gồm các thư mục `uavsim/`, `experiments/`, `scripts/` (thêm `tests/`, `isaac/` nếu muốn), tên `uavsim-src`, kèm `dataset-metadata.json`; đăng bằng `kaggle datasets create -p <thư mục> --dir-mode zip`.
2. Sinh notebook với tài khoản của bạn (đừng đưa token vào mã):
   ```
   set KAGGLE_USERNAME=<tên-tài-khoản>        # PowerShell: $env:KAGGLE_USERNAME="<tên>"
   python experiments/make_notebooks.py        # 5 tác vụ -> notebooks/
   python experiments/make_sweep.py --owner <tên> --tasks find,team --seeds 0,1,2 --out notebooks_sweep   # nhiều hạt giống
   kaggle kernels push -p notebooks_sweep/find_s0
   ```
3. Mẫu đã dùng nằm ở `notebooks/kaggle/` (chỗ tên tài khoản là `your-kaggle-username`; sửa `id` và `dataset_sources` trong `kernel-metadata.json` thành tài khoản của bạn). Không muốn tạo dataset: dùng cách `git clone` trong `README.md`.
- Mỗi notebook cài thư viện, chép dataset, chạy `experiments/run.py` rồi hiển thị đường cong, bảng, GIF và báo cáo; kết quả nằm trong `/kaggle/working/exp/<tác vụ>`.
- **Giới hạn đã gặp:** mỗi tài khoản chỉ chạy được 2 phiên GPU cùng lúc (đẩy thêm sẽ báo "Maximum batch GPU session count"); hàng đợi GPU có khi chờ hơn 1 giờ; tải kết quả về đôi khi lỗi mạng, chạy lại lệnh `kaggle kernels output ... -o`. Một phiên khảo sát 3 UAV mất ~45 phút.

## 7b. Dùng tài khoản của người khác
Chỉ dùng token API của tài khoản khi chủ tài khoản đồng ý, đặt qua biến môi trường `KAGGLE_API_TOKEN` (không ghi vào mã hoặc gói), và xoá dataset/notebook sau khi xong.

## 8. Viết tác vụ riêng
```python
import torch
from uavsim import Cfg, UAVEnv, Task
from uavsim.task import _spec

class ReachHeight(Task):
    """Thưởng khi bay cao hơn 20 m so với mặt đất."""
    def obs_spec(self):  return {"agl": _spec((1,), -1.0, 5.0)}
    def observe(self):   return {"agl": ((self.env.sim.pos[..., 2:3] - self.env.sim.world.ground(*self.env.sim.pos[..., :2].unbind(-1))[0][..., None]) / 20.0)}
    def reward(self):    return self.observe()["agl"][..., 0]
env = UAVEnv(Cfg(n_env=4, n_uav=1, size=100.0, res=1.0, seed=0, device="cpu"), ReachHeight(), sensors=(), episode_s=10.0)
obs, _ = env.reset(seed=0); obs, r, term, trunc, info = env.step(torch.zeros(4, 1, 3))
```
Thứ tự gọi mỗi bước điều khiển: `message` (nếu `msg_dim > 0`) → `update(collided, live)` → `reward()` → `terminated()`. Mọi thứ theo lô (E, D). Muốn dùng PPO có sẵn: `PPO(env, {"agent": [0]}, keys, scale=...)` (xem `experiments/missions.py`).
Khi đổi quan sát, kiểm lại `check_env`/`parallel_api_test` bằng `python -m pytest tests/test_gym_api.py -q`.

## 9. Gỡ lỗi thường gặp
| triệu chứng | cách xử lý |
|---|---|
| `ModuleNotFoundError: pxr` khi chạy test | cài `.[usd]` hoặc bỏ qua: hai file test USD tự bỏ qua khi thiếu |
| nạp checkpoint báo sai kích thước | checkpoint cũ có quan sát khác (ví dụ trước khi có `heading`); huấn luyện lại hoặc đặt `FindCfg(heading=False)` |
| `could not place the UAV in view of a pad` / `no flat clearing found` | rừng quá rậm cho tác vụ hạ cánh; giảm `density_mean` |
| chạy `lawnmower` hai env liên tiếp thấy kết quả lạ | chính sách giữ trạng thái toàn cục `policies._LAWN`; gọi `P._LAWN.clear()` giữa hai lần |
| Kaggle: `Maximum batch GPU session count of 2 reached` | đợi một phiên xong rồi đẩy tiếp |
| pip: `OSError ... long path` (Windows) | dùng thư mục ngắn |

## 10. Giới hạn (đọc trước khi trích số liệu)
Hằng số vật lý và cảm biến là giá trị điển hình, chưa hiệu chỉnh trên phần cứng thật; bộ phát hiện bãi đáp là mô hình lý tưởng hoá; kết quả mẫu chỉ có 3 hạt giống và 40 phút huấn luyện mỗi lần;
chính sách học được còn thua quét luống viết tay và chưa chứng minh được việc học giao tiếp. Chi tiết: `docs/SPEC.md` mục 9 và `reports/search_sweep/README.md`.
