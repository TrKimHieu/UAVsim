# MULTI-UAV x WILDFIRE: UAV hạ cánh xuống bãi đáp trong rừng

Giả lập một UAV **xuất hiện ở vị trí ngẫu nhiên** trong rừng đồi núi (sinh mới mỗi episode) và phải **hạ cánh thành công xuống bãi đáp**. Sim chạy theo lô trên PyTorch (CPU/GPU), có giao diện chuẩn **Gymnasium / PettingZoo**, trình huấn luyện **PPO** viết sẵn và quy trình huấn luyện, đánh giá, dựng GIF, viết báo cáo bằng một lệnh.

| Hạ cánh thành công (chính sách học được) |
|---|
| ![](docs/media/land.gif) |

*GIF là một episode thành công, chọn từ nhiều episode: không đại diện cho tỉ lệ thành công. Bản đồ nhìn từ trên; bãi đáp là đĩa vàng chữ H; vùng trắng và xanh là nơi hai camera trước và nhìn xuống thật sự thấy.*

## Kết quả tham chiếu

Một lần huấn luyện (1 hạt giống, 40 phút trên Kaggle T4, ≈ 4,7 triệu bước), đánh giá 128 episode trên thế giới đánh giá cố định, chính sách tất định:

| | Thành công | Va chạm |
|---|---|---|
| **PPO (checkpoint [`models/land_stage100.pt`](models/land_stage100.pt))** | **89,1%** | 7,0% |
| Script viết tay (`scripted_lander`) | 77,3% | 19,5% |
| Ngẫu nhiên | 0% | 82,8% |

Một hạt giống: chênh dưới ~7 điểm là nhiễu. Hằng số vật lý và cảm biến là giá trị điển hình, **chưa hiệu chỉnh trên máy thật**. Báo cáo đầy đủ: [`reports/task2_land/report.md`](reports/task2_land/report.md).

## Bắt đầu

**Huấn luyện trên Kaggle (khuyến nghị):** làm theo [docs/KAGGLE.md](docs/KAGGLE.md), hoặc mở [notebooks/kaggle_land.ipynb](notebooks/kaggle_land.ipynb) trong Kaggle, bật GPU + Internet rồi chạy từng ô. Tóm tắt:

```python
!git clone --depth 1 https://github.com/TrKimHieu/UAVsim.git
%cd UAVsim
!pip install -q -e ".[gym,viz]"
!python experiments/run.py --minutes 40 --envs 256 --device cuda --seed 0 --out /kaggle/working/exp/land_s0
```

**Trên máy (CPU, vài phút, để thử luồng chạy):**

```powershell
pip install -e ".[gym,viz,dev]"            # Python >= 3.10; bản đã thử: requirements-lock.txt
python -m pytest tests -q                  # kiểm chứng (vài phút)
python experiments/run.py --minutes 5 --envs 32 --device cpu --out outputs/try
```

**Học từng bước:** [notebooks/tutorial.ipynb](notebooks/tutorial.ipynb): xem môi trường, đo đường cơ sở, nạp checkpoint kèm theo, xem một episode thành công, tự huấn luyện.

## Bài toán

Chi tiết ở [docs/TASK.md](docs/TASK.md). Tóm tắt: bãi đáp phẳng, thoáng, cách UAV 8–25 m và **luôn nhìn thấy lúc xuất phát**; UAV cao 8–14 m. Thành công = chạm đất cách tâm bãi **< 2 m**, tốc độ ngang **< 1,2 m/s**, thẳng đứng **< 2 m/s**. Chạm sai chỗ, quá nhanh hoặc va cây là thất bại; hạn 40 s.

## Dùng như một env chuẩn

```python
import gymnasium as gym, uavsim
from dataclasses import replace
from uavsim.gym_api import UAVGymEnv
from uavsim.mission import LandTask

cfg = uavsim.Cfg(size=200.0, collision="slide")                       # đất là vật rắn: UAV đáp được
env = UAVGymEnv(cfg, task=LandTask(), sensors=("pad",), altitude_control=True, crash_on_ground=False)
obs, info = env.reset(seed=0)                                          # cùng seed: cùng thế giới, bãi đáp, điểm xuất phát
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Env gốc dạng torch theo lô (nhanh nhất): `uavsim.UAVEnv(cfg, LandTask(), sensors=("pad",), altitude_control=True, crash_on_ground=False)`; cấu hình đầy đủ dùng trong huấn luyện nằm ở `experiments/missions.py` (`build("land", device, envs, seed)`).
`reset(seed=s)` tất định, và cảm biến hay render không đổi quỹ đạo (có test).

## Cấu trúc

```
uavsim/mission.py    LandTask: bãi đáp, vị trí xuất phát, thưởng, điều kiện thành công
uavsim/sim.py        dynamics UAV + gió + va chạm 3D, theo lô (E env x D UAV)
uavsim/world.py, terrain.py   địa hình + rừng (thân trụ, tán ellipsoid)
uavsim/sensors.py, rays.py    cảm biến bãi đáp, lidar, camera tổng hợp, IMU, GNSS... (chỉ bãi đáp + proprio dùng để hạ cánh)
uavsim/env.py, gym_api.py     UAVEnv (batch torch) và adapter Gymnasium / PettingZoo
uavsim/rl/ppo.py     PPO
uavsim/policies.py   random_actions, scripted_lander (đường cơ sở)
uavsim/viz.py        render nhìn từ trên + camera -> RGB / GIF
experiments/         run.py (huấn luyện + đánh giá + GIF + báo cáo), showcase.py, missions.py (cấu hình + giao thức đánh giá)
models/, reports/    checkpoint và báo cáo mẫu
tests/               kiểm chứng với nghiệm giải tích (vật lý) và bộ kiểm chuẩn Gymnasium/PettingZoo
```

## Giới hạn

- Kết quả hiện có ở mức huấn luyện thử: một hạt giống, 40 phút. Muốn có sai số hãy chạy nhiều hạt giống ([docs/KAGGLE.md](docs/KAGGLE.md), mục 4).
- Vật lý đơn giản: yaw đổi tức thời theo lệnh, không có động lực rotor, ground effect; Euler tường minh (sai số vài % ở dt = 20 ms).
- Cảm biến bãi đáp là bộ phát hiện lý tưởng hoá, không xử lý ảnh; rừng là thân trụ + tán ellipsoid.
- Chưa so với nhật ký bay thật: `uavsim/calibrate.py` đã kiểm chứng trên dữ liệu do chính sim sinh, repo chưa có dữ liệu máy thật.

Giấy phép: MIT ([LICENSE](LICENSE)).
