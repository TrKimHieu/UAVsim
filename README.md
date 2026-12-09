# UAV Landing (`UAVLand-v0`)

| | |
|---|---|
| **Action Space** | `Box(-1.0, 1.0, (4,), float32)` |
| **Observation Space** | `Dict` (`proprio` `(7,)`, `pad_est` `(3,)`, `pad_known` `(1,)`, `pad` `(3,)`, `pad_seen` `(1,)`, `neighbour` `(2,)`) |
| **import** | `gymnasium.make("UAVLand-v0")` (sau `import uavsim`) |

| Hạ cánh thành công (chính sách học được) |
|---|
| ![](docs/media/land.gif) |

*GIF là một episode thành công, chọn từ nhiều episode: không đại diện cho tỉ lệ thành công. Bản đồ nhìn từ trên; bãi đáp là đĩa vàng chữ H; vùng trắng và xanh là nơi hai camera trước và nhìn xuống thật sự thấy.*

## Mô tả

Một UAV (quadrotor ~1 kg, bộ điều khiển vận tốc bên trong) xuất hiện ở **vị trí ngẫu nhiên** giữa rừng đồi núi và phải **hạ cánh thành công xuống bãi đáp**. Mục tiêu của tác tử là bay tới bãi đáp, giảm độ cao, rồi chạm đất **đủ gần tâm và đủ nhẹ**, mà không đụng thân cây hay tán cây.

Mỗi episode sinh mới (khi `reset` với `world_seed` mới) hoặc dùng lại một thế giới 200 m × 200 m: địa hình gồ ghề (chênh cao 30 m), rừng thân trụ + tán elipsoid (0,05 cây/m²), gió nền theo độ cao có giật. Bãi đáp (bán kính 2 m) đặt ở chỗ **phẳng, không thân cây, không tán phía trên**, rút ngẫu nhiên từ một tập chỗ trống nên không thể học thuộc. UAV xuất phát cách bãi đáp 8–25 m, cao 8–14 m so với đất, **luôn thấy bãi đáp lúc xuất phát**; tìm bãi đáp chưa biết vị trí không thuộc bài này.

Chỗ khó: vừa né cây, vừa bù gió, vừa phải **giảm tốc đúng lúc** (vận tốc thẳng đứng < 2 m/s, ngang < 1,2 m/s khi chạm đất) trong khi bộ điều khiển vận tốc trễ ~0,25 s và độ nghiêng bị chặn ở 35°.

Sim chạy theo lô trên PyTorch (CPU/GPU), nên có thể huấn luyện hàng trăm môi trường song song. Hình học và cảm biến là mô hình đơn giản, **chưa hiệu chỉnh trên máy thật** (xem [Giới hạn](#giới-hạn)).

## Action Space

`Box(-1.0, 1.0, (4,), float32)`: lệnh vận tốc cho bộ điều khiển bên trong, quy đổi sang đơn vị thật bằng hệ số ở bảng.

| Chỉ số | Hành động | Min | Max | Quy đổi (tại \|a\| = 1) | Đơn vị |
|---|---|---|---|---|---|
| 0 | vận tốc tiến (trục x của thân máy) | -1 | 1 | 8 m/s (tốc độ ngang bị chặn theo **chuẩn** ở 8 m/s) | m/s |
| 1 | vận tốc sang trái (trục y của thân máy) | -1 | 1 | 8 m/s | m/s |
| 2 | tốc độ quay yaw | -1 | 1 | 2 rad/s | rad/s |
| 3 | tốc độ lên (+) / xuống (-) | -1 | 1 | 3 m/s | m/s |

Vận tốc ngang bám lệnh bậc nhất (hằng số thời gian 0,25 s) và gia tốc ngang bị chặn bởi góc nghiêng tối đa 35°. Một bước điều khiển = 5 bước vật lý (0,1 s, tức 10 Hz). UAV đã kết thúc episode thì treo lơ lửng, bỏ qua lệnh.

## Observation Space

`Dict`, mọi giá trị là `float32`, đã cắt vào giới hạn, **không bao giờ có NaN**.

| Khoá | Shape | Ý nghĩa | Giới hạn |
|---|---|---|---|
| `proprio` | (7,) | vận tốc trong hệ thân `vx, vy, vz` (m/s) · góc `pitch, roll` (rad) · độ cao so với đất (m) · tốc độ yaw (rad/s) | `vx, vy` ±40 · `vz` ±20 · nghiêng ±1,6 · độ cao -50…400 · yaw ±10 |
| `pad_est` | (3,) | vị trí **lần gần nhất phát hiện** bãi đáp trong hệ thân, chia 40 m; 0 nếu chưa phát hiện | ±1,5 |
| `pad_known` | (1,) | 1 nếu đã từng phát hiện bãi đáp trong episode này | 0…1 |
| `pad` | (3,) | cảm biến bãi đáp: vị trí bãi đáp **ở bước này** trong hệ thân (m); 0 khi không thấy | ±40 |
| `pad_seen` | (1,) | 1 nếu bước này cảm biến thấy bãi đáp | 0…1 |
| `neighbour` | (2,) | UAV gần nhất; luôn bằng 1 vì chỉ có một UAV | ±1 |

Cảm biến bãi đáp là bộ phát hiện **lý tưởng hoá**, không phải xử lý ảnh: nón nhìn trước-xuống (nửa góc 65°, nghiêng xuống 35°, tầm 40 m, 10 Hz), bị thân cây và tán cây che, nhiễu vị trí σ = 0,15 m mỗi trục. Ngay sau `reset`, `pad_est` còn bằng 0 và `pad_known` bằng 0 cho tới bước đầu tiên.

Bộ huấn luyện kèm theo chỉ đưa `proprio`, `pad_est`, `pad_known` (11 số) vào mạng. Lidar, camera tổng hợp, IMU, GNSS... có trong sim (`sensors=(...)`) nhưng bài này không dùng.

## Rewards

Tổng của các thành phần, tính mỗi bước điều khiển:

- **tiến gần bãi đáp:** mức giảm khoảng cách 3D tới điểm cách mặt bãi 0,3 m (dương khi lại gần, âm khi ra xa);
- **-0,01** mỗi bước (phạt thời gian);
- **phạt hạ quá nhanh:** `-0,1 × (tốc độ xuống - 2 m/s)` khi tốc độ xuống vượt 2 m/s và độ cao < 3 m;
- **+20** khi hạ cánh thành công;
- **-10** khi thất bại lúc chạm đất hoặc khi va chạm.

Khoảng cách thật chỉ dùng để định hình thưởng, không đưa vào quan sát nào ngoài `pad_est` / `pad`. Tổng thưởng của một episode thành công cỡ 20 + khoảng cách ban đầu - 0,01 × số bước.

## Starting State

Mỗi lần reset: vận tốc 0; góc nghiêng 0; hướng mũi quay về phía bãi đáp, lệch ngẫu nhiên đều ±0,8 rad. Vị trí là điểm ngẫu nhiên cách bãi đáp 8–25 m (ngang) và cao 8–14 m so với đất, thoả: không sát thân cây (> 2 m), không nằm trong tán cây, trong miền bay, và **đường thẳng tới bãi đáp không bị cây chắn**. Gió (0–4 m/s tại độ cao 10 m) và giật được rút lại mỗi episode. `reset(seed=s)` **tất định**: cùng seed cho cùng bãi đáp, vị trí xuất phát, gió, nhiễu cảm biến.

## Episode End

**Hạ cánh thành công** (kết thúc, `terminated=True`, `info["success"]=True`): UAV chạm đất (độ cao so với đất < 0,65 m) và đồng thời

- cách tâm bãi đáp **< 2 m** theo phương ngang;
- tốc độ ngang **< 1,2 m/s**;
- tốc độ thẳng đứng **< 2,0 m/s**.

**Thất bại** (`terminated=True`): chạm đất sai chỗ hoặc quá nhanh; hoặc va thân cây, tán cây (`info["collided"]=True`). Chạm đất bản thân không bị coi là va chạm: nhiệm vụ tự phân xử.

**Cắt cụt** (`truncated=True`): hết **40 s** (400 bước) mà UAV còn bay.

## Arguments

```python
import gymnasium as gym
import uavsim

env = gym.make("UAVLand-v0")                                    # mặc định: thế giới 200 m, đất rắn, cảm biến bãi đáp
env = gym.make("UAVLand-v0", render_mode="rgb_array")           # env.render() -> mảng (H, W, 3) uint8
venv = gym.make_vec("UAVLand-v0", num_envs=64, vectorization_mode="vector_entry_point")   # N env, autoreset cùng bước (info["final_obs"])
```

| Tham số | Mặc định | Mô tả |
|---|---|---|
| `cfg` | `Cfg(size=200, res=1.0, collision="slide")` | Mọi hằng số vật lý và thế giới (`uavsim/config.py`): kích thước, địa hình, mật độ cây `density_mean`, gió `wind_speed`, `gust_sigma`, giới hạn UAV `v_max`, `climb_max`, `tilt_max`... |
| `render_mode` | `None` | `"rgb_array"` (nhìn từ trên + camera onboard) hoặc `"human"` (cửa sổ matplotlib) |
| `episode_s` | 40.0 | Giới hạn thời gian mỗi episode (s) |
| `sensors` | `("pad",)` | Bộ cảm biến; thêm `"lidar2d"`, `"camera"`... để có thêm khoá quan sát |
| `altitude_control` | `True` | Hành động 4 chiều (có lên/xuống). Phải `True` cho tác vụ này |
| `crash_on_ground` | `False` | Chạm đất có tính là va chạm không. Phải `False` cho tác vụ này |

Tham số của chính nhiệm vụ nằm ở `LandCfg` ([`uavsim/mission.py`](uavsim/mission.py)): `start_dist=(8, 25)`, `start_agl=(8, 14)`, `pad_r=2.0`, `touch_agl=0.65`, `max_hspeed=1.2`, `max_vspeed=2.0`, `bonus=20`, `crash=10`, `time_penalty=0.01`. Đưa `LandCfg(...)` vào `LandTask(...)` rồi `UAVGymEnv(cfg, LandTask(...), sensors=("pad",), altitude_control=True, crash_on_ground=False)`.

`LandTask` đòi `collision="slide"` (đất là vật rắn), cảm biến `pad`, `altitude_control=True`, `crash_on_ground=False`; thiếu một trong số đó sẽ báo `ValueError` rõ ràng.
Môi trường gốc dạng torch theo lô (nhanh nhất, không chuyển sang numpy) là `uavsim.UAVEnv`; cấu hình huấn luyện đầy đủ nằm ở `experiments/missions.py` (`build("land", device, envs, seed)`). Hỗ trợ cả PettingZoo (`uavsim.gym_api.UAVParallelEnv`), nhưng tác vụ này chỉ có một UAV.

## Version History

- **v0** (uavsim 0.3.0): bản đầu của `UAVLand-v0`; repo thu về một nhiệm vụ hạ cánh. Xem [CHANGELOG.md](CHANGELOG.md).

---

## Kết quả tham chiếu

Một lần huấn luyện (1 hạt giống, 40 phút trên Kaggle T4, ≈ 4,7 triệu bước), đánh giá 128 episode trên thế giới đánh giá cố định, chính sách tất định:

| | Thành công | Va chạm |
|---|---|---|
| **PPO (checkpoint [`models/land_stage100.pt`](models/land_stage100.pt))** | **89,1%** | 7,0% |
| Script viết tay (`scripted_lander`) | 77,3% | 19,5% |
| Ngẫu nhiên | 0% | 82,8% |

Một hạt giống: chênh dưới ~7 điểm là nhiễu. Báo cáo đầy đủ: [`reports/task2_land/report.md`](reports/task2_land/report.md).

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

## Cấu trúc

```
uavsim/mission.py    LandTask: bãi đáp, vị trí xuất phát, thưởng, điều kiện thành công
uavsim/sim.py        dynamics UAV + gió + va chạm 3D, theo lô (E env x D UAV)
uavsim/world.py, terrain.py   địa hình + rừng (thân trụ, tán ellipsoid)
uavsim/sensors.py, rays.py    cảm biến bãi đáp (dùng ở đây), lidar, camera tổng hợp, IMU, GNSS...
uavsim/env.py, gym_api.py     UAVEnv (batch torch) và adapter Gymnasium / PettingZoo, đăng ký UAVLand-v0
uavsim/rl/ppo.py     PPO
uavsim/policies.py   random_actions, scripted_lander (đường cơ sở)
uavsim/viz.py        render nhìn từ trên + camera -> RGB / GIF
experiments/         run.py (huấn luyện + đánh giá + GIF + báo cáo), showcase.py, missions.py (cấu hình + giao thức đánh giá)
models/, reports/    checkpoint và báo cáo mẫu
tests/               kiểm chứng với nghiệm giải tích (vật lý) và bộ kiểm chuẩn Gymnasium/PettingZoo
```

Đánh giá luôn trên **thế giới đánh giá cố định** (`EVAL_WORLD_SEED = 777000`, khác thế giới huấn luyện), mặc định 64 env × 2 lượt = 128 episode, so với `random` (mức sàn) và `scripted_lander` (script viết tay: bay tới chỗ nhớ của bãi đáp, hạ theo dốc, giảm tốc sát đất; chứng tỏ bài giải được).

## Giới hạn

- Kết quả hiện có ở mức huấn luyện thử: một hạt giống, 40 phút. Muốn có sai số hãy chạy nhiều hạt giống ([docs/KAGGLE.md](docs/KAGGLE.md), mục 4).
- Hằng số vật lý (`k_vel`, `v_max`, kéo cản...) và cảm biến là giá trị điển hình, **chưa hiệu chỉnh trên máy thật**: `uavsim/calibrate.py` đã kiểm chứng trên dữ liệu do chính sim sinh, repo chưa có nhật ký bay thật.
- Vật lý đơn giản: yaw đổi tức thời theo lệnh, không có động lực rotor, ground effect; Euler tường minh (sai số vài % ở dt = 20 ms); chạm đất không nảy, không ma sát.
- Cảm biến bãi đáp là bộ phát hiện lý tưởng hoá; rừng là thân trụ + tán elipsoid, va chạm với tán chỉ báo cờ.

Giấy phép: MIT ([LICENSE](LICENSE)).
