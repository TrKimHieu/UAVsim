# UAVxFP: giả lập nhiều UAV trong rừng đồi núi

Sim batch (PyTorch, CPU/GPU) không gắn với nhiệm vụ nào, có giao diện **Gymnasium / PettingZoo** chuẩn, trực quan hoá, và dựng 3D
(USD / Blender) dùng **chung hình học**. Không còn lửa, belief grid, metric hay bài báo: dự án cũ đã huỷ.

```
uavsim/config.py     mọi tham số (SI): thế giới, UAV, gió
uavsim/world.py, terrain.py   địa hình + rừng (thân trụ, tán ellipsoid, loài cây)
uavsim/sim.py        dynamics UAV + gió + va chạm 3D, batch (E env x D UAV)
uavsim/sensors.py, rays.py    IMU, baro, mag, GNSS, rangefinder, flow, lidar 2D/3D, ToF, siêu âm, depth, radar, camera tổng hợp
uavsim/task.py       Task: mục tiêu, quan sát thêm, thưởng, kết thúc (NullTask, PointGoalTask, HoverTask; tự viết thêm)
uavsim/env.py        UAVEnv: Sim + cảm biến tuỳ chọn + Task, API batch nhanh (dict quan sát, terminated/truncated, auto-reset)
uavsim/gym_api.py    UAVGymEnv (gymnasium.Env), UAVVectorEnv (VectorEnv), UAVParallelEnv (PettingZoo ParallelEnv); gym.make("UAVForest-v0")
uavsim/viz.py        render top-down (+ camera onboard, lidar, quỹ đạo, mục tiêu) -> mảng RGB / GIF
uavsim/policies.py   chính sách tham chiếu (bay thẳng, né vật cản bằng lidar)
isaac/, blender/     xuất USD, giảm poly cây, render Blender
tests/               kiểm chứng với nghiệm giải tích + bộ kiểm chuẩn của Gymnasium/PettingZoo
```

## Mô tả

`uavsim` là bộ mô phỏng nhiều UAV bay trong rừng đồi núi, chạy theo lô trên PyTorch (CPU hoặc GPU), có giao diện chuẩn Gymnasium và PettingZoo, dùng để thử **học tăng cường** cho các bài toán điều hướng và tìm kiếm.
Địa hình, cây (thân trụ, tán elipsoid), gió, va chạm giải tích, và các cảm biến (lidar, camera, cảm biến bãi đáp...) dùng chung hình học với cảnh 3D.

**Bộ tác vụ chính là bãi đáp** (`experiments/missions.py`): `land` (hạ cánh xuống bãi đáp trong tầm nhìn); `find` (**khảo sát để tìm bãi đáp chưa biết vị trí**, một UAV, hai phase: khảo sát rồi bay tới); và
`team*` (nhiều UAV thả ở các nơi khác nhau cùng khảo sát, báo cho nhau, với bốn bậc giao tiếp: không / trong tầm 60 m / tin nhắn học được / hoàn hảo). Hai tác vụ phụ (`pointgoal` đi tới điểm đích, `pursuit` đuổi bắt) chỉ là ví dụ viết tác vụ. PPO viết sẵn (`uavsim/rl/ppo.py`) và quy trình huấn luyện, đánh giá, dựng GIF, báo cáo (`experiments/run.py`).

**Trạng thái: bản nghiên cứu 0.2.1, kết quả mới ở mức huấn luyện thử.** Điều đã chứng minh và chưa chứng minh (3 hạt giống, 40 phút mỗi lần, đánh giá trên thế giới cố định; chi tiết ở `reports/search_sweep/README.md`):
- Hạ cánh: chính sách học được đạt **89%** (script viết tay 77%, ngẫu nhiên 0%).
- Chính sách học được vượt xa lang thang ngẫu nhiên, ví dụ khảo sát một UAV có hướng mũi tới bãi đáp **57,8% ± 5,1%** so với **~10%**; nhưng **vẫn thua** đường quét luống viết tay (72,7%).
- Giao tiếp có giá trị đo được (3 UAV, cả đội tới bãi đáp: 6% không liên lạc → 66% liên lạc hoàn hảo), nhưng **chưa chứng minh được rằng chính sách học ra giao thức giao tiếp**: bỏ tin nhắn chỉ làm tụt ~3,5 điểm, khoảng tin cậy chồng nhau.
- Hằng số vật lý và cảm biến là giá trị điển hình, chưa hiệu chỉnh trên máy thật. Đặc tả và giới hạn đầy đủ: `docs/SPEC.md`.

## Demo

Mỗi GIF là **một episode thành công** của chính sách đã huấn luyện (chọn từ nhiều episode, nên không đại diện cho tỉ lệ thành công). Bản đồ nhìn từ trên: bãi đáp là đĩa vàng chữ H vẽ trên nền đất;
vùng trắng và xanh là nơi camera trước và camera nhìn xuống **thật sự** nhìn thấy (cây che sẽ khoét lỗ); góc dưới là hai camera trên UAV.

| Hạ cánh xuống bãi đáp (học được 89%) | Khảo sát tìm bãi đáp, một UAV | 3 UAV khảo sát chung, báo cho nhau |
|---|---|---|
| ![](docs/media/land.gif) | ![](docs/media/find.gif) | ![](docs/media/team.gif) |

Hai GIF khảo sát (một và nhiều UAV) thuộc chính sách phiên bản 0.2.0 (chưa có quan sát hướng mũi). Tự tạo GIF thành công từ checkpoint của bạn: `python experiments/showcase.py --task land --ckpt <stage_100.pt> --out outputs/showcase --n 2`.

## Huấn luyện trên Kaggle

Cần tài khoản Kaggle đã xác minh số điện thoại (để bật GPU và Internet). Kaggle chỉ cho **2 phiên GPU cùng lúc** mỗi tài khoản và có hạn mức GPU theo tuần; hàng đợi GPU đôi khi chờ hơn 1 giờ.

1. Tạo notebook mới → **Settings**: *Accelerator* = GPU (T4 là loại đã dùng), *Internet* = On.
2. Dán ba ô sau và chạy:
```python
!git clone --depth 1 https://github.com/TrKimHieu/UAVsim.git
%cd UAVsim
!pip install -q -e ".[gym,viz]"          # torch có sẵn trên Kaggle, không bị cài lại
```
```python
# ~40 phút: huấn luyện + đánh giá + GIF + báo cáo. Đổi --task: land, find, team, team_none, team_oracle, team_learned (phụ: pointgoal, pursuit)
!python experiments/run.py --task find --minutes 40 --envs 256 --device cuda --seed 0 --out /kaggle/working/exp/find_s0
```
```python
from IPython.display import Image, Markdown, display
display(Image("/kaggle/working/exp/find_s0/curves.png"))
display(Markdown(open("/kaggle/working/exp/find_s0/report.md", encoding="utf-8").read()))
```
3. Kết quả nằm trong `/kaggle/working/exp/find_s0` (`curves.png`, `eval.json`, `train_log.csv`, `checkpoints/`, `gifs/`, `report.md`); lưu bằng **Save Version → Save & Run All** rồi tải ở tab *Output*.
4. **Nhiều hạt giống** (cần để có sai số): chạy lại với `--seed 1`, `--seed 2`... rồi `python experiments/aggregate.py "outputs/find_s*"`. Để tạo sẵn một notebook cho mỗi (tác vụ, hạt giống) và đẩy lên bằng Kaggle CLI:
```
pip install kaggle
python experiments/make_sweep.py --owner <tên-tài-khoản> --tasks find --seeds 0,1,2 --out notebooks_sweep
kaggle kernels push -p notebooks_sweep/find_s0
```
   Các notebook này đọc mã từ một dataset riêng tư tên `uavsim-src` (gồm `uavsim/`, `experiments/`, `scripts/`); xem `docs/USER_GUIDE.md` mục 7 và mẫu ở `notebooks/kaggle/`. Cách `git clone` ở trên không cần dataset.

*(Đã chạy thật trên Kaggle: cách dùng dataset và các lệnh `run.py`. Cách `git clone` ở trên chỉ khác ở bước lấy mã, chưa được chạy thử trên Kaggle.)*

Ngân sách tham khảo trên T4 (256 env): khảo sát một UAV ~8,5 triệu bước trong 40 phút; ba UAV ~23 triệu bước trong 40 phút (mỗi phiên cả quy trình ~45 phút).

## Huấn luyện trên Google Colab

*(Quy trình cài đặt giống Kaggle; chưa được thử trên Colab, hãy báo lại nếu gặp lỗi.)*

1. **Runtime → Change runtime type → GPU** (T4 hoặc tốt hơn).
2. Chạy:
```python
!git clone --depth 1 https://github.com/TrKimHieu/UAVsim.git
%cd UAVsim
!pip install -q -e ".[gym,viz]"
from google.colab import drive; drive.mount("/content/drive")      # để kết quả không mất khi phiên bị ngắt
```
```python
!python experiments/run.py --task find --minutes 30 --envs 256 --device cuda --seed 0 --out /content/drive/MyDrive/uavsim/find_s0
```
- Phiên Colab miễn phí có thể bị ngắt khi nhàn rỗi hoặc sau vài giờ: đặt `--minutes` nhỏ hơn thời lượng phiên; checkpoint các mốc 25%, 50%, 100% được lưu trong `--out/checkpoints`.
- Xem GIF trong notebook: `from IPython.display import Image; Image("/content/drive/MyDrive/uavsim/find_s0/gifs/stage_100.gif")`.
- Không có GPU: dùng `--device cpu --envs 32`, chậm hơn nhiều (~0,6 nghìn bước/giây); đủ để thử luồng chạy, không đủ để huấn luyện bài khó.

Giấy phép: MIT cho mã (`LICENSE`). Tài nguyên 3D trong `assets/` (không nằm trong gói) có giấy phép riêng của từng nguồn: xem `docs/ASSETS.md`.

## Bắt đầu nhanh (huấn luyện thử)

**Làm theo từng bước:** `notebooks/tutorial.ipynb` (hạ cánh: xem môi trường, đo các chính sách tham chiếu, nạp checkpoint kèm theo `models/land_stage100.pt`, xem một episode thành công, tự huấn luyện).
Mở bằng `pip install jupyter` rồi `jupyter notebook notebooks/tutorial.ipynb`, hoặc trên Colab: https://colab.research.google.com/github/TrKimHieu/UAVsim/blob/main/notebooks/tutorial.ipynb (chưa thử trên Colab). Đã chạy hết 14 ô trên máy sạch (CPU, ~3 phút).

Lệnh dòng lệnh:

```
pip install -e ".[gym,viz,dev]"          # Python >= 3.10; bản đã thử: requirements-lock.txt
python -m pytest tests -q                # kiểm chứng (vài phút); thêm extra [usd] để chạy cả test xuất USD
python experiments/run.py --task find --minutes 5 --envs 32 --device cpu --out outputs/try   # huấn luyện + đánh giá + GIF + báo cáo
python experiments/run.py --help         # tác vụ: pointgoal, land, find, pursuit, team, team_none, team_oracle, team_learned
```
GPU: cài torch có CUDA rồi đặt `--device cuda` (nhanh hơn nhiều, nên dùng `--envs 256`). Đọc `docs/SPEC.md` (bài toán, giao thức đánh giá, giới hạn) và `reports/search_sweep/README.md` (kết quả mẫu) trước khi tin vào bất kỳ con số nào.

## Dùng như một env chuẩn

```python
import gymnasium as gym, uavsim
env = gym.make("UAVForest-v0", cfg=uavsim.Cfg(), render_mode="rgb_array",          # 1 UAV; quan sát Dict
               sensors=("lidar2d", "imu", "gnss"), altitude_control=True)           # tuỳ chọn cảm biến, lái độ cao (action 4 chiều)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
frame = env.render()                                                                # (H, W, 3) uint8

venv = gym.make_vec("UAVForest-v0", num_envs=64, vectorization_mode="vector_entry_point")   # N env, autoreset cùng bước (info["final_obs"])
from uavsim.gym_api import UAVParallelEnv                                            # PettingZoo: nhiều UAV = nhiều tác tử
penv = UAVParallelEnv(uavsim.Cfg(), n_agents=4)
```
Nhiệm vụ riêng: kế thừa `uavsim.Task` (`obs_spec/reset/observe/update/reward/terminated/markers`) rồi `UAVGymEnv(task=MyTask())`.
Env gốc dạng torch theo lô (nhanh nhất, không chuyển numpy): `uavsim.UAVEnv(cfg_with_n_env=1024, PointGoalTask())`.
Quy ước đầy đủ (quan sát, hành động, kết thúc, auto-reset, seed) ở docstring `uavsim/env.py`. Chạy được trên Kaggle/Colab (chỉ cần
`pip install -e .[gym]`; `usd-core` chỉ để xuất USD). `reset(seed=s)` tất định: cùng seed cho cùng điểm xuất phát, mục tiêu, gió, nhiễu cảm biến, và
quỹ đạo không phụ thuộc bộ cảm biến hay việc có render hay không (có test). `render_mode="human"` chỉ cố gắng mở cửa sổ matplotlib, chưa kiểm.

Trực quan: `python scripts/play.py lidar 2 outputs/play.gif 3 40` (chính sách, seed, đầu ra, số UAV, giây) ra GIF + khung đầu/cuối.
`render_mode="human"` đã mở được cửa sổ thật (matplotlib TkAgg, cập nhật tại chỗ); không có backend tương tác (Kaggle, CI) thì cảnh báo `UserWarning` và trả `None`, không im lặng.

Chuẩn hoá quan sát: `from uavsim.gym_api import NormalizeObs; env = NormalizeObs(env)` đưa mọi Box số thực về [-1, 1] theo đúng giới hạn vật lý của `obs_spec` (ảnh uint8 giữ nguyên).
Phản ứng va chạm: mặc định `Cfg(collision="flag")` chỉ báo cờ; `collision="slide"` làm thân cây, đất, UAV khác thành vật rắn (đẩy ra khỏi bề mặt, bỏ vận tốc đâm
vào, trượt dọc theo; không ma sát, không nảy; tán lá vẫn mềm, chỉ báo cờ). Đẩy thẳng đầu vào nhau là cân bằng không bền: hai UAV sẽ trượt qua nhau sau vài giây.

Hiệu chỉnh với máy thật: `uavsim/calibrate.py` khớp `k_vel`, `v_max` (bình phương tối thiểu trên nhật ký lệnh/vận tốc) và `tilt_max`, `v_top` (từ cơ động mạnh), rồi `calibrate.apply(cfg, fit)`.
Công cụ đã kiểm chứng bằng nhật ký do chính sim sinh ra với tham số biết trước (tìm lại đúng trong 2-3%, `tests/test_calibrate.py`); repo **chưa có nhật ký bay thật**,
nên các hằng trong `Cfg` vẫn là giá trị điển hình, không phải đo trên máy cụ thể nào. Chưa khớp: kéo cản/gió, động lực rotor, yaw (tức thời trong sim).

Tốc độ (`python scripts/bench_env.py cuda 100`, RTX 4050 Laptop, thế giới 100 m, 1 UAV/env, nhiệm vụ PointGoal; **bước điều khiển = 5 bước vật lý**):

| Cấu hình | UAV-bước/giây |
|---|---|
| GPU, E=1024, không cảm biến | ~7.400 (139 ms/bước) |
| GPU, E=128, lidar 2D 90 tia | ~690 |
| CPU, E=16, không cảm biến | ~1.600 |
| CPU, E=16, lidar 2D | ~440 |
| GPU, E=64, lidar2d + depth + imu + gnss | ~140 |

**Đã chạy thật trên Kaggle (notebook private, GPU Tesla T4):** Python 3.13.16, torch 2.11.0+cu130, gymnasium 1.2.0, pettingzoo 1.24.0 (phiên bản Kaggle cài sẵn, cũ hơn máy dev):
**62 test qua, 1 bỏ qua** (`api_test` AEC của PettingZoo 1.24 đòi quan sát Dict có khoá `observation`; 1.28 qua; `parallel_api_test` và `check_env` qua ở cả hai phiên bản).
Chạy trên CPU Kaggle trước đó có 58 qua + 1 lỗi chính là mục này, trước khi chuyển thành bỏ qua có điều kiện. `test_sync`/`test_species` (cần `usd-core`, cài thêm trong notebook)
chạy riêng trên CPU Kaggle: 4 qua, 2 bỏ qua (hai test dùng tài sản thật `species.json` / LOD, không có trong dataset).

Tốc độ `bench_env.py` trên T4 (thế giới 100 m, 1 UAV/env, UAV-bước/giây): E=1024 không cảm biến **10.007**; E=256 không cảm biến 3.032; E=128 lidar 2D **993**; E=64 lidar 2D 702;
E=64 lidar2d+depth+imu+gnss 192. CPU Kaggle: 1.094 (E=16, không cảm biến), 238-246 (lidar 2D), 28 (nhiều cảm biến). Sinh thế giới ~0,05 s/thế giới (E=1024: 52 s).

Tức là đủ cho thí nghiệm cỡ vài triệu bước (1e7 bước ≈ 25 phút ở E=1024 không cảm biến), **không đủ cho huấn luyện RL quy mô lớn** nếu dùng cảm biến tia. Hồ sơ cho thấy
GPU bị giới hạn bởi hàng nghìn kernel nhỏ mỗi bước (chưa dùng CUDA graph / `torch.compile`) và bắn tia tính theo từng cây. Sinh thế giới: ~0,04 s/thế giới ở 100 m
(1024 thế giới ≈ 34 s), nhiều hơn ở 200 m vì có xói mòn. Số trên chỉ đúng cho máy này.

## Huấn luyện thử 5 tác vụ (PPO, Kaggle T4)
`uavsim/mission.py` (Land, FindPad, TeamFindPad, Pursuit), `uavsim/rl/ppo.py`, `experiments/` (`run.py`, `make_notebooks.py`), `notebooks/`.
Kết quả, GIF các giai đoạn và báo cáo từng tác vụ: `reports/README.md`. Bài toán tìm bãi đáp (thang giao tiếp, nhiều hạt giống, cắt tin nhắn): `reports/search_sweep/README.md`, đặc tả `docs/SPEC.md`.

## Chạy

```powershell
python -m pytest tests -q
python scripts/eval_nav.py 200 1  # tỉ lệ thành công của các chính sách tham chiếu
python scripts/demo.py 3 species  # tạo outputs/scene.usda (cây thật), mở bằng Blender / usdview
```

Dùng Python 3.12 hệ thống (torch, pxr, scipy, gymnasium, pettingzoo). Không cần Isaac Sim hay Blender để chạy sim; chỉ để xem 3D / dựng video.

## Địa hình và rừng (`uavsim/terrain.py`)

fBm + ridged (mềm hoá nếp gấp) + domain warp -> xói mòn stream-power (D8) -> thermal (góc nghỉ) -> bản đồ phái sinh
(độ dốc, dòng chảy/ẩm, mật độ cây). Mật độ cây = phẳng × ẩm × dưới ranh giới cây × nhiễu mảng; bằng 0 trên vách dốc > 35°.
Heightmap xuất/nạp PNG 16-bit (`World.export_maps`, `Cfg(terrain_png=...)`; có `.json` đi kèm thì phục hồi đúng mét).
`python scripts/preview_maps.py` ra `outputs/maps/preview.png`. Test: `tests/test_terrain.py`.

Giới hạn đã biết: D8 để lại vệt song song trên bản đồ dòng chảy; vài bồn kín (hố) do warp; xói mòn là mô hình đơn giản,
không phải thuỷ lực đầy đủ. Noise là Perlin (gradient) + ridged multifractal Musgrave theo từng octave; value-noise bản đầu
cho dáng "mesa"/đồi tròn nên đã bỏ. Mặc định = preset B của `scripts/sweep_terrain.py`: p95 ≈ 32°.
Núi: `python scripts/sweep_terrain.py mountain` (miền 800 m, `res=2`). Đẹp nhất là G (relief 120, ridge_mix 0.8,
octaves 6, wavelength 500, warp 0.1, erosion 0.5, erosion_iters 12, erosion_pct 90): p95 41°, 15% không cây.
Relief ≥ 250 thành núi cao: dốc p95 > 60°, 60–80% không cây, UAV không bám nổi.
UAV 4 m/s với `climb_max` 3 m/s không bám nổi sườn > ~37° (`ridge_mix=0` thì bám được, xem test).

## Nhiệm vụ điểm đến + chính sách tham chiếu (`task.PointGoalTask`, `policies.py`, `scripts/eval_nav.py`)

`PointGoalTask`: mỗi UAV bay từ chỗ xuất phát đến mục tiêu riêng (40-80 m, nằm trên đất trống) mà không chạm thân, tán, đất hay UAV khác.
Quan sát (mặc định lidar 2D 90 tia) + mục tiêu trong hệ thân + vận tốc/tư thế + UAV gần nhất; thưởng = tiến gần mục tiêu + thưởng đến đích − phạt va chạm − phạt thời gian.
UAV xong (đến / va chạm) thì treo lơ lửng; env tự reset khi cả nhóm xong hoặc hết giờ (`Sim.reset(mask)` reset riêng từng env).
`blind_goal` bay thẳng vào mục tiêu; `lidar_goal_seeker` là bộ né phản ứng kiểu VFH (không nhớ, không bản đồ).

Đo (`python scripts/eval_nav.py 200 1`, đồi 200 m, mật độ 0,05 cây/m², ~200 lượt UAV mỗi chính sách, 4,8 m/s):

| Chính sách | Thành công | Va chạm | Hết giờ |
|---|---|---|---|
| bay thẳng (mù) | 13,4% | 86,6% (175 thân, 2 tán) | 0% |
| lidar | 82,5% | 17,5% (33 thân, 3 tán) | 0% |

Khảo sát trước đó (bản env cũ, cùng nhiệm vụ): chạy 2,4 m/s thì lidar đạt 95,0% / va chạm 4,5%; tăng số tia 90/180/360 không giảm va chạm
(12,5% / 15,5% / 17,0%). Nên va chạm do động lực học (độ trễ 0,25 s, tilt tối đa) + bộ né, không do độ phân giải lidar.
Cỡ mẫu nhỏ (~200 lượt, 1 seed): chênh dưới ~5 điểm là nhiễu. UAV không thấy nhau qua lidar, chỉ biết UAV gần nhất qua quan sát.

## Cây đẹp ↔ proxy (`isaac/fit_species.py`, `assets/species.json`)

Sim va chạm và cảm biến chỉ thấy **proxy** (trụ + ellipsoid); bản render đẹp dùng mesh thật. Để hai bên khớp:
`python isaac/fit_species.py fir_tree_01 tree_small_02` đo hull **bảo thủ** của từng mesh (trục thân, `trunk_r`, `crown_base` được *tìm* bằng
cách tối thiểu thể tích ellipsoid sao cho ≤ 0,5% đỉnh nằm ngoài, `crown_r`), ghi `contain` (≥ 0,99, kiểm trực tiếp) và `fill` (phần voxel
của hull có lá; hull có fill < 0,15 bị **loại**). `Cfg(species_file=...)` làm sim sinh cây = hull đã đo × tỉ lệ đều; `build_usd.py` đặt đúng
mesh `assets/usd/<loài>.usd` lên đúng vị trí và tỉ lệ đó, proxy giữ lại làm hình `guide` (không render). `python scripts/demo.py 3 species`.
Test: `tests/test_species.py` (fit tìm lại cây tổng hợp biết trước; world = hull × tỉ lệ; USD đặt đúng; `species.json` không cũ so với mesh).

Hiện có: `fir_tree_01__0` (18,9 m), `fir_tree_01__2` (14,5 m), `tree_small_02` (4,6 m). Đã loại: `fir_tree_01__1` (fill 0,06, hull gấp ~16 lần lá);
`jacaranda_tree` không đưa vào bảng (cây tán rộng mọc đơn: hull bán kính 13,6 m từ độ cao 1,6 m, fill 0,16, che kín cả rừng).
**Giới hạn:** hull là pessimistic (UAV "đụng tán" ở chỗ lá thưa/cành chưa tới); mesh gốc rất nặng (fir 7,9 triệu poly) nên video cần LOD/giảm poly trước khi
nhân bản hàng trăm cây; chỉ 3 loài, toàn linh sam + 1 cây nhỏ, chưa có lá rộng cao; hull đẳng hướng quanh trục nên tán lệch bị bao thừa.

## Blender (video đẹp). Đã thử với Blender 5.3 tại `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`

```powershell
blender -b --python blender/make_lod.py -- 250000      # species.json -> assets/usd_lod/<loài>.usd (Collapse decimate, trục gốc về 0, kèm .json)
python scripts/demo.py 3 species                       # outputs/scene.usda (build_usd ưu tiên usd_lod, fallback usd)
blender -b --python blender/render_frame.py -- 200 0 outputs/render/frame.png 32 1280 -2.0   # frame uav exposure...
```
Giảm poly: cây linh sam 4,2 triệu -> 250 nghìn tam giác; sau giảm, mesh vẫn nằm trong hull như trước (contain 0,995, `tests/test_species.py`).
Blender import PointInstancer thành point cloud + Geometry Nodes tự dựng (instance thật); animation UAV đi theo time sample.
Đường dẫn tương đối của Blender tính từ gốc ổ đĩa, nên `render_frame.py` tự nối vào gốc project.
Khung hình thử (1280 px, 32 mẫu, OptiX trên RTX 4050): ~6 giây. **Chưa có:** texture/splatmap mặt đất (đang là một màu), sương mù thể tích,
camera chuyển động, mô hình UAV đẹp, video (chuỗi khung hình + mã hoá).

## Cảm biến (`uavsim/sensors.py`, `uavsim/rays.py`)

```python
sim = Sim(cfg); sens = Sensors(sim)        # names=... để chọn bộ con
out = sens.update()                        # gọi sau mỗi sim.step; mỗi cảm biến tự làm mới theo Hz, giữa các lần thì giữ mẫu cũ
```

IMU (gia tốc kế + con quay), khí áp, từ kế, GNSS (suy giảm và mất fix dưới tán, bị đồi che), rangefinder hướng xuống, optical flow,
lidar 2D, lidar 3D, ToF 8×8, siêu âm, depth camera, **radar** (mỗi tia báo echo mạnh nhất trong {đất, thân, tán} theo phương trình radar
R⁻⁴ và RCS từng lớp; vận tốc tiếp cận v·d; lượng tử hoá cự ly và tốc độ) và **camera tổng hợp** (RGB, nhiệt, phân vùng từ cùng một lần bắn tia;
Lambert + sương mù, không có bóng đổ, tán lá "đặc" với camera). Ngoài ra `<tên>_kind` (0 trống, 1 đất, 2 thân, 3 tán) cho các cảm biến tia.
`python scripts/preview_camera.py` xuất `outputs/maps/camera.png`. **Camera tổng hợp là camera gỡ lỗi / dữ liệu thô, không phải ảnh thật:**
ảnh đẹp cho video dựng bằng Blender từ trạng thái sim (chưa làm, Blender chưa cài). Tham số radar hoàn toàn là giả định (cảm biến 60 GHz chung).
Không có return thì giá trị là NaN, không bao giờ là số giả.

* **Tia** bắn qua đất (ray-march + chia đôi), thân (trụ hữu hạn, nghiệm giải tích) và tán. Tán là **môi trường tán xạ**, không phải tường:
  độ sâu tán xạ đầu tiên ~ Exp(k), nên P(có return) = 1 − e^(−kL) khớp Beer–Lambert (test Monte Carlo). Chỉ test K=256 cây gần nhất mỗi UAV.
* **Nguồn tham số** ghi ở đầu `sensors.py`: datasheet (ICM-42688-P, VL53L5CX, HC-SR04, D435, Mid-360), suy ra (nhiễu depth ∝ z²),
  **giả định** (bias, nhiễu GNSS/baro, suy giảm GNSS, nhiễu lidar). Đừng trích số liệu cảm biến từ sim này như số đo thật.
* **Chi phí** (CPU, 8 env × 4 UAV, ~1800 cây): lidar 3D 1440 tia ≈ 0,85 s/lần quét, depth 24×32 ≈ 0,38 s; CUDA nhanh khoảng 2-4 lần.
  Đủ để làm video và dữ liệu, chưa đủ cho huấn luyện RL bằng pixel. Lidar 3D mặc định là 120 × 12 tia, thưa hơn Mid-360 thật.
* **Chưa mô hình hoá:** ống kính, rung hình, đa đường, dị thường từ trường, độ phản xạ, phân kỳ chùm tia, đồng bộ thời gian,
  radar, camera RGB/nhiệt (dựng bằng Blender từ trạng thái sim).

## Mô hình ("2D" nhưng biểu diễn được 3D)

* Action `(E, D, 3)` hoặc `(E, D, 4)` trong [-1, 1]: tiến, trái, tốc độ yaw[, lên/xuống].
  3 chiều = chế độ "2D": autopilot bám địa hình giữ AGL riêng từng UAV (3-6 m, dưới tán).
  4 chiều = chế độ 3D: policy tự lái độ cao (dưới / giữa / trên tán), không còn bám địa hình.
  Trạng thái luôn là tư thế 3D đầy đủ, nên dựng lại 3D chính xác.
* Rừng = thân trụ (từ đất đến ngọn) + tán là ellipsoid (từ `crown_base_frac` đến ngọn, bán kính `crown_r`). Va chạm tính giải tích
  theo SDF trụ hữu hạn và ellipsoid nở thêm `uav_r`; cờ `hit_trunk`, `hit_crown`, `hit_tree`. Chi phí O(E·D·T): dùng miền ~200 m để train,
  miền núi 800 m (27k cây) chỉ để dựng cảnh/replay (chưa có lọc không gian).
* Đồng bộ 2D-3D: `tests/test_sync.py` đọc ngược USD và so với `World` (vị trí, kích thước trụ, tán, mặt đất).
  Cỏ/bụi/gốc cây (decor) vẫn chỉ ở 3D, không va chạm. Chưa có cảm biến (lidar, tầm nhìn); xem `docs` nếu thêm.
* Vận tốc ngang bám lệnh bậc nhất (`k_vel`), gia tốc rotor bị chặn ở `g·tan(tilt_max)`, tốc độ chặn theo **chuẩn** (tròn).
* Gió: profile luỹ thừa 1/7 theo AGL, giảm dưới tán, gust Ornstein-Uhlenbeck, lực cản theo vận tốc **tương đối với không khí**.
* Tilt (pitch/roll) là đầu ra suy từ gia tốc, dùng để vẽ 3D.
* Va chạm với thân cây / UAV / đất được **phát hiện và báo cờ**, không giải quyết vật lý.

## Lỗi động học đã sửa so với mã cũ (dự án đã huỷ, không còn trong repo)

Các lỗi khoa học tìm thấy khi rà code cũ, và cách sửa:

| Cũ | Vấn đề | Mới | Test |
|---|---|---|---|
| clamp vận tốc theo từng trục | bay chéo nhanh √2 lần giới hạn | chặn theo chuẩn | `test_speed_cap_is_circular_not_a_box` |
| lực gió = `wind·0.55·m` | cản theo tốc độ gió tuyệt đối, UAV bay theo gió vẫn bị đẩy | `k_drag·(w − v)` | `test_wind_steady_state` |
| tilt = atan2(a, g) trên trục thế giới, bỏ qua yaw | tilt sai khi yaw ≠ 0 | quay gia tốc về hệ thân | `test_tilt_matches_acceleration` |
| gia tốc rotor không bị chặn trong chế độ velocity | tilt_max chỉ cắt giá trị hiển thị | chặn `g·tan(tilt_max)` thật | `test_acceleration_and_tilt_limits` |
| độ cao: nhân hệ số theo địa hình, không có động học | z nhảy theo địa hình | autopilot P + feed-forward độ dốc, giới hạn climb/accel | `test_terrain_following_agl` |
| hằng số ma thuật (×40, 0.92, 0.55) trong chế độ wrench | không có cơ sở vật lý | bỏ chế độ wrench | n/a |

Còn là xấp xỉ có chủ ý (ghi rõ để khỏi hiểu nhầm): yaw đổi tức thời theo lệnh; không có rotor dynamics, ground effect,
khí động giữa các UAV; Euler tường minh (sai số vài % ở dt = 20 ms, `test_dt_convergence`); nghịch gió dưới tán chỉ là hệ số hằng.
Chưa so với số đo thật: các hằng `k_vel`, `k_drag`, `v_max` là giá trị điển hình, cần hiệu chỉnh nếu muốn khẳng định cho một máy cụ thể.
