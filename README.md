# UAV Landing (`UAVLand-v0`)

| | |
|---|---|
| **Action Space** | `Box(-1.0, 1.0, (4,), float32)` |
| **Observation Space** | `Dict` (`proprio` `(7,)`, `pad_est` `(3,)`, `pad_close` `(3,)`, `pad_known` `(1,)`, `prev_action` `(4,)`, `motion_hist` `(20,)`, `lidar3d` `(72,)`, `pad` `(3,)`, `pad_seen` `(1,)`, `neighbour` `(2,)`) |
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
| 2 | tốc độ quay yaw | -1 | 1 | 0,75 rad/s (`yaw_rate_max`; mặc định của `Cfg` là 2 rad/s) | rad/s |
| 3 | tốc độ lên (+) / xuống (-) | -1 | 1 | 3 m/s | m/s |

Vận tốc ngang bám lệnh bậc nhất (hằng số thời gian 0,25 s) và gia tốc ngang bị chặn bởi góc nghiêng tối đa 35°. Một bước điều khiển = 5 bước vật lý (0,1 s, tức 10 Hz). UAV đã kết thúc episode thì treo lơ lửng, bỏ qua lệnh.

## Observation Space

`Dict`, mọi giá trị là `float32`, đã cắt vào giới hạn, **không bao giờ có NaN**.

| Khoá | Shape | Ý nghĩa | Giới hạn |
|---|---|---|---|
| `proprio` | (7,) | vận tốc trong hệ thân `vx, vy, vz` (m/s) · góc `pitch, roll` (rad) · độ cao so với đất (m) · tốc độ yaw (rad/s) | `vx, vy` ±40 · `vz` ±20 · nghiêng ±1,6 · độ cao -50…400 · yaw ±10 |
| `pad_est` | (3,) | vị trí **lần gần nhất phát hiện** bãi đáp trong hệ thân (trung bình tích lũy thật `α = 1/N` cho bãi đáp tĩnh), chia 40 m; 0 nếu chưa phát hiện | ±1,5 |
| `pad_close` | (3,) | `tanh(rel_body / 5 m)`: vị trí bãi đáp trong hệ thân nén phi tuyến để tăng độ phân giải khi ở gần | ±1 |
| `pad_known` | (1,) | 1 nếu đã từng phát hiện bãi đáp trong episode này | 0…1 |
| `prev_action` | (4,) | lệnh hành động ở bước ngay trước đó (0 ở bước đầu) | ±1 |
| `motion_hist` | (20,) | 2 bước lịch sử gần nhất của `(v_body, pitch, roll, yaw_rate, action)` đã chuẩn hoá | ±3 |
| `pad` | (3,) | cảm biến bãi đáp: vị trí bãi đáp **ở bước này** trong hệ thân (m); 0 khi không thấy | ±40 |
| `pad_seen` | (1,) | 1 nếu bước này cảm biến thấy bãi đáp | 0…1 |
| `neighbour` | (2,) | UAV gần nhất; luôn bằng 1 vì chỉ có một UAV | ±1 |

Cảm biến bãi đáp là bộ phát hiện **lý tưởng hoá**, không phải xử lý ảnh: nón nhìn trước-xuống (nửa góc 65°, nghiêng xuống 35°, tầm 40 m, 10 Hz), bị thân cây và tán cây che, nhiễu vị trí σ = 0,15 m mỗi trục. Ngay sau `reset`, `pad_est` còn bằng 0 và `pad_known` bằng 0 cho tới bước đầu tiên.

Bộ huấn luyện trong `experiments/missions.py` đưa `proprio`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (110 số; trong đó `lidar3d` 3 vòng 24×3 tia góc nâng `-16/-2/+12°` chỉ giữ thân cây và tán cây, bỏ mặt đất, mã hoá proximity phi tuyến `lidar_prox_scale = 3,5` trong `Encoder`) vào mạng. Camera tổng hợp, IMU, GNSS... có trong sim (`sensors=(...)`) nhưng bài này không dùng.

## Rewards

Tổng của các thành phần, tính mỗi bước điều khiển:

- **tiến gần bãi đáp:** mức giảm khoảng cách 3D tới điểm cách mặt bãi 0,3 m (dương khi lại gần, âm khi ra xa);
- **phạt thời gian:** `-0,04` mỗi bước ở giai đoạn đầu, giảm dần xuống `-0,015` ở cuối quá trình huấn luyện;
- **phạt hạ hoặc bay ngang quá nhanh sát đất**: ở Pha 1 dùng ngưỡng `agl < 3 m` (`-0,20 × (vz - 2 m/s)`, `-0,22 × (vh - 1,2 m/s)`); sang Pha 2 (`frac: 0,40 → 0,85`) bật thêm phễu vận tốc mềm từ `agl = 4,5 m` xuống `touch_agl` (`vz_cap: 2,6 → 0,75 m/s`, `vh_cap: 3,2 → 0,55 m/s`);
- **phạt bay thấp lệch bãi và kéo vào tâm:** `-0,06 × (2,5 - độ cao)` khi lệch khỏi bán kính 2 m, kèm phễu căn tâm tăng dần từ `0,025` lên `0,100`;
- **phạt mượt thích ứng theo vật cản & giai đoạn bay:** giảm 85% phạt mượt khi đang ở sát cây để ưu tiên né va chạm, và siết mượt mạnh trong vùng hạ cánh cuối (`agl < 4,0 m`, `dh < 3,5 m`, phạt thêm đổi lệnh `0,30`, `att_rate` `0,12`, `yaw_rate` `0,50`, lệnh yaw `0,30`, `vh²` trên tâm `0,12`), kết hợp điều chuẩn CAPS trực tiếp trên chính sách trong `uavsim/rl/ppo.py`;
- **rào cản né cây lồi không bão hòa:** chuẩn hoá về đúng biên va chạm cho cả thân cây (`< 2,2 m`) và tán cây (`< 1,35`), phạt theo `u + 2u²` với trọng số `0,25`;
- **+25** khi hạ cánh thành công, kèm tối đa **+12** thưởng căn tâm và **+4** thưởng chạm đất nhẹ;
- **-12** khi chạm đất lỗi, và phạt va chạm cây tăng dần theo Pha 2 từ **-12** lên **-22**.

Khoảng cách thật chỉ dùng để định hình thưởng, không đưa vào quan sát nào ngoài `pad_est` / `pad_close` / `pad`. Tổng thưởng của một episode thành công cỡ 25–33 + khoảng cách ban đầu - phần phạt từng bước.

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

env = gym.make("UAVLand-v0")                                    # mặc định = đúng môi trường huấn luyện: thế giới 200 m, đất rắn, lọc lệnh, cảm biến bãi đáp + lidar3d
env = gym.make("UAVLand-v0", render_mode="rgb_array")           # env.render() -> mảng (H, W, 3) uint8
venv = gym.make_vec("UAVLand-v0", num_envs=64, vectorization_mode="vector_entry_point")   # N env, autoreset cùng bước (info["final_obs"])
```

| Tham số | Mặc định | Mô tả |
|---|---|---|
| `cfg` | `Cfg(size=200, res=1.0, **LAND_PHYSICS)`: `collision="slide"`, `tau_att=0.18`, `tau_cmd=0.08`, `k_vel_i=1.0`, `action_slew=0.20`, `yaw_rate_max=0.75` | Thay `cfg` thì các giá trị này **không** còn áp dụng. Mọi hằng số vật lý và thế giới (`uavsim/config.py`): kích thước, địa hình, mật độ cây `density_mean`, gió `wind_speed`, `gust_sigma`, giới hạn UAV `v_max`, `climb_max`, `tilt_max`... |
| `render_mode` | `None` | `"rgb_array"` (nhìn từ trên + camera onboard) hoặc `"human"` (cửa sổ matplotlib) |
| `episode_s` | 40.0 | Giới hạn thời gian mỗi episode (s) |
| `sensors`, `sensor_cfg` | `("pad", "lidar3d")`, `LAND_SENSOR_CFG` (72 tia, bỏ mặt đất, tầm 16 m) | Bộ cảm biến; thêm `"camera"`... để có thêm khoá quan sát. Bỏ `lidar3d` thì checkpoint kèm theo không chạy được |
| `altitude_control` | `True` | Hành động 4 chiều (có lên/xuống). Phải `True` cho tác vụ này |
| `crash_on_ground` | `False` | Chạm đất có tính là va chạm không. Phải `False` cho tác vụ này |

Tham số của chính nhiệm vụ nằm ở `LandCfg` ([`uavsim/mission.py`](uavsim/mission.py)): `start_dist=(8, 25)`, `start_agl=(8, 14)`, `pad_r=2.0`, `touch_agl=0.65`, `max_hspeed=1.2`, `max_vspeed=2.0`, `bonus=25`, `center_bonus=12`, `soft_touch_bonus=4`, `crash=12` (`crash_tree_final=22`), `time_penalty=0.04 -> 0.015`. Đưa `LandCfg(...)` vào `LandTask(...)` rồi `UAVGymEnv(Cfg(size=200.0, res=1.0, **LAND_PHYSICS), LandTask(...), **LAND_ENV)` (`LAND_PHYSICS`, `LAND_ENV` nằm trong `uavsim/mission.py`).

`LandTask` đòi `collision="slide"` (đất là vật rắn), cảm biến `pad`, `altitude_control=True`, `crash_on_ground=False`; thiếu một trong số đó sẽ báo `ValueError` rõ ràng.
Môi trường gốc dạng torch theo lô (nhanh nhất, không chuyển sang numpy) là `uavsim.UAVEnv`; `experiments/missions.py` (`build("land", device, envs, seed)`) dùng cùng `LAND_PHYSICS` và `LAND_ENV` nên `gym.make("UAVLand-v0")` và huấn luyện luôn là một môi trường (có test). Hỗ trợ cả PettingZoo (`uavsim.gym_api.UAVParallelEnv`), nhưng tác vụ này chỉ có một UAV.

## Bản nâng cao: bay xa, khảo sát, rồi hạ cánh (`UAVSurveyLand-v0`)

Cùng nhiệm vụ hạ cánh, nhưng UAV **không biết bãi đáp ở đâu**: nó xuất phát trên tán rừng (25-30 m so với mặt đất), cách bãi đáp **≥ 55 m** (thế giới 200 m), phải bay quét (coverage) cho tới khi cảm biến `pad` nhìn thấy bãi, rồi bay tới và hạ cánh. Điều kiện thành công, thưởng hạ cánh và hành động y hệt `UAVLand-v0`.

| | |
|---|---|
| **Action Space** | `Box(-1.0, 1.0, (4,), float32)`, như `UAVLand-v0` |
| **Observation Space** | Của `UAVLand-v0` cộng `pos` `(2,)` (x, y / nửa thế giới), `heading` `(2,)` (cos, sin yaw), `visited` `(400,)` (lưới 20×20 các ô đã quét: bộ nhớ bản đồ của UAV). `pad_est`, `pad_close`, `pad_known` bằng 0 cho tới khi thấy bãi |
| **import** | `gymnasium.make("UAVSurveyLand-v0")` |

| Quét rồi hạ cánh (chính sách học được `models/survey_land_stage100.pt`) |
|---|
| ![](docs/media/survey_land.gif) |

*Chính sách PPO + `DualActorCritic` đã huấn luyện (một episode thành công trên hạt giống đánh giá mới): bay quét từng làn trên tán rừng cho tới khi cảm biến `pad` phát hiện bãi đáp (đĩa vàng chữ H), bay thẳng trên tán tới tâm rồi hạ dọc êm xuống bãi.*

- **Quét**: một ô đất được tính là đã quét khi tâm ô nằm trong nón của cảm biến `pad` (cùng nón và tầm với bộ phát hiện; hình học thuần, không tính tán lá che). Mỗi ô mới trước khi thấy bãi: `+0,3`.
- **Thưởng**: giữ nguyên bản `v0.5.0` — thưởng của `LandTask`, cộng `+0,3` mỗi ô mới (chỉ khi chưa biết bãi) và `+5` một lần lúc thấy bãi lần đầu; thưởng tiến về bãi bị tắt cho tới khi thấy bãi (nếu không, nó trả công cho việc "biết" vị trí một bãi chưa thấy). Không thêm định hình thưởng phụ hay giáo trình spawn.
- **Kiến trúc & Quy trình huấn luyện (`uavsim/rl/ppo.py`)**: `Encoder(ego_survey=True)` chuyển lưới `visited` (400 chiều hệ thế giới) sang đặc trưng tự tâm hệ thân gọn (`obs_dim = 213`: bản đồ chưa quét cục bộ 7×7 + toàn cục 5×5, vector biên gần nhất & trọng tâm, mật độ 8 hướng, 4 khoảng cách biên, `pad_est`/`pad_close` cân bằng chân trời); `DualActorCritic` tách hai nhánh actor-critic độc lập theo `obs["pad_known"]` kèm bộ chuẩn hóa riêng từng pha (`obs_norm` / `obs_norm_l`), khởi động bằng Behavior Cloning (`bc_warmstart` từ `scripted_survey_lander`, 16 rollout có nhiễu DART `σ = 0,12`, cân bằng 50/50 hai pha) → 6 vòng `critic_warmup` → PPO + CAPS bất đối xứng (`caps_t = 0,20`, `caps_s = 0,14`, `caps_survey_scale = 0,35` để nhánh quét linh hoạt mở rộng ra biên ngoài trong khi nhánh hạ cánh giữ trọn độ êm).
- **Kết thúc**: như `UAVLand-v0` (thành công / va chạm); cắt cụt sau **180 s** (1800 bước).
- **Tham số**: `SurveyLandCfg` (`grid=20`, `min_pad_dist=55`, `cover_gain=0,3`, `found_bonus=5`, kế thừa `LandCfg`); vật lý `SURVEY_PHYSICS` = `LAND_PHYSICS` + `cruise_agl=(25, 30)`. `gym.make("UAVSurveyLand-v0")` và `experiments/run.py --task survey_land` là cùng một môi trường (có test).
- **Chạy**: `python experiments/run.py --task survey_land --minutes 90 --envs 256 --device cuda`.
- **Kết quả tham chiếu** (`seed 0`, 5,0 phút BC + 90,0 phút PPO trên Colab Tesla T4, ≈ 8,85 triệu bước, đánh giá 128 episode trên `EVAL_WORLD_SEED = 777000`, chính sách tất định; báo cáo đầy đủ gồm cả 4 GIF giai đoạn `0/25/50/100%` tại [`reports/survey_land/report.md`](reports/survey_land/report.md)):

| | Thành công | Va chạm | Hết giờ | Thời gian thấy bãi | Thời gian hoàn thành | Sai số tâm | Att rate (pha cuối) | Yaw rate (pha cuối) |
|---|---|---|---|---|---|---|---|---|
| **PPO + `DualActorCritic` ([`models/survey_land_stage100.pt`](models/survey_land_stage100.pt))** | **89,1%** | **5,5%** (`0,8%` thân, `4,7%` tán) | **5,5%** | **46,7 s** | **56,8 s** | **0,22 m** | 20,4 °/s (**10,0 °/s**) | 8,9 °/s (**1,7 °/s**) |
| Script viết tay (`scripted_survey_lander`) | 67,2% | 23,4% (`0%` thân, `23,4%` tán) | 9,4% | 84,2 s | 102,0 s | 0,02 m | 6,8 °/s (0,2 °/s) | 4,8 °/s (0,0 °/s) |
| Ngẫu nhiên | 0,0% | 50,0% | 49,2% | 94,9 s | – | – | 92,6 °/s (60,6 °/s) | 16,7 °/s (11,9 °/s) |

Kiểm tra mở rộng **256 episode** (`--eval-batches 4`, cùng `EVAL_WORLD_SEED = 777000`): thành công **89,5%** (229/256), va chạm **5,1%** (**`0,0%` thân**, `5,1%` tán), chạm đất lỗi **0,0%** (0/256), hết giờ **5,5%**, thấy bãi sau **50,4 s**, hoàn thành **62,0 s**, độ phủ cuối **54,0%**, sai số tâm **0,20 m**, vận tốc chạm `vh = 0,15 m/s`, `vz = 1,12 m/s`, `term_action_rate = 0,045`, `att_rate = 20,4 °/s` (pha cuối **9,5 °/s** — êm hơn gấp 3,2 lần `UAVLand-v0`), `yaw_rate = 9,0 °/s` (pha cuối **1,7 °/s**). `models/land_stage100.pt` thuộc `UAVLand-v0` (110 chiều) không đổi và không dùng cho môi trường này.

## Version History

- **0.5.1**: huấn luyện và tối ưu hoàn chỉnh `UAVSurveyLand-v0` trên **đúng môi trường và phần thưởng nguyên bản `v0.5.0`** (`uavsim/mission.py` không đổi: `cover_gain = 0,3`, `found_bonus = 5`, không định hình thưởng phụ) bằng `DualActorCritic` tách pha + `obs_norm_l`, `Encoder(ego_survey=True)` 213 chiều, BC warm-start từ `scripted_survey_lander` (DART `σ = 0,12`) → 6 vòng `critic_warmup` → PPO + CAPS bất đối xứng (`caps_survey_scale = 0,35`); checkpoint [`models/survey_land_stage100.pt`](models/survey_land_stage100.pt) đạt **89,1%** (128 ep) / **89,5%** (256 ep) thành công, **5,1–5,5%** va chạm (`0,0%` thân trên 256 ep), **0,0%** chạm đất lỗi (0/256), vượt `scripted_survey_lander` `+22%` và nhanh hơn ~40%, đồng thời đạt độ êm kỷ lục (`term_att_rate = 9,5–10,0 °/s`, `term_yaw_rate = 1,7 °/s`, `term_action_rate = 0,045`). `UAVLand-v0` và `models/land_stage100.pt` giữ nguyên.
- **0.5.0**: thêm `UAVSurveyLand-v0` / `SurveyLandTask` (bay xa, khảo sát lưới 20×20, thấy bãi rồi hạ cánh), `policies.lawnmower` + `scripted_survey_lander`, spec `survey_land`. `UAVLand-v0` không đổi.
- **0.4.2**: tách linh hoạt né cây (`tau_att = 0,18 s`, `tau_cmd = 0,08 s`, `action_slew = 0,20`, `yaw_rate_max = 0,75`) với phạt mượt `obstacle-aware`/`phase-aware`, mã hoá proximity phi tuyến cho `lidar3d` (`-16/-2/+12°`), rào cản né cây lồi không bão hòa + `crash_tree: 12 → 22`, phễu giảm tốc mềm theo độ cao + trung bình tích lũy thật cho `PadTracker`, lịch `std_anneal` 2 pha và điều chuẩn mượt chính sách CAPS trong PPO. Xem [CHANGELOG.md](CHANGELOG.md).
- **0.4.1**: lọc trung bình tích lũy cho `PadTracker`, phạt êm riêng vùng hạ cánh cuối (`agl < 3,5 m`), `lidar3d` 3 vòng `24×3 = 72` tia (`obs_dim = 110`), `tau_att = 0,22 s`, `tau_cmd = 0,11 s`, `action_slew = 0,14`, và `end_max_log_std = -2,3`. Xem [CHANGELOG.md](CHANGELOG.md).
- **0.4.0**: thêm `pad_close`, `prev_action`, `motion_hist`, `lidar3d` lọc mặt đất, bộ lọc điều khiển, giáo trình 2 pha và cập nhật PPO. Xem [CHANGELOG.md](CHANGELOG.md).
- **v0** (uavsim 0.3.0): bản đầu của `UAVLand-v0`; repo thu về một nhiệm vụ hạ cánh. Xem [CHANGELOG.md](CHANGELOG.md).

---

## Kết quả tham chiếu

Một lần huấn luyện (1 hạt giống, 50,2 phút trên Colab Tesla T4, ≈ 3,82 triệu bước), đánh giá 128 episode trên thế giới đánh giá cố định, chính sách tất định:

| | Thành công | Va chạm | Sai số tâm | Att rate (pha cuối) | Yaw rate (pha cuối) |
|---|---|---|---|---|---|
| **PPO + CAPS (checkpoint [`models/land_stage100.pt`](models/land_stage100.pt))** | **96,9%** | **3,1%** | **0,25 m** | 45,6 °/s (**30,6 °/s**) | 8,5 °/s (**3,6 °/s**) |
| Script viết tay (`scripted_lander`) | 72,7% | 24,2% | 0,17 m | 30,7 °/s (5,0 °/s) | 4,2 °/s (0,1 °/s) |
| Ngẫu nhiên | 0% | 95,3% | – | 93,0 °/s (86,5 °/s) | 16,3 °/s (15,0 °/s) |

Kiểm tra mở rộng 256 episode trên cùng thế giới đánh giá (`--eval-batches 4`): thành công **97,3%**, va chạm **2,3%** (`2,0%` thân cây, `0,4%` tán cây), sai số tâm `0,25 m`, `term_yaw_rate = 3,8 °/s`. Một hạt giống: chênh dưới ~7 điểm là nhiễu. Báo cáo đầy đủ: [`reports/task2_land/report.md`](reports/task2_land/report.md).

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

- Kết quả hiện có ở mức huấn luyện thử: một hạt giống, 50,2 phút. Muốn có sai số hãy chạy nhiều hạt giống ([docs/KAGGLE.md](docs/KAGGLE.md), mục 4).
- Hằng số vật lý (`k_vel`, `v_max`, kéo cản...) và cảm biến là giá trị điển hình, **chưa hiệu chỉnh trên máy thật**: `uavsim/calibrate.py` đã kiểm chứng trên dữ liệu do chính sim sinh, repo chưa có nhật ký bay thật.
- Vật lý đơn giản: yaw đổi tức thời theo lệnh, không có động lực rotor, ground effect; Euler tường minh (sai số vài % ở dt = 20 ms); chạm đất không nảy, không ma sát.
- Cảm biến bãi đáp là bộ phát hiện lý tưởng hoá; rừng là thân trụ + tán elipsoid, va chạm với tán chỉ báo cờ.

Giấy phép: MIT ([LICENSE](LICENSE)).
