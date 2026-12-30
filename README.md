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

## Bản nâng cao: bay xa, khảo sát trong rừng, rồi hạ cánh (`UAVSurveyLand-v0`)

Cùng nhiệm vụ hạ cánh và **dùng lại toàn bộ độ cao bay (`8–14 m`), cấu hình `lidar3d` 72 tia và cơ chế né cây của `UAVLand-v0 v0.4.2`**, nhưng UAV **không biết bãi đáp ở đâu**: nó xuất phát **trong tầng rừng (`8–14 m` so với mặt đất, dưới trần `14 m`)**, cách bãi đáp **≥ 55 m** (thế giới 200 m, mật độ `0,05` cây/m², cây cao `12–22 m`), phải luồn lách né thân cây & tán cây để bay quét cho tới khi cảm biến `pad` nhìn thấy bãi, rồi bay tới và hạ cánh. Điều kiện thành công, thưởng hạ cánh và hành động y hệt `UAVLand-v0`.

| | |
|---|---|
| **Action Space** | `Box(-1.0, 1.0, (4,), float32)`, như `UAVLand-v0` |
| **Observation Space** | Của `UAVLand-v0` cộng `pos` `(2,)`, `heading` `(2,)`, `visited` `(400,)` (lưới 20×20) và bộ đặc trưng bộ nhớ `Guidance` (`free_dist` `(96,)`, `search_goal` `(3,)`, `terrain` `(3,)`, `plan` `(4,)`). `pad_est`, `pad_close`, `pad_known` bằng 0 cho tới khi thấy bãi |
| **import** | `gymnasium.make("UAVSurveyLand-v0")` |

| Quét xuyên rừng rồi hạ cánh (chính sách học được `models/survey_land_stage100.pt`) |
|---|
| ![](docs/media/survey_land.gif) |

*Chính sách Hybrid `Guidance` + `DAgger` + `PPO` (`DualActorCritic`, một episode thành công trên hạt giống mới, `seed 1002`, `62,6 s`): **mũi luôn đi trước**, thân máy bám theo đường bay chứ không xoay vòng vòng; UAV hạ từ tầng tán xuống dưới tán (khoảng `5 m` so với mặt đất), lượn né thân cây nhờ bộ nhớ 100 frame lidar cho tới khi phát hiện bãi đáp (đĩa vàng chữ H), rồi đứng yaw và đáp êm xuống tâm bãi.*

- **Quét & Bộ nhớ (`uavsim/guidance.py`)**: một ô đất được tính là đã quét khi tâm ô nằm trong nón của cảm biến `pad` (`+0,55` mỗi ô mới trước khi thấy bãi). `Guidance` chỉ đọc `lidar3d` 100 frame gần nhất, odometry của chính UAV và `agl` để dựng hành lang trống 48 hướng (`free_dist`), vùng tìm tiếp (`search_goal`), độ dốc (`terrain`) và gợi ý `plan` từ `survey_pilot`.
- **Bay thuận mũi, không xoay vòng vòng (từ `0.5.3`)**: mũi bám hướng bay bằng điều khiển tỉ lệ (`k_yaw = 1,0 1/s`, lệnh yaw tối đa `0,6`), chỉ bay hết tốc độ (`4,5 m/s`) về phía mũi, cua gắt thì chậm lại (`1,2 m/s`), và đứng yaw khi còn cách bãi dưới `4 m`. Bay thẳng tuyệt đối thì thân cây nằm đúng hướng va chạm giữ nguyên góc nhìn và lọt giữa hai tia lidar `15°` tới khi còn khoảng `2 m`, nên đường bay **lượn chữ S rất nông** (`±10°`, chu kỳ `4 s`, mũi bám theo đường lượn) để các tia quét kín khe.
- **Thưởng & Độ cao trong rừng**: kế thừa toàn bộ cơ chế né cây và phạt mượt `v0.4.2` của `LandTask`, **kể cả phạt `yaw_rate` (`0,015 → 0,080`) trong lúc tìm bãi**, thêm phạt nhẹ khi bay hành trình lệch mũi quá `30°` hoặc bay lùi (`w_nose = 0,10`, từ `1,5 m/s`), `+25` lần đầu thấy bãi, trần mềm `max_agl = 14 m` (`w_high_agl = 0,25`), sàn mềm `min_survey_agl = 3 m` (`w_low_agl = 0,35`), và điều tốc sát vật cản (`w_near_obs_spd = 0,15`).
- **Kiến trúc & Quy trình huấn luyện (`experiments/train_survey.py`, `uavsim/rl/ppo.py`)**: `Encoder(ego_survey=True)` mã hoá 319 chiều (`lidar_prox_scale = 3,5`), `DualActorCritic` tách hai nhánh `pi_s` / `pi_l` theo `obs["pad_known"]`; huấn luyện **DAgger 30 phút** theo `policies.survey_pilot` → **PPO 100 phút** (256 env trên Colab `Tesla T4`), chọn mốc tốt nhất trên thế giới kiểm định `seed 888` trong số các mốc có `mean_yaw_rate ≤ 15 °/s` (`ppo_075`).
- **Kết thúc**: như `UAVLand-v0` (thành công / va chạm); cắt cụt sau **180 s** (1800 bước).
- **Tham số**: `SurveyLandCfg` (`grid=20`, `min_pad_dist=55`, `cover_gain=0,55`, `found_bonus=25`, `max_agl=14`, kế thừa `LandCfg`); vật lý `SURVEY_PHYSICS` = `LAND_PHYSICS` + `cruise_agl=(8, 14)`. `gym.make("UAVSurveyLand-v0")` và `experiments/train_survey.py` dùng chung môi trường (có test).
- **Chạy**: `python experiments/train_survey.py --dagger-minutes 30 --ppo-minutes 100 --envs 256 --eval-envs 128 --val-batches 2 --final-batches 2 --device cuda`.
- **Kết quả tham chiếu** (`seed 0`, 256 episode trên `EVAL_WORLD_SEED = 777000`, chính sách tất định; báo cáo đầy đủ gồm 4 GIF `0 - 25 - 50 - 100%` tại [`reports/survey_land/report.md`](reports/survey_land/report.md)):

| | Thành công | Va chạm | Hết giờ | Thời gian thấy bãi | Thời gian hoàn thành | Sai số tâm | Att rate (pha cuối) | Yaw rate (pha cuối) | Bay mũi đi trước |
|---|---|---|---|---|---|---|---|---|---|
| **DAgger + PPO (`models/survey_land_stage100.pt`)** | **90,23%** | **1,17%** (`0,78%` thân, `0,39%` tán) | **8,59%** | 70,5 s | 79,3 s | **0,22 m** | 38,0 °/s (**8,47 °/s**) | **13,0 °/s** (2,51 °/s) | **98,6%** |
| `survey_pilot` (viết tay, có bộ nhớ) | 85,55% | 1,95% (`1,17%` thân, `0,78%` tán) | 12,50% | 75,1 s | 84,1 s | 0,03 m | 19,1 °/s (3,06 °/s) | 12,2 °/s (0,42 °/s) | 99,4% |

Độ phủ cuối đạt **56,7%**, chạm đất lỗi **0,00%** (0/256), vận tốc chạm `vh = 0,19 m/s`, `vz = 0,97 m/s`, **`term_action_rate = 0,030`**, `mean_tilt = 12,6°`. "Bay mũi đi trước" là tỉ lệ bước hành trình (`vh > 1,5 m/s`) có `cos(mũi, vận tốc) > 0,7`; bay lùi chỉ chiếm `0,13%`. Độ cao trung bình `5,0 m`, thời gian bay trên `14 m` là `0,01%`. So với `0.5.2` (`94,14%` thành công nhưng xoay liên tục `39,7 °/s`), bản này đổi khoảng 4 điểm phần trăm thành công, chủ yếu do hết giờ, để lấy kiểu bay thực hiện được trên UAV thật. Mô phỏng này chưa phải 6-DoF: chưa kiểm chứng trong Isaac Sim. `models/land_stage100.pt` thuộc `UAVLand-v0` (110 chiều) không đổi và hoàn toàn độc lập.

## Version History

- **0.5.3**: `UAVSurveyLand-v0` **bay thuận mũi, bỏ hẳn kiểu xoay vòng vòng** để khớp vật lý UAV thật: xoá `spin = 1.0` trong `uavsim/guidance.py` và khoản hoàn phạt `yaw_rate` trong `uavsim/mission.py`, mũi bám hướng bay, đường bay lượn chữ S nông để đóng khe tia lidar; huấn luyện lại **DAgger 30 phút → PPO 100 phút** trên Colab T4. Trên 256 episode (`EVAL_WORLD_SEED = 777000`): **90,23%** thành công / **1,17%** va chạm / **0,00%** chạm đất lỗi, `mean_yaw_rate` **39,7 → 13,0 °/s**, bay mũi đi trước **98,6%** số bước hành trình. `UAVLand-v0` và `models/land_stage100.pt` giữ nguyên.
- **0.5.2**: hoàn thiện `UAVSurveyLand-v0` bay trong/dưới tầng rừng (`cruise_agl = (8, 14) m`, `max_agl = 14 m`) bằng bộ nhớ lidar cục bộ (`uavsim/guidance.py`) + **DAgger 60 phút → PPO 240 phút** (`experiments/train_survey.py`, chọn `ppo_050`); checkpoint [`models/survey_land_stage100.pt`](models/survey_land_stage100.pt) đạt **94,14%** thành công / **0,78%** va chạm / **0,00%** chạm đất lỗi trên 256 episode (`EVAL_WORLD_SEED = 777000`, vượt cả teacher `survey_pilot` `86,72%`), `term_att_rate = 9,49 °/s`, sai số tâm `0,23 m`. `UAVLand-v0` và `models/land_stage100.pt` giữ nguyên.
- **0.5.1**: huấn luyện và tối ưu hoàn chỉnh `UAVSurveyLand-v0` bản bay trên tán (`25–30 m`, môi trường nguyên bản `v0.5.0`) bằng `DualActorCritic` + BC-to-PPO (`89,1%` / `89,5%` thành công, `term_att_rate = 9,5–10,0 °/s`).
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
