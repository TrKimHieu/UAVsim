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

| Quét rồi hạ cánh (mốc viết tay `scripted_survey_lander`, **không phải chính sách học được**) |
|---|
| ![](docs/media/survey_land.gif) |

*Đường đỏ là quỹ đạo: bay quét từng làn song song cho tới khi cảm biến thấy bãi đáp (đĩa vàng chữ H), rồi bay thẳng tới và hạ xuống. Một episode thành công chọn từ nhiều seed, không đại diện cho tỉ lệ thành công (~14/16).*

- **Quét**: một ô đất được tính là đã quét khi tâm ô nằm trong nón của cảm biến `pad` (cùng nón và tầm với bộ phát hiện; hình học thuần, không tính tán lá che). Mỗi ô mới trước khi thấy bãi: `+0,3`.
- **Thưởng**: của `LandTask`, cộng `+0,3` mỗi ô mới (chỉ khi chưa biết bãi) và `+5` một lần lúc thấy bãi lần đầu. Thưởng tiến về bãi bị tắt cho tới khi thấy bãi (nếu không, nó trả công cho việc "biết" vị trí một bãi chưa thấy).
- **Kết thúc**: như `UAVLand-v0` (thành công / va chạm); cắt cụt sau **180 s** (1800 bước).
- **Tham số**: `SurveyLandCfg` (`grid=20`, `min_pad_dist=55`, `cover_gain=0,3`, `found_bonus=5`, kế thừa `LandCfg`); vật lý `SURVEY_PHYSICS` = `LAND_PHYSICS` + `cruise_agl=(25, 30)`. `gym.make("UAVSurveyLand-v0")` và `experiments/run.py --task survey_land` là cùng một môi trường (có test).
- **Chạy**: `python experiments/run.py --task survey_land --minutes 90 --envs 256 --device cuda`.
- **Mốc tham chiếu** (`policies.scripted_survey_lander`: quét lawnmower rồi hạ trong hình nón quanh bãi, dùng vị trí thật của chính nó, không phải bộ học): 14/16 episode thành công trên `EVAL_WORLD_SEED`, chứng tỏ bài giải được; thấy bãi lần đầu sau ~81 s. **Chưa có chính sách PPO huấn luyện cho tác vụ này** (chưa huấn luyện trên Kaggle), thưởng chưa được chỉnh; `models/land_stage100.pt` thuộc `UAVLand-v0`, không dùng cho môi trường này (khác số chiều quan sát).

## Mức 3: đội UAV cùng tìm bãi đáp rồi cùng hạ cánh (`TeamSurveyLandTask`)

3 UAV xuất phát ở 3 chỗ ngẫu nhiên trên tán rừng, cùng tìm **một** bãi đáp chưa biết vị trí (cách mọi UAV ≥ 55 m khi thế giới có chỗ như vậy), chỉ liên lạc được trong tầm giới hạn, và **cả 3 phải hạ cánh mềm** trên bãi đó mà không va nhau. Model kèm theo repo ([`models/team_survey_land.pt`](models/team_survey_land.pt)) đưa **cả 3 UAV hạ cánh trong 96,5%** số episode, va chạm 0,4% mỗi UAV, và từ `0.7.1` **bay thuận mũi, không còn xoay vòng vòng**.

| Cả đội tìm bãi rồi cùng hạ cánh (model, tua nhanh khoảng 7×) |
|---|
| ![](docs/media/team_survey_land.gif) |

*Bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV, vòng tròn = bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên. Một episode thành công được chọn (seed 2004, dài 62 s, tua nhanh ~7×), không đại diện cho tỉ lệ thành công.*

### Kết quả mức 3

256 đội trên thế giới đánh giá cố định (`EVAL_WORLD_SEED = 777000`), cùng thế giới và hạt giống cho cả ba cột, chính sách tất định:

| | **Model** ([`models/team_survey_land.pt`](models/team_survey_land.pt)) | Model, tắt liên lạc | Script viết tay (`team_pilot`) |
|---|---|---|---|
| **Cả đội hạ cánh** (`team_success_all`) | **96,5%** | 90,6% | 94,9% |
| Từng UAV hạ cánh | 98,6% | 96,4% | 97,8% |
| Va chạm (mỗi UAV) | 0,4% | 0,4% | 0,4% |
| – tán cây / đồng đội / thân cây | 0,4% / 0% / 0% | 0,4% / 0% / 0% | 0,4% / 0% / 0% |
| Chạm đất lỗi | 0% | 0% | 0% |
| Hết giờ | 1,0% | 3,3% | 1,8% |
| Vùng quét trùng (`overlap`) | 38,4% | 47,5% | 37,2% |
| Thời gian hạ cánh | 73,3 s | 88,4 s | 77,1 s |
| Vận tốc chạm đất, trung bình / lớn nhất | 0,11 / 0,33 m/s | 0,10 / 0,29 m/s | 0,10 / 0,10 m/s |
| **Yaw rate trung bình** / pha cuối | **9,3** / 0,1 °/s | 9,6 / 0,1 °/s | 9,6 / 0,0 °/s |
| **Bay mũi đi trước** / bay lùi | **99,9%** / 0,0% | 99,9% / 0,0% | 99,8% / 0,0% |
| Góc nghiêng / tốc độ trung bình | 9,0° / 3,8 m/s | 9,3° / 4,1 m/s | 8,1° / 3,3 m/s |

"Bay mũi đi trước" là tỉ lệ bước hành trình (`vh > 1,5 m/s`) có `cos(mũi, vận tốc) > 0,7`. Bản `0.7.0` xoay trung bình 29 °/s tính cả chuyến (gần như hết tốc độ yaw trong lúc tìm bãi), đạt 92,6% cả đội trên cùng `EVAL_WORLD_SEED`.

Sai số chuẩn của tỉ lệ cả đội khoảng ±1,2–1,9 điểm. Huấn luyện: DAgger 45 phút rồi PPO 90 phút trên Colab Tesla T4, chọn mốc `ppo_025` trên thế giới kiểm định riêng (`888`) trong các mốc có `mean_yaw_rate ≤ 15 °/s`. Báo cáo đầy đủ và GIF từng mốc: [`reports/team_survey_land/report.md`](reports/team_survey_land/report.md).

**Đọc trước khi trích số liệu:**

1. Đây là **chính sách lai**: bộ hoạch định viết tay đề xuất lệnh (`plan`), mạng ra lệnh cuối. Không phải đội tự học phối hợp từ đầu.
2. Mới huấn luyện **một hạt giống** (seed 0).
3. Nhánh hạ cánh được **giữ nguyên** (`freeze_landing`) trong lúc PPO tinh chỉnh, để giữ chạm đất êm.
4. Lúc tìm bãi, UAV bay **trên tán cây** (khoảng 25–30 m), nên không so trực tiếp được với bản mức 2 bay dưới tán (8–14 m, nhánh `survey_land`).
5. **Liên lạc có ích rõ rệt:** tắt liên lạc thì tỉ lệ cả đội giảm 5,9 điểm (96,5% xuống 90,6%), vùng quét trùng tăng từ 38,4% lên 47,5%. PPO nhỉnh hơn script viết tay 1,6 điểm (96,5% so với 94,9%), **vẫn nằm trong sai số** nên chưa thể khẳng định là hơn.
6. Kiểu bay đã hợp với UAV thật hơn, nhưng `uavsim` không mô phỏng mô-men rotor 6-DoF và chính sách **chưa được chạy thử trong Isaac Sim**.

| | |
|---|---|
| **Tác tử** | 3 (`n_uav ≥ 2`), đồng thời |
| **Action** (mỗi UAV) | `Box(-1, 1, (4,))`, như `UAVLand-v0` |
| **Observation** (mỗi UAV) | Của `UAVSurveyLand-v0` (`visited` là bản đồ **riêng** của UAV đó) cộng `others` `(8,)`: với mỗi đồng đội, x, y (hệ thân máy) và chênh cao / 100 m, cờ "đang nghe được"; bằng 0 khi ngoài tầm. Từ 0.7.0 thêm bộ nhớ của riêng UAV (`uavsim/guidance.py`): `free_dist` `(96,)`, `search_goal` `(3,)`, `terrain` `(3,)`, `plan` `(4,)` |
| **Tạo môi trường** | `uavsim.gym_api.make_team_survey_land()` (PettingZoo `ParallelEnv`) hoặc `make_team_survey_land_batched(num_envs=256)` (tensor, nhanh) |

### Chia sẻ thông tin

Hai UAV cách nhau theo phương ngang dưới `comm_range = 60 m` thì nghe được nhau. Mỗi bước điều khiển (0,1 s) thông tin đi thêm một chặng:

- **Bản đồ đã quét** (20×20), gộp bằng phép OR.
- **Vị trí bãi đáp**: chiếc chưa biết nhận từ chiếc đã biết.
- **Vị trí đồng đội** (`others`).

Không chia sẻ cảm biến thô, không có kênh tin nhắn tự học. UAV đã hạ cánh đứng yên tại chỗ, vẫn phát thông tin, và đâm vào nó tính là va chạm.

### Thưởng và kết thúc

Mỗi UAV nhận thưởng hạ cánh của `LandTask`, và:

| Thành phần | Giá trị mặc định |
|---|---|
| Ô mới **đối với cả đội** (khi chưa biết bãi): quét lại chỗ đồng đội đã quét thì không được gì | `+0,3` / ô |
| Đội thấy bãi lần đầu (chiếc thấy được nhận) | `+5` |
| Cả đội đã hạ cánh (chỉ trả được cho chiếc còn đang bay ở bước đó, vì tác tử đã xong không nhận thưởng nữa) | `+20` |
| Cách đồng đội dưới `near_dist = 1,5 m` | `-0,3 × (1,5 − d)` |
| Bay hành trình (từ `1,5 m/s`) lệch mũi quá 30° hoặc bay lùi | `-0,10 × (1 − cos(mũi, vận tốc) − 0,13)` |
| Phạt tốc độ xoay của `LandTask` | áp dụng đầy đủ, kể cả khi chưa biết bãi |

Mỗi UAV kết thúc riêng (hạ cánh hoặc va chạm); episode kết thúc khi cả đội xong, hoặc sau 180 s. Thành công đánh giá theo từng UAV (`success`) và cả đội (`team_success_all`).

### Huấn luyện

PettingZoo, một môi trường:

```python
from uavsim.gym_api import make_team_survey_land
env = make_team_survey_land()
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}   # thay bằng chính sách của bạn
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

Theo lô (nhiều thế giới trên GPU), đổi tham số qua `TeamSurveyLandCfg`:

```python
import torch
from uavsim.gym_api import make_team_survey_land_batched
from uavsim.mission import TeamSurveyLandCfg, TeamSurveyLandTask
task = TeamSurveyLandTask(TeamSurveyLandCfg(comm_range=60.0))
env = make_team_survey_land_batched(num_envs=256, task=task, device="cuda")
obs, _ = env.reset()                                          # mỗi giá trị: (256, 3, ...)
action = torch.zeros(256, 3, env.action_dim, device=env.cfg.device)
obs, reward, terminated, truncated, info = env.step(action)   # reward (256, 3); tự reset khi cả đội xong
```

**Cách khuyến nghị** là công thức đã dùng cho mức 2: bắt chước script viết tay (DAgger), PPO tinh chỉnh, chọn mốc trên thế giới kiểm định, rồi đánh giá một lần. Một mạng chung cho cả 3 UAV (`DualActorCritic`: nhánh tìm bãi và nhánh hạ cánh), actor và critic chỉ nhìn quan sát riêng:

```bash
python experiments/train_team_survey.py --out outputs/exp/team_s0 --dagger-minutes 45 --ppo-minutes 90 --envs 128 --device cuda
```

Chạy lại cùng lệnh thì học tiếp từ checkpoint gần nhất. Kết quả: `checkpoints/best.pt`, `eval_final.json`, `report.md` (kèm đối chứng tắt liên lạc trên cùng `best.pt`), `train_log.csv`, `curves.png`. PPO **khóa nhánh hạ cánh** để giữ độ êm (bỏ khóa bằng `--no-freeze-land`). Trên Colab: `python scripts/pack_colab.py` rồi tải lên `team_survey_colab.ipynb` (xem [docs/KAGGLE.md](docs/KAGGLE.md)). Dựng lại GIF: `python experiments/showcase_team.py --run <thư mục kết quả>`.

Bộ nhớ và script viết tay (`policies.team_pilot`), mỗi UAV chỉ dùng thông tin của chính nó:

- **Né cây:** nhớ 100 khung `lidar3d`, chiếu lên ô 0,25 m, giữ 160 điểm gần nhất, tính khoảng trống theo 48 hướng (`free_dist`).
- **Quét:** bản đồ xác suất đã nhìn thấy, gộp ô đồng đội báo về (`belief`), nhường vùng gần đồng đội hơn (`search_goal`).
- **Hoạch định:** thử 86 vận tốc quanh hướng bay hiện tại (mịn 4° ở phía trước), mô phỏng độ trễ lệnh thật, chấm độ thoáng, tiến độ và khoảng cách tới đồng đội nghe được.
- **Bay thuận mũi, không xoay:** mũi bám hướng bay (`k_yaw = 1,0 1/s`, lệnh yaw tối đa `0,6`), hết tốc độ `4,5 m/s` chỉ về phía mũi, cua gắt còn `1,2 m/s`, đứng yaw khi cách điểm đáp dưới 4 m. Đường bay lượn chữ S nông (`±10°`, chu kỳ 4 s, ba UAV lệch pha) để quét kín khe `15°` giữa các tia lidar.
- **Bay và đáp:** UAV `i` giữ độ cao `25,5 + 2,2 i` m trên tán, đáp vào điểm riêng cách tâm bãi 1,1 m, hãm dần tới khoảng 0,1 m/s.

### Cách so sánh

Đánh giá trên thế giới cố định (`EVAL_WORLD_SEED`), báo cáo: tỉ lệ cả đội và từng UAV hạ cánh, va chạm, thời gian, độ phủ, **vùng quét trùng** (`overlap`). Muốn chứng minh chính sách biết dùng thông tin chia sẻ, chạy lại cùng model với `comm_range = 0`: nếu kết quả không kém đi thì chưa dùng được. Với model kèm theo, kết quả kém đi 5,9 điểm (bảng ở trên).

### Mốc yếu ban đầu (0.6.0)

`policies.scripted_team_lander`, khác với script viết tay `team_pilot` trong bảng kết quả (mỗi UAV quét một dải, bay ở một độ cao riêng, đáp vào một điểm riêng trên bãi), 128 episode trên `EVAL_WORLD_SEED`:

| | Cả đội hạ cánh | Từng UAV hạ cánh | Va chạm (từng UAV) | Vùng quét trùng |
|---|---|---|---|---|
| Liên lạc 60 m | 1,6% | 39,6% | 32,6% | 17,9% |
| Không liên lạc | 0% | 33,6% | 30,5% | 18,6% |

Đây là **mốc yếu**: va chạm của nó chủ yếu là đâm tán cây. Test `test_three_uavs_can_all_land_on_one_pad` chỉ chứng minh 3 UAV đáp chung một bãi là khả thi khi đã ở ngay trên bãi.

**Tốc độ mô phỏng** (RTX 4050 Laptop, 128 thế giới): khoảng 1.300 agent-bước/giây. Chậm: 10 triệu bước mất hơn 2 giờ, chưa kể phần cập nhật mạng.

### Giới hạn của mức 3

Liên lạc là lý tưởng trong tầm (không mất gói, không trễ, cây và địa hình không che sóng). Cảm biến `lidar3d` không thấy UAV khác: tránh nhau dựa vào `others` và `neighbour`. Giáo trình "bãi gần trước, xa sau" chưa có sẵn (chỉnh được `min_pad_dist`).

## Version History

- **0.7.1**: mức 3 **bay thuận mũi, bỏ hẳn kiểu xoay vòng vòng** để khớp vật lý UAV thật (như `0.5.3` ở nhánh `survey_land`): xoá `spin` trong `uavsim/guidance.py` và khoản hoàn phạt xoay trong `TeamSurveyLandTask`, thêm phạt nhẹ khi bay lệch mũi; huấn luyện lại model. 256 đội trên `EVAL_WORLD_SEED`: cả đội **96,5%**, va chạm 0,4%, `mean_yaw_rate` **29 → 9,3 °/s**, bay mũi đi trước **99,9%**. Quan sát, vật lý, cảm biến, `UAVLand-v0` và `UAVSurveyLand-v0` không đổi. Chưa chạy thử trong Isaac Sim.
- **0.7.0**: huấn luyện mức 3: `uavsim/guidance.py` (bộ nhớ, tìm kiếm, né đồng đội), `DualActorCritic` + `PPO.dagger`, `train_team_survey.py`, notebook Colab, model `models/team_survey_land.pt` (cả đội 92,6%, 256 episode). Quan sát của `TeamSurveyLandTask` thêm 4 khóa, thưởng hoàn phạt xoay; `UAVLand-v0` và `UAVSurveyLand-v0` không đổi.
- **0.6.0**: thêm mức 3 `TeamSurveyLandTask` (3 UAV, liên lạc trong 60 m, gộp bản đồ, cùng hạ cánh), `make_team_survey_land`, `make_team_survey_land_batched`, spec `team_survey_land`. `UAVLand-v0` và `UAVSurveyLand-v0` không đổi.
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
experiments/         run.py (huấn luyện + đánh giá + GIF + báo cáo), train_team_survey.py + showcase_team.py (mức 3), showcase.py, missions.py (cấu hình + giao thức đánh giá)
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
