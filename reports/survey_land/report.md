# Báo cáo: Bay xa, khảo sát tìm bãi đáp rồi hạ cánh

*Tạo tự động bởi `experiments/run.py --task survey_land` ngày 2026-12-19 12:25. Mọi số liệu dưới đây lấy từ lần chạy này (`eval.json`, `train_log.csv`).*

## 1. Nhiệm vụ

```text
LandTask with the pad **out of sight**: the UAV starts above the canopy (Cfg.cruise_agl 25-30 m), at least `min_pad_dist` m from a pad
whose position it does not know, so it must survey the area (coverage), detect the pad with the forward-down pad sensor, fly to it and land
exactly as in LandTask (same success test, same terminal-landing reward). Needs altitude_control (the UAV owns its altitude).
A cell counts as surveyed when its centre lies in the pad sensor's cone (`Sensors.pad_footprint`, no occlusion), the same cone the detector uses.
obs: LandTask's + pos (2) own x, y / half-domain; heading (2) cos/sin yaw; visited (grid^2) the surveyed cells (the UAV's own memory of the map).
reward: LandTask's + cover_gain per new cell + found_bonus at the first detection. Until the pad is known the progress-to-pad term is zeroed
(it would pay for knowing where an unseen pad is).
```

## 2. Thiết lập

- Thế giới: miền 200 m (lưới 1.0 m), độ cao địa hình 30 m, mật độ cây 0.05 cây/m², va chạm `slide`, độ cao bay mặc định [25.0, 30.0] m.
- Số UAV: 1; bước điều khiển 10 Hz; giới hạn mỗi episode 180 s.
- Cảm biến: pad, lidar3d; hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Quan sát đưa vào mạng: `proprio`, `pos`, `heading`, `visited`, `pad_est`, `pad_close`, `pad_known`, `prev_action`, `motion_hist`, `lidar3d` (mã hoá `Encoder(ego_survey=True)` tự tâm hệ thân, 213 số; `lidar3d` dùng proximity phi tuyến `lidar_prox_scale = 3.5`).
- Mạng: `DualActorCritic` (`dual_survey=True`), hai nhánh MLP `[256, 256]` tanh độc lập theo `obs["pad_known"]` (nhánh khảo sát 200 chiều, nhánh hạ cánh 116 chiều) kèm chuẩn hoá quan sát riêng từng pha (`obs_norm` / `obs_norm_l`) cho nhóm `{agent: agent [0]}`.
- Quy trình huấn luyện: BC warm-start từ `scripted_survey_lander` (16 rollout, 8 epoch, `bc_lr = 0.001`, nhiễu DART `σ = 0.12`, cân bằng 50/50 hai pha, `bc_log_std_s = -0.95`, `bc_log_std_l = -1.40`) → 6 vòng `critic_warmup` → PPO + CAPS (`gamma = 0.995`, `lambda = 0.95`, `lr = 0.00022` giảm cosine tới `0.08×`, `clip = 0.18`, `target_kl = 0.022`, 4 epoch × 8 minibatch, `horizon = 128`, 256 env song song, `std_anneal_start = 0.50`, `max_log_std = -0.75 → -2.35`, `caps_t = 0.20`, `caps_s = 0.14`, `caps_survey_scale = 0.35`).
- Phần cứng: Tesla T4, torch 2.14.1+cu130. Huấn luyện 95.0 phút (5.0 phút BC + 90.0 phút PPO) = 8.85 triệu agent-bước (270 lần cập nhật), cả quy trình 126.4 phút.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

Trung bình 27 lần cập nhật cuối (episode kết thúc trong lúc huấn luyện, hành động ngẫu nhiên có nhiễu): thành công 93.0%, va chạm 4.3%, hết giờ 2.7%.

## 4. Đánh giá (chính sách tất định, thế giới mới, hạt giống khác)

64 env × 2 lượt = 128 episode mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện. Cỡ mẫu nhỏ: chênh dưới ~7 điểm phần trăm là nhiễu.

| đối tượng | thành công | va chạm | hết giờ | thời gian (s) | sai số tâm (m) | action rate | att rate (°/s) | yaw rate (°/s) | góc nghiêng (°) |
|---|---|---|---|---|---|---|---|---|---|
| đã huấn luyện | 89.1% | 5.5% | 5.5% | 56.8 | 0.2 | 0.1 | 20.4 | 8.9 | 13.6 |
| random | 0.0% | 50.0% | 49.2% | – | – | 0.4 | 92.6 | 16.7 | 21.0 |
| lawnmower + hạ cánh hình nón (viết tay) | 67.2% | 23.4% | 9.4% | 102.0 | 0.0 | 0.0 | 6.8 | 4.8 | 10.2 |

| đối tượng | trúng thân | trúng tán | chạm đất lỗi | vh chạm (m/s) | vz chạm (m/s) | term action | term att (°/s) | term yaw (°/s) |
|---|---|---|---|---|---|---|---|---|
| đã huấn luyện | 0.8% | 4.7% | 0.0% | 0.2 | 1.1 | 0.0 | 10.0 | 1.7 |
| random | 2.3% | 47.7% | 0.8% | – | – | 0.4 | 60.6 | 11.9 |
| lawnmower + hạ cánh hình nón (viết tay) | 0.0% | 23.4% | 0.0% | 0.0 | 0.6 | 0.0 | 0.2 | 0.0 |

| đối tượng | thời gian thấy bãi (s) | độ phủ cuối (%) |
|---|---|---|
| đã huấn luyện | 46.7 | 52.5% |
| random | 94.9 | 11.4% |
| lawnmower + hạ cánh hình nón (viết tay) | 84.2 | 53.9% |

**Kiểm chứng mở rộng 256 episode** (`64 env × 4 lượt` trên cùng `EVAL_WORLD_SEED = 777000`, `eval256.json`): thành công **89.5%** (`229/256`), va chạm **5.1%** (**`0.0%` trúng thân**, `5.1%` trúng tán), chạm đất lỗi **0.0%** (`0/256`), hết giờ **5.5%**, thấy bãi sau **50.4 s**, hoàn thành **62.0 s**, độ phủ cuối **54.0%**, sai số tâm **0.20 m**, `vh = 0.15 m/s`, `vz = 1.12 m/s`, `mean_action_rate = 0.098`, `mean_att_rate = 20.4 °/s`, `mean_yaw_rate = 9.0 °/s`, `term_action_rate = 0.045`, **`term_att_rate = 9.5 °/s`**, **`term_yaw_rate = 1.7 °/s`**.

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới riêng cố định `seed = 999`)

*Lưu ý: trong lúc huấn luyện và đánh giá (`eval.json`, `eval256.json`), mỗi episode đều spawn bãi đáp và UAV ở vị trí ngẫu nhiên khác nhau (cách nhau ≥ 55 m). Bốn GIF dưới đây dùng chung `seed = 999` để so sánh trực tiếp tiến bộ của cùng một mô hình qua các mốc 0% → 25% → 50% → 100% trên cùng bản đồ. Khác với hàm viết tay `scripted_survey_lander` (quét làn song song cứng), chính sách PPO sau khi khởi động bằng BC tự tối ưu sang quỹ đạo quét bám biên / xoắn ốc để phủ kín vùng viền ngoài (`|x| > 80 m`, `|y| > 82 m`) và phát hiện bãi đáp nhanh hơn (`46.7–50.4 s` so với `84.2 s`).*

**khởi tạo (chưa huấn luyện)** (367 khung hình; 180 s mô phỏng; uav_0: còn bay khi hết đoạn ghi)

![khởi tạo (chưa huấn luyện)](gifs/stage_000.gif)

**25% thời gian huấn luyện** (72 khung hình; 33 s mô phỏng; uav_0: thành công)

![25% thời gian huấn luyện](gifs/stage_025.gif)

**50%** (51 khung hình; 22 s mô phỏng; uav_0: thành công)

![50%](gifs/stage_050.gif)

**kết thúc** (42 khung hình; 18 s mô phỏng; uav_0: thành công)

![kết thúc](gifs/stage_100.gif)

Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = mục tiêu/bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.

## 6. Hạn chế (đọc trước khi trích số liệu)

- Một lần huấn luyện, một hạt giống: không có khoảng tin cậy giữa các lần chạy; đường cong chỉ cho thấy xu hướng.
- Thời gian huấn luyện bị chặn theo phút; chính sách có thể chưa hội tụ (xem đường cong).
- Vật lý, cảm biến, tán lá và thông số bãi đáp là giá trị điển hình hoặc giả định, chưa đo trên máy bay thật; cảm biến bãi đáp là bộ phát hiện lý tưởng hoá (không phải xử lý ảnh).
- Thế giới huấn luyện lấy từ một tập thế giới sinh ngẫu nhiên cố định; đánh giá dùng tập khác nhưng cùng bộ sinh.
- Hình trực quan là camera tổng hợp, không phải ảnh dựng thật.

## 7. Mã nguồn của nhiệm vụ

`uavsim/mission.py` — lớp `SurveyLandTask` (phần thưởng, kết thúc, quan sát):

```python
class SurveyLandTask(LandTask):
    """LandTask with the pad **out of sight**: the UAV starts above the canopy (Cfg.cruise_agl 25-30 m), at least `min_pad_dist` m from a pad
    whose position it does not know, so it must survey the area (coverage), detect the pad with the forward-down pad sensor, fly to it and land
    exactly as in LandTask (same success test, same terminal-landing reward). Needs altitude_control (the UAV owns its altitude).
    A cell counts as surveyed when its centre lies in the pad sensor's cone (`Sensors.pad_footprint`, no occlusion), the same cone the detector uses.
    obs: LandTask's + pos (2) own x, y / half-domain; heading (2) cos/sin yaw; visited (grid^2) the surveyed cells (the UAV's own memory of the map).
    reward: LandTask's + cover_gain per new cell + found_bonus at the first detection. Until the pad is known the progress-to-pad term is zeroed
    (it would pay for knowing where an unseen pad is)."""
    name = "survey_land"

    def __init__(self, cfg: SurveyLandCfg | None = None):
        super().__init__(cfg or SurveyLandCfg())

    def bind(self, env):
        super().bind(env)
        E, D, dev, g = env.cfg.n_env, env.cfg.n_uav, env.cfg.device, self.c.grid
        ax = (torch.arange(g, device=dev) + 0.5) / g * env.cfg.size - env.cfg.size / 2
        xy = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1).reshape(1, g * g, 2).expand(E, -1, -1)      # cell centres, row = y, col = x
        self.cells = torch.cat([xy, env.sim.world.ground(xy[..., 0], xy[..., 1])[0][..., None]], -1)            # (E, g^2, 3) on the ground
        self.visited = torch.zeros(E, g, g, dtype=torch.bool, device=dev)
        self.new_cells = torch.zeros(E, D, device=dev)
        self._was_known = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self._found = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self.found_step = torch.full((E, D), -1, device=dev, dtype=torch.long)

    def obs_spec(self):
        return {**super().obs_spec(), "pos": _spec((2,), -1.0, 1.0), "heading": _spec((2,), -1.0, 1.0), "visited": _spec((self.c.grid ** 2,), 0.0, 1.0)}

    def _spawn(self, m):
        sim = self.env.sim                                                    # sim.reset already placed the UAV (random spot, cruise altitude)
        pad = pick_spot(self.env, self.pool, avoid=sim.pos[:, 0, :2], avoid_dist=self.c.min_pad_dist)
        return pad, sim.pos.clone(), sim.yaw.clone()

    def _footprint(self):
        """(E, D, g, g) bool: cells inside the pad-sensor cone right now."""
        sim, g = self.env.sim, self.c.grid
        self.env.sens.R = rot(sim.yaw, sim.pitch, sim.roll)                   # the sensors refresh R later; the cone needs the present heading
        return self.env.sens.pad_footprint(self.cells).reshape(sim.pos.shape[0], sim.pos.shape[1], g, g)

    def reset(self, mask):
        super().reset(mask)
        mm = mask[:, None]
        self.visited = self.visited & ~mask[:, None, None]
        self._was_known, self._found = self._was_known & ~mm, self._found & ~mm
        self.found_step = torch.where(mm, torch.full_like(self.found_step, -1), self.found_step)
        self.visited = self.visited | (self._footprint() & mask[:, None, None, None]).any(1)      # the start pose already surveys what is under the UAV

    def observe(self):
        env = self.env
        o = super().observe()
        o["pos"] = (env.sim.pos[..., :2] / (env.cfg.size / 2)).clamp(-1, 1)
        o["heading"] = torch.stack([torch.cos(env.sim.yaw), torch.sin(env.sim.yaw)], -1)
        o["visited"] = self.visited.float().flatten(1)[:, None, :].expand(-1, env.cfg.n_uav, -1)
        return o

    def update(self, collided, live):
        self._was_known = self.tracker.known.clone()
        fp = self._footprint() & live[..., None, None]
        self.new_cells = (fp & ~self.visited[:, None]).flatten(2).sum(-1).float()
        self.visited = self.visited | fp.any(1)
        super().update(collided, live)
        self._found = self.tracker.known & ~self._was_known
        self.found_step = torch.where(self._found & (self.found_step < 0), self.env.steps[:, None].expand_as(self.found_step), self.found_step)

    def reward(self):
        c, unknown = self.c, ~self._was_known
        self.prev3 = torch.where(unknown, self.dist3, self.prev3)             # progress to an unseen pad is not rewarded
        return super().reward() + c.cover_gain * self.new_cells * unknown + c.found_bonus * self._found

```

Bộ huấn luyện: `uavsim/rl/ppo.py`; cấu hình nhiệm vụ và đánh giá: `experiments/missions.py`; chạy: `experiments/run.py`.
