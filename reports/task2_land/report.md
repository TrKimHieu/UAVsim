# Báo cáo: Hạ cánh xuống bãi đáp trong tầm nhìn

*Tạo tự động bởi `experiments/run.py --task land` ngày 2026-12-04 14:32. Mọi số liệu dưới đây lấy từ lần chạy này (`eval.json`, `train_log.csv`).*

## 1. Nhiệm vụ

```text
A pad lies 8-25 m away in view (flat, open sky, clear line of sight); fly there and touch down on it softly.
Success: touchdown within pad_r of its centre with horizontal speed < max_hspeed and vertical speed < max_vspeed.
Touching down elsewhere or too fast, or hitting a trunk/crown/UAV, ends the episode as a failure.
obs: pad_est (3) = last detected pad position in the body frame / pad_range, pad_known (1)  (+ the pad sensor's own pad, pad_seen).
```

## 2. Thiết lập

- Thế giới: miền 200 m (lưới 1.0 m), độ cao địa hình 30 m, mật độ cây 0.05 cây/m², va chạm `slide`, độ cao bay mặc định [3.0, 6.0] m.
- Số UAV: 1; bước điều khiển 10 Hz; giới hạn mỗi episode 40 s.
- Cảm biến: pad; hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Quan sát đưa vào mạng: proprio, pad_est, pad_known (11 số).
- Mạng: MLP [256, 256] tanh, một mạng actor-critic cho mỗi nhóm {agent: agent [0]}.
- PPO: gamma 0.99, lambda 0.95, lr 0.0003 (giảm tuyến tính tới 0.1x), clip 0.2, 4 epoch × 4 minibatch, horizon 64, 256 env song song.
- Phần cứng: Tesla T4, torch 2.11.0+cu130. Huấn luyện 40.0 phút = 4.69 triệu agent-bước (286 lần cập nhật), cả quy trình 44.8 phút.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

Trung bình 28 lần cập nhật cuối (episode kết thúc trong lúc huấn luyện, hành động ngẫu nhiên có nhiễu): thành công 85.2%, va chạm 8.5%, hết giờ 0.1%.

## 4. Đánh giá (chính sách tất định, thế giới mới, hạt giống khác)

64 env × 2 lượt = 128 episode mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện. Cỡ mẫu nhỏ: chênh dưới ~7 điểm phần trăm là nhiễu.

| đối tượng | thành công | va chạm | hết giờ | thời gian thành công (s) |
|---|---|---|---|---|
| đã huấn luyện | 89.1% | 7.0% | 0.0% | 5.9 |
| random | 0.0% | 82.8% | 15.6% | – |
| scripted_lander (viết tay) | 77.3% | 19.5% | 0.0% | 9.0 |

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới riêng)

**khởi tạo (chưa huấn luyện)** (207 khung hình; 40 s mô phỏng; uav_0: còn bay khi hết đoạn ghi)

![khởi tạo (chưa huấn luyện)](gifs/stage_000.gif)

**25% thời gian huấn luyện** (48 khung hình; 8 s mô phỏng; uav_0: thành công)

![25% thời gian huấn luyện](gifs/stage_025.gif)

**50%** (42 khung hình; 7 s mô phỏng; uav_0: thành công)

![50%](gifs/stage_050.gif)

**kết thúc** (38 khung hình; 6 s mô phỏng; uav_0: thành công)

![kết thúc](gifs/stage_100.gif)

Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = mục tiêu/bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.

## 6. Hạn chế (đọc trước khi trích số liệu)

- Một lần huấn luyện, một hạt giống: không có khoảng tin cậy giữa các lần chạy; đường cong chỉ cho thấy xu hướng.
- Thời gian huấn luyện bị chặn theo phút; chính sách có thể chưa hội tụ (xem đường cong).
- Vật lý, cảm biến, tán lá và thông số bãi đáp là giá trị điển hình hoặc giả định, chưa đo trên máy bay thật; cảm biến bãi đáp là bộ phát hiện lý tưởng hoá (không phải xử lý ảnh).
- Thế giới huấn luyện lấy từ một tập thế giới sinh ngẫu nhiên cố định; đánh giá dùng tập khác nhưng cùng bộ sinh.
- Hình trực quan là camera tổng hợp, không phải ảnh dựng thật.

## 7. Mã nguồn của nhiệm vụ

`uavsim/mission.py` — lớp `LandTask` (phần thưởng, kết thúc, quan sát):

```python
class LandTask(Task):
    """A pad lies 8-25 m away in view (flat, open sky, clear line of sight); fly there and touch down on it softly.
    Success: touchdown within pad_r of its centre with horizontal speed < max_hspeed and vertical speed < max_vspeed.
    Touching down elsewhere or too fast, or hitting a trunk/crown/UAV, ends the episode as a failure.
    obs: pad_est (3) = last detected pad position in the body frame / pad_range, pad_known (1)  (+ the pad sensor's own pad, pad_seen)."""
    name = "land"

    def __init__(self, cfg: LandCfg | None = None):
        self.c = cfg or LandCfg()

    def bind(self, env):
        super().bind(env)
        _need(env, "pad", altitude=True, slide=True, no_ground_crash=True)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        if D != 1:
            raise ValueError("LandTask is single-agent (n_uav = 1)")
        env.sim.pads = torch.zeros(E, 1, 3, device=dev)
        self.pool = spot_pool(env)
        self.tracker = PadTracker(env)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.prev3, self.dist3, self.dh, self.agl = z(E, D), z(E, D), z(E, D), z(E, D)
        self._pv = z(E, D, 3)
        self._succ, self._touch, self._landed, self._crash, self._collided = (z(E, D, dt=torch.bool) for _ in range(5))
        self.touch_dist = z(E, D)                                  # horizontal distance to the pad at touchdown (for reports)
        self._range = env.sensor_cfg.pad_range

    def obs_spec(self):
        return {"pad_est": _spec((3,), -1.5, 1.5), "pad_known": _spec((1,), 0.0, 1.0)}

    def reset(self, mask):
        env, c = self.env, self.c
        sim, w, cfg = env.sim, env.sim.world, env.cfg
        E, D = cfg.n_env, cfg.n_uav
        m = mask
        pad = pick_spot(env, self.pool)
        start = sim.pos.clone()
        idx = m.nonzero().squeeze(1)
        if len(idx):                                                                  # only the envs being reset are searched
            n, lim, K = len(idx), cfg.size / 2 - 5.0, 12
            sw, ar = w.subset(idx), torch.arange(len(idx), device=cfg.device)
            pad_s, pool_s = pad[idx], self.pool[idx]
            st = torch.zeros(n, 3, device=cfg.device)
            done = torch.zeros(n, dtype=torch.bool, device=cfg.device)
            for _ in range(40):
                ang = sim._rand(n, K) * 2 * math.pi                                   # K candidate starts per env at once
                r = c.start_dist[0] + (c.start_dist[1] - c.start_dist[0]) * sim._rand(n, K)
                xy = pad_s[:, None, :2] + r[..., None] * torch.stack([ang.cos(), ang.sin()], -1)
                z = sw.ground(xy[..., 0], xy[..., 1])[0] + c.start_agl[0] + (c.start_agl[1] - c.start_agl[0]) * sim._rand(n, K)
                p = torch.cat([xy, z[..., None]], -1)
                trunk, crown = sw.clearance(xy[..., 0], xy[..., 1], z, margin=1.5)
                aim = (pad_s + torch.tensor([0.0, 0.0, 1.5], device=cfg.device))[:, None, :].expand(n, K, 3)
                good = (xy.abs() < lim).all(-1) & (trunk > 2.0) & (crown > 1.0) & segment_clear(env, p, aim, k=6, world=sw)
                new = good.any(1) & ~done
                st = torch.where(new[:, None], p[ar, good.float().argmax(1)], st)
                done |= new
                if done.all():
                    break
                pad_s = torch.where(done[:, None], pad_s, pick_spot(env, pool_s))     # a pad with no clear approach: take another spot
            else:
                raise RuntimeError("could not place the UAV in view of a pad; lower the tree density")
            pad[idx] = pad_s
            start[idx, 0] = st
        sim.pads = torch.where(m[:, None, None], pad[:, None, :], sim.pads)
        yaw = torch.atan2(pad[:, None, 1] - start[..., 1], pad[:, None, 0] - start[..., 0]) + (sim._rand(E, D) - 0.5) * 1.6   # facing the pad +-0.8 rad
        mm = m[:, None]
        sim.pos = torch.where(mm[..., None], start, sim.pos)
        sim.yaw = torch.where(mm, yaw, sim.yaw)
        sim.vel = torch.where(mm[..., None], torch.zeros_like(sim.vel), sim.vel)
        self.tracker.reset(m)
        self._succ, self._touch, self._landed, self._crash = (a & ~mm for a in (self._succ, self._touch, self._landed, self._crash))
        self._geometry()
        self.prev3 = torch.where(mm, self.dist3, self.prev3)
        self._pv = torch.where(mm[..., None], torch.zeros_like(self._pv), self._pv)

    def _geometry(self):
        sim = self.env.sim
        pad = sim.pads[:, 0][:, None, :]
        self.agl = sim.pos[..., 2] - sim.world.ground(sim.pos[..., 0], sim.pos[..., 1])[0]
        self.dh = (sim.pos[..., :2] - pad[..., :2]).norm(dim=-1)
        self.dist3 = (sim.pos - (pad + torch.tensor([0.0, 0.0, 0.3], device=pad.device))).norm(dim=-1)

    def observe(self):
        return {"pad_est": self.tracker.rel_body(self._range), "pad_known": self.tracker.known[..., None].float()}

    def update(self, collided, live):
        c = self.c
        self.tracker.update(live)
        self._geometry()
        touch = (self.agl < c.touch_agl) & live & ~collided
        hs, vs = self._pv[..., :2].norm(dim=-1), self._pv[..., 2].abs()
        good = touch & (self.dh < c.pad_r) & (hs < c.max_hspeed) & (vs < c.max_vspeed)
        self._landed, self._collided = good, collided
        self._touch = touch | collided
        self._crash = (touch & ~good) | collided
        self._succ |= good
        self.touch_dist = torch.where(touch, self.dh, self.touch_dist)
        self._vz = self.env.sim.vel[..., 2]
        self._pv = self.env.sim.vel.clone()

    def reward(self):
        c = self.c
        prog = self.prev3 - self.dist3
        self.prev3 = self.dist3
        too_fast = (-self._vz - c.max_vspeed).clamp(min=0) * (self.agl < 3.0)           # descending too fast near the ground
        return prog - 0.1 * too_fast + c.bonus * self._landed - c.crash * self._crash * (~self._landed) - c.time_penalty

    def terminated(self):
        return self._touch

    def success(self):
        return self._succ

    def markers(self):
        return {"pad": self.env.sim.pads[:, :1].expand(-1, self.env.cfg.n_uav, -1)}

```

Bộ huấn luyện: `uavsim/rl/ppo.py`; cấu hình nhiệm vụ và đánh giá: `experiments/missions.py`; chạy: `experiments/run.py`.
