# Báo cáo: Hạ cánh xuống bãi đáp trong tầm nhìn

*Tạo tự động bởi `experiments/run.py --task land` ngày 2026-12-16 15:58. Mọi số liệu dưới đây lấy từ lần chạy này (`eval.json`, `train_log.csv`).*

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
- Cảm biến: pad, lidar3d; hành động 4 chiều (tiến, trái, yaw, lên/xuống).
- Quan sát đưa vào mạng: proprio, pad_est, pad_close, pad_known, prev_action, motion_hist, lidar3d (110 số).
- Mạng: MLP [256, 256] tanh, một mạng actor-critic cho mỗi nhóm {agent: agent [0]}.
- PPO: gamma 0.99, lambda 0.95, lr 0.0003 (giảm tuyến tính tới 0.08x), clip 0.2, 4 epoch × 4 minibatch, horizon 64, 256 env song song.
- Phần cứng: Tesla T4, torch 2.14.1+cu130. Huấn luyện 50.2 phút = 3.82 triệu agent-bước (233 lần cập nhật), cả quy trình 56.5 phút.

## 3. Huấn luyện

![đường cong huấn luyện](curves.png)

Trung bình 23 lần cập nhật cuối (episode kết thúc trong lúc huấn luyện, hành động ngẫu nhiên có nhiễu): thành công 97.1%, va chạm 2.6%, hết giờ 0.1%.

## 4. Đánh giá (chính sách tất định, thế giới mới, hạt giống khác)

64 env × 2 lượt = 128 episode mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện. Cỡ mẫu nhỏ: chênh dưới ~7 điểm phần trăm là nhiễu.

| đối tượng | thành công | va chạm | hết giờ | thời gian (s) | sai số tâm (m) | action rate | att rate (°/s) | yaw rate (°/s) | góc nghiêng (°) |
|---|---|---|---|---|---|---|---|---|---|
| đã huấn luyện | 96.9% | 3.1% | 0.0% | 5.3 | 0.3 | 0.2 | 45.6 | 8.5 | 17.1 |
| random | 0.0% | 95.3% | 3.9% | – | – | 0.4 | 93.0 | 16.3 | 20.4 |
| scripted_lander (viết tay) | 72.7% | 24.2% | 0.0% | 8.6 | 0.2 | 0.0 | 30.7 | 4.2 | 14.0 |

| đối tượng | trúng thân | trúng tán | chạm đất lỗi | vh chạm (m/s) | vz chạm (m/s) | term action | term att (°/s) | term yaw (°/s) |
|---|---|---|---|---|---|---|---|---|
| đã huấn luyện | 3.1% | 0.0% | 0.0% | 0.2 | 1.3 | 0.1 | 30.6 | 3.6 |
| random | 18.0% | 77.3% | 0.8% | – | – | 0.4 | 86.5 | 15.0 |
| scripted_lander (viết tay) | 6.2% | 18.0% | 3.1% | 0.1 | 0.6 | 0.0 | 5.0 | 0.1 |

## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới riêng)

**khởi tạo (chưa huấn luyện)** (282 khung hình; 40 s mô phỏng; uav_0: còn bay khi hết đoạn ghi)

![khởi tạo (chưa huấn luyện)](gifs/stage_000.gif)

**25% thời gian huấn luyện** (68 khung hình; 6 s mô phỏng; uav_0: thành công)

![25% thời gian huấn luyện](gifs/stage_025.gif)

**50%** (59 khung hình; 5 s mô phỏng; uav_0: thành công)

![50%](gifs/stage_050.gif)

**kết thúc** (58 khung hình; 5 s mô phỏng; uav_0: thành công)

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
        self._smooth_s = 0.0

    def set_progress(self, frac: float):
        """Two-stage curriculum: Phase 1 learns fast landing; Phase 2 (0.40 -> 0.85) ramps tree safety, soft flare & smoothness."""
        self._smooth_s = max(0.0, min(1.0, (float(frac) - 0.40) / 0.45))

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
        self._trunk_c, self._crown_c = z(E, D), z(E, D)
        self._pv = z(E, D, 3)
        self._vh, self._vz = z(E, D), z(E, D)
        self.hist = z(E, D, self.c.hist_len, 10)
        self._prev_frame = z(E, D, 10)
        self._succ, self._touch, self._landed, self._crash, self._collided, self._bad_touch = (z(E, D, dt=torch.bool) for _ in range(6))
        self.touch_dist = z(E, D)                                  # horizontal distance to the pad at touchdown (for reports)
        self.touch_vh = z(E, D)                                    # horizontal speed at touchdown (m/s)
        self.touch_vz = z(E, D)                                    # vertical speed magnitude at touchdown (m/s)
        self._range = env.sensor_cfg.pad_range

    def obs_spec(self):
        return {
            "pad_est": _spec((3,), -1.5, 1.5),
            "pad_close": _spec((3,), -1.0, 1.0),
            "pad_known": _spec((1,), 0.0, 1.0),
            "prev_action": _spec((4,), -1.0, 1.0),
            "motion_hist": _spec((self.c.hist_len * 10,), -3.0, 3.0),
        }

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
        self._succ, self._touch, self._landed, self._crash, self._bad_touch = (a & ~mm for a in (self._succ, self._touch, self._landed, self._crash, self._bad_touch))
        self._geometry()
        self.prev3 = torch.where(mm, self.dist3, self.prev3)
        self._pv = torch.where(mm[..., None], torch.zeros_like(self._pv), self._pv)
        self.hist = torch.where(mm[..., None, None], torch.zeros_like(self.hist), self.hist)
        self._prev_frame = torch.where(mm[..., None], self._kin_frame(), self._prev_frame)

    def _kin_frame(self):
        sim, env = self.env.sim, self.env
        vb = torch.cat([env.body_xy(sim.vel[..., :2]) / 10.0, sim.vel[..., 2:] / 5.0], -1)
        att = torch.stack([sim.pitch / 0.7, sim.roll / 0.7, sim.rates[..., 2] / 2.0], -1)
        return torch.cat([vb, att, env.last_action], -1).clamp(-3.0, 3.0)

    def _geometry(self):
        sim = self.env.sim
        pad = sim.pads[:, 0][:, None, :]
        self.agl = sim.pos[..., 2] - sim.world.ground(sim.pos[..., 0], sim.pos[..., 1])[0]
        self.dh = (sim.pos[..., :2] - pad[..., :2]).norm(dim=-1)
        self.dist3 = (sim.pos - (pad + torch.tensor([0.0, 0.0, 0.3], device=pad.device))).norm(dim=-1)
        self._trunk_c, self._crown_c = sim.world.clearance(sim.pos[..., 0], sim.pos[..., 1], sim.pos[..., 2])

    def observe(self):
        return {
            "pad_est": self.tracker.rel_body(self._range),
            "pad_close": self.tracker.rel_body_close(self.c.pad_close_scale),
            "pad_known": self.tracker.known[..., None].float(),
            "prev_action": self.env.last_action,
            "motion_hist": self.hist.flatten(2),
        }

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
        self._bad_touch |= (touch & ~good)
        self._succ |= good
        self.touch_dist = torch.where(touch, self.dh, self.touch_dist)
        self.touch_vh = torch.where(touch, hs, self.touch_vh)
        self.touch_vz = torch.where(touch, vs, self.touch_vz)
        self._vh = self.env.sim.vel[..., :2].norm(dim=-1)
        self._vz = self.env.sim.vel[..., 2]
        self._pv = self.env.sim.vel.clone()
        self.hist = torch.cat([self._prev_frame.unsqueeze(2), self.hist[:, :, :-1, :]], dim=2)
        self._prev_frame = self._kin_frame()

    def smooth_weight(self):
        """Per-agent weight for CAPS policy smoothness: relaxed near trees (agile dodging), strong in terminal landing zone."""
        obs_near = torch.maximum(((2.8 - self._trunk_c) / 2.2).clamp(0.0, 1.0), ((1.35 - self._crown_c) / 0.35).clamp(0.0, 1.0))
        term_zone = ((self.agl < 4.0) & (self.dh < 3.5)).float() * (1.0 - obs_near)
        s = self._smooth_s
        base = (0.35 + 0.15 * s) * (1.0 - 0.70 * obs_near) + 0.15 * obs_near
        return base + (0.65 + 1.50 * s) * term_zone

    def reward(self):
        c, env, s = self.c, self.env, self._smooth_s
        lerp = lambda a, b: a + s * (b - a)
        prog = self.prev3 - self.dist3
        self.prev3 = self.dist3
        # Phase 1 keeps standard touchdown speed guard; Phase 2 smoothly activates altitude-dependent soft flare funnel (4.5 m -> touch_agl)
        near_g = (self.agl < 3.0).float()
        too_fast_v_base = (-self._vz - c.max_vspeed).clamp(min=0.0, max=3.0) * near_g
        too_fast_h_base = (self._vh - c.max_hspeed).clamp(min=0.0, max=4.0) * near_g
        z_frac = ((self.agl - c.touch_agl) / max(4.5 - c.touch_agl, 0.5)).clamp(0.0, 1.0)
        vz_cap = 0.75 + 1.85 * z_frac                                          # 2.6 m/s at 4.5 m -> 0.75 m/s at touchdown
        vh_cap = 0.55 + 2.65 * z_frac                                          # 3.2 m/s at 4.5 m -> 0.55 m/s at touchdown
        funnel_v = (-self._vz - vz_cap).clamp(min=0.0, max=3.0) * (self.agl < 4.5).float()
        funnel_h = (self._vh - vh_cap).clamp(min=0.0, max=4.0) * ((self.agl < 4.5) & (self.dh < 5.0)).float()
        offpad_low = (2.5 - self.agl).clamp(min=0.0) * (self.dh > c.pad_r).float()
        center_funnel = self.dh.clamp(max=4.0) * ((4.0 - self.agl).clamp(min=0.0) / 4.0)
        # Non-saturating convex obstacle barrier (normalized to exact contact boundary for both trunk and crown)
        trunk_span = max(c.tree_trunk_margin - env.cfg.uav_r, 0.2)
        crown_span = max(c.tree_crown_margin - 1.0, 0.1)
        u_trunk = ((c.tree_trunk_margin - self._trunk_c) / trunk_span).clamp(min=0.0, max=1.5)
        u_crown = ((c.tree_crown_margin - self._crown_c) / crown_span).clamp(min=0.0, max=1.5)
        tree_pen = (u_trunk + 2.0 * u_trunk.pow(2)) + (u_crown + 2.0 * u_crown.pow(2))
        # Obstacle-aware & phase-aware smoothness modulation: relax cruise smoothness near trees, tighten in landing zone
        obs_near = torch.maximum(((2.8 - self._trunk_c) / 2.2).clamp(0.0, 1.0), ((1.35 - self._crown_c) / 0.35).clamp(0.0, 1.0))
        free_w = 1.0 - 0.85 * obs_near
        term_zone = ((self.agl < 4.0) & (self.dh < 3.5)).float() * (1.0 - obs_near)
        on_pad_zone = ((self.agl < 3.5) & (self.dh < 1.0)).float() * (1.0 - obs_near)
        da = (env.raw_action - env.prev_action).pow(2).sum(dim=-1).clamp(max=4.0) * (env.steps > 0)[:, None].float()
        att_rate = env.sim.rates[..., :2].pow(2).sum(dim=-1).clamp(max=4.0)
        yaw_pen = env.sim.rates[..., 2].pow(2).clamp(max=4.0)
        yaw_cmd2 = env.raw_action[..., 2].pow(2) * term_zone
        vh_term2 = self._vh.pow(2).clamp(max=4.0) * on_pad_zone
        tilt2 = env.sim.pitch.pow(2) + env.sim.roll.pow(2)
        near_pad = ((self.agl < 3.5) & (self.dh < 3.5)).float()
        tilt_pen = tilt2 * near_pad
        center = (0.5 * (1.0 - self.dh / c.pad_r).clamp(min=0.0) + 0.5 * torch.exp(-self.dh / 0.35)) * self._landed.float()
        soft_touch = (1.0 - self.touch_vz / c.max_vspeed).clamp(min=0.0) * (1.0 - self.touch_vh / c.max_hspeed).clamp(min=0.0) * self._landed.float()
        crash_pen = torch.where(self._collided, torch.full_like(prog, lerp(c.crash, c.crash_tree_final)), torch.full_like(prog, c.crash))
        return (
            prog
            - c.w_vspeed * too_fast_v_base
            - (s * c.w_vspeed_final) * funnel_v
            - c.w_hspeed * too_fast_h_base
            - (s * c.w_hspeed_final) * funnel_h
            - c.w_offpad_low * offpad_low
            - lerp(c.w_center_approach, c.w_center_approach_final) * center_funnel
            - (lerp(c.w_action_rate, c.w_action_rate_final) * free_w + s * c.w_term_action_rate_final * term_zone) * da
            - (lerp(c.w_att_rate, c.w_att_rate_final) * free_w + s * c.w_term_att_rate_final * term_zone) * att_rate
            - (lerp(c.w_yaw_rate, c.w_yaw_rate_final) * free_w + s * c.w_term_yaw_rate_final * term_zone) * yaw_pen
            - (s * c.w_term_yaw_cmd_final) * yaw_cmd2
            - (s * c.w_term_vh_final) * vh_term2
            - lerp(c.w_tilt, c.w_tilt_final) * tilt_pen
            - (s * c.w_cruise_tilt_final * free_w) * tilt2
            - c.w_tree_clear * tree_pen
            + c.bonus * self._landed
            + c.center_bonus * center
            + c.soft_touch_bonus * soft_touch
            - crash_pen * self._crash * (~self._landed)
            - lerp(c.time_penalty, c.time_penalty_final)
        )

    def terminated(self):
        return self._touch

    def success(self):
        return self._succ

    def markers(self):
        return {"pad": self.env.sim.pads[:, :1].expand(-1, self.env.cfg.n_uav, -1)}

```

Bộ huấn luyện: `uavsim/rl/ppo.py`; cấu hình nhiệm vụ và đánh giá: `experiments/missions.py`; chạy: `experiments/run.py`.
