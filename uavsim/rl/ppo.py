"""PPO (clipped, GAE) written directly against the batched torch `UAVEnv`: observations, actions and rewards never leave the device, so one
rollout step advances E envs x D agents at once. One network per *group* of agents (a group is a set of agent indices of the env):
  {"agent": [0, 1, 2]}                 parameter sharing (all agents are interchangeable, e.g. team search)
  {"pursuer": [0], "evader": [1]}      one network per role, trained simultaneously against each other (a competitive game)
Episode bookkeeping follows the env's conventions: an agent that terminated stops producing training data (its later steps are masked
out), an env that ran out of time bootstraps from V(final_obs), and GAE never crosses an episode boundary.
Needs UAVEnv(auto_reset=True).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HP = dict(gamma=0.99, lam=0.95, lr=3e-4, lr_final=0.08, lr_schedule="cosine", epochs=4, minibatches=4, clip=0.2, ent=0.0, vf=0.5, max_grad=0.5,
          horizon=64, hidden=(256, 256), init_log_std=-0.5, min_log_std=-2.8, max_log_std=-0.35, end_max_log_std=-1.95, std_anneal=True,
          std_anneal_start=0.45, lidar_prox_scale=3.5, ego_survey=False, dual_survey=False, caps_t=0.15, caps_s=0.10, caps_eps=0.05,
          squash=True, norm_obs=True, norm_rew=True, clip_v=True, target_kl=0.03,
          caps_survey_scale=1.0, progress_start=0.0, bc_policy=None, bc_rollouts=0, bc_epochs=12, bc_lr=1e-3, bc_noise=0.05,
          bc_log_std_s=-1.35, bc_log_std_l=-1.55, critic_warmup=0, freeze_land=False)


class RunningNorm:
    """Welford online mean/variance normaliser (updated during rollouts, frozen during evaluation)."""

    def __init__(self, shape, device="cpu", clip=5.0, eps=1e-8):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        self.count = 1e-4
        self.clip, self.eps = float(clip), float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        flat = x.reshape(-1, *self.mean.shape).float()
        n = flat.shape[0]
        if n == 0:
            return
        bm = flat.mean(0)
        bv = flat.var(0, unbiased=False)
        delta = bm - self.mean
        tot = self.count + n
        self.mean = self.mean + delta * (n / tot)
        m_a = self.var * self.count
        m_b = bv * n
        m2 = m_a + m_b + delta.pow(2) * (self.count * n / tot)
        self.var = (m2 / tot).clamp(min=1e-6)
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)

    def scale_only(self, x: torch.Tensor) -> torch.Tensor:
        return (x / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)

    def state_dict(self):
        return dict(mean=self.mean.cpu(), var=self.var.cpu(), count=self.count)

    def load_state_dict(self, d, device):
        self.mean = d["mean"].to(device)
        self.var = d["var"].to(device)
        self.count = float(d["count"])


def _mlp(n_in, hidden, n_out, last_gain):
    layers, d = [], n_in
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]; d = h
    lin = nn.Linear(d, n_out)
    nn.init.orthogonal_(lin.weight, last_gain); nn.init.zeros_(lin.bias)
    return nn.Sequential(*layers, lin)


class ActorCritic(nn.Module):
    def __init__(self, n_in, n_act, hidden=(256, 256), init_log_std=-0.5, min_log_std=-2.5, max_log_std=0.0, squash=True):
        super().__init__()
        self.pi, self.v = _mlp(n_in, hidden, n_act, 0.01), _mlp(n_in, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((n_act,), float(init_log_std)))
        self.min_log_std, self.max_log_std, self.squash = float(min_log_std), float(max_log_std), bool(squash)

    def _dist_params(self, x):
        raw = self.pi(x)
        mean = 4.0 * torch.tanh(raw / 4.0) if self.squash else raw
        log_std = self.log_std.clamp(self.min_log_std, self.max_log_std)
        return mean, log_std, log_std.exp()

    def value(self, x):
        return self.v(x).squeeze(-1)

    def logp(self, x, u):
        mean, log_std, std = self._dist_params(x)
        lp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        if self.squash:
            # exact numerically stable log |det d(tanh u)/du| = sum log(1 - tanh(u)^2)
            lp = lp - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        ent = (log_std + 0.5 + 0.5 * math.log(2 * math.pi)).sum().expand_as(lp)
        return lp, ent

    def det_action(self, x):
        mean, _, _ = self._dist_params(x)
        return torch.tanh(mean) if self.squash else mean.clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        mean, _, std = self._dist_params(x)
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        act = torch.tanh(u) if self.squash else u.clamp(-1.0, 1.0)
        return act, u, self.logp(x, u)[0], self.value(x)


class DualActorCritic(nn.Module):
    """Phase-gated two-branch actor-critic for survey-then-land: routes `pad_known == 0` samples to a dedicated survey policy/critic
    (using ego-centric map & frontier features) and `pad_known == 1` samples to a dedicated landing policy/critic (using only pad & flight
    features, zero gradient interference from survey). Gating depends strictly on `obs["pad_known"]` (at `mode_col`)."""

    def __init__(self, survey_cols, land_cols, mode_col: int, n_act: int, hidden=(256, 256),
                 init_log_std=-0.5, min_log_std=-2.5, max_log_std=0.0, squash=True):
        super().__init__()
        self.register_buffer("s_idx", torch.as_tensor(survey_cols, dtype=torch.long))
        self.register_buffer("l_idx", torch.as_tensor(land_cols, dtype=torch.long))
        self.mode_col = int(mode_col)
        self.pi_s, self.v_s = _mlp(len(survey_cols), hidden, n_act, 0.01), _mlp(len(survey_cols), hidden, 1, 1.0)
        self.pi_l, self.v_l = _mlp(len(land_cols), hidden, n_act, 0.01), _mlp(len(land_cols), hidden, 1, 1.0)
        self.log_std_s = nn.Parameter(torch.full((n_act,), float(init_log_std)))
        self.log_std_l = nn.Parameter(torch.full((n_act,), float(init_log_std)))
        self.min_log_std, self.max_log_std, self.squash = float(min_log_std), float(max_log_std), bool(squash)

    @property
    def log_std(self):
        return 0.5 * (self.log_std_s + self.log_std_l)

    def _dist_params(self, x):
        is_l = x[..., self.mode_col] > 0.5
        raw_s = self.pi_s(x.index_select(-1, self.s_idx))
        raw_l = self.pi_l(x.index_select(-1, self.l_idx))
        raw = torch.where(is_l[..., None], raw_l, raw_s)
        mean = 4.0 * torch.tanh(raw / 4.0) if self.squash else raw
        ls_s = self.log_std_s.clamp(self.min_log_std, self.max_log_std)
        ls_l = self.log_std_l.clamp(self.min_log_std, self.max_log_std)
        log_std = torch.where(is_l[..., None], ls_l, ls_s)
        return mean, log_std, log_std.exp()

    def value(self, x):
        is_l = x[..., self.mode_col] > 0.5
        vs = self.v_s(x.index_select(-1, self.s_idx)).squeeze(-1)
        vl = self.v_l(x.index_select(-1, self.l_idx)).squeeze(-1)
        return torch.where(is_l, vl, vs)

    def logp(self, x, u):
        mean, log_std, std = self._dist_params(x)
        lp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        if self.squash:
            lp = lp - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        ent = (log_std + 0.5 + 0.5 * math.log(2 * math.pi)).sum(-1)
        return lp, ent

    def det_action(self, x):
        mean, _, _ = self._dist_params(x)
        return torch.tanh(mean) if self.squash else mean.clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        mean, _, std = self._dist_params(x)
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        act = torch.tanh(u) if self.squash else u.clamp(-1.0, 1.0)
        return act, u, self.logp(x, u)[0], self.value(x)


class Encoder:
    """obs dict -> flat float tensor (E, D, F). Each key is scaled to about [-1, 1] by its spec bounds, or by `scale[key]` (divisors,
    centred on 0) where the bounds are too loose to be informative (proprio). Lidar range keys can optionally use nonlinear proximity
    encoding `prox(r) = (exp(-r / s) - exp(-hi / s)) / (1 - exp(-hi / s))` to amplify near-obstacle resolution.
    When `ego_survey=True` and `visited`/`pos`/`heading` are present, replaces the raw world-frame `visited` grid with a compact
    body-frame ego-centric unvisited representation (7x7 local + 5x5 global maps, nearest/CoM frontier vectors, 8 directional sector
    densities, 4 body-frame wall distances, and horizon-levelled pad_est/pad_close) computed purely from `obs`."""

    def __init__(self, spec, keys, scale=None, device="cpu", lidar_prox_scale=0.0, ego_survey=False):
        self.keys, self.parts, self.dim = list(keys), [], 0
        self.spec, self.scale, self.device = spec, scale, device
        self.lidar_prox_scale = float(lidar_prox_scale or 0.0)
        self.ego_survey = bool(ego_survey and {"visited", "pos", "heading"} <= set(keys))
        self.mode_col = None
        self.survey_cols, self.land_cols = [], []
        self._ego_grid = None
        if self.ego_survey:
            g = int(round(math.sqrt(int(np.prod(spec["visited"]["shape"])))))
            ax = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) / g * 2.0 - 1.0
            gx, gy = torch.meshgrid(ax, ax, indexing="xy")
            self._cell_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)                     # (G^2, 2) in [-1, 1]
            self._g = g
            # Local (7x7 covering +-0.60 domain = +-60 m) and global (5x5 covering +-1.60 domain = +-160 m) body-frame sample offsets
            la = torch.linspace(-0.60, 0.60, 7, device=device)
            lx, ly = torch.meshgrid(la, la, indexing="xy")
            self._loc_b = torch.stack([lx.reshape(-1), ly.reshape(-1)], -1)                       # (49, 2)
            ga = torch.linspace(-1.60, 1.60, 5, device=device)
            gx2, gy2 = torch.meshgrid(ga, ga, indexing="xy")
            self._glo_b = torch.stack([gx2.reshape(-1), gy2.reshape(-1)], -1)                     # (25, 2)
            self._has_pad = ("pad_est" in spec) and ("proprio" in spec)
            self._pad_close_ratio = float(np.max(spec["pad"]["high"])) / 5.0 if "pad" in spec else 8.0
            self._ego_spatial_dim = 49 + 25 + 3 + 3 + 1 + 8 + 4
            self._ego_dim = self._ego_spatial_dim + (6 if self._has_pad else 0)
        for k in keys:
            sp = spec[k]
            n = int(np.prod(sp["shape"]))
            start = self.dim
            if self.ego_survey and k == "visited":
                self.parts.append((k, "ego_visited"))
                self.survey_cols.extend(range(start, start + self._ego_spatial_dim))
                if self._has_pad:
                    self.land_cols.extend(range(start + self._ego_spatial_dim, start + self._ego_dim))
                self.dim += self._ego_dim
                continue
            if self.ego_survey and k == "pad_known":
                self.mode_col = start
                self.parts.append((k, "lin", torch.zeros(n, dtype=torch.float32, device=device), torch.ones(n, dtype=torch.float32, device=device)))
                self.land_cols.extend(range(start, start + n))
                self.dim += n
                continue
            if self.lidar_prox_scale > 0.0 and k in ("lidar2d", "lidar3d"):
                hi = float(np.max(sp["high"]))
                base = math.exp(-hi / self.lidar_prox_scale)
                self.parts.append((k, "prox", self.lidar_prox_scale, base, 1.0 - base))
            elif scale and k in scale:
                mid, half = np.zeros(n), np.broadcast_to(np.asarray(scale[k], float), (n,))
                self.parts.append((k, "lin", torch.tensor(mid, dtype=torch.float32, device=device), torch.tensor(half, dtype=torch.float32, device=device)))
            else:
                lo, hi = (np.broadcast_to(np.asarray(sp[b], float), sp["shape"]).reshape(-1) for b in ("low", "high"))
                mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
                self.parts.append((k, "lin", torch.tensor(mid, dtype=torch.float32, device=device), torch.tensor(half, dtype=torch.float32, device=device)))
            if k in ("pos", "heading"):
                self.survey_cols.extend(range(start, start + n))
            elif k in ("pad_est", "pad_close", "pad_known", "pad", "pad_seen"):
                self.land_cols.extend(range(start, start + n))
            else:
                self.survey_cols.extend(range(start, start + n))
                self.land_cols.extend(range(start, start + n))
            self.dim += n

    def _ego_features(self, obs):
        vis = obs["visited"].float().flatten(2)                                                   # (E, D, G^2)
        E, D, M = vis.shape
        N, g = E * D, self._g
        unvis = (1.0 - vis).clamp(0.0, 1.0)                                                       # (E, D, G^2)
        pos = obs["pos"].float().reshape(N, 2)                                                    # (N, 2) in [-1, 1]
        hd = obs["heading"].float().reshape(N, 2)                                                 # (N, 2) = (cos, sin)
        hx, hy = hd[:, 0:1], hd[:, 1:2]                                                           # (N, 1)

        img = unvis.reshape(N, 1, g, g)
        def sample_body(pts, side):
            bx, by = pts[:, 0][None, :], pts[:, 1][None, :]                                       # (1, K)
            wx = pos[:, 0:1] + hx * bx - hy * by
            wy = pos[:, 1:2] + hy * bx + hx * by
            grid = torch.stack([wx, wy], -1).reshape(N, side, side, 2)
            return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False).reshape(N, -1)

        loc_map = sample_body(self._loc_b, 7)                                                     # (N, 49)
        glo_map = sample_body(self._glo_b, 5)                                                     # (N, 25)

        # Body-frame vectors to every grid cell center
        dx = self._cell_xy[None, :, 0] - pos[:, 0:1]                                              # (N, G^2)
        dy = self._cell_xy[None, :, 1] - pos[:, 1:2]
        bx = hx * dx + hy * dy
        by = -hy * dx + hx * dy
        dist = torch.hypot(bx, by).clamp(min=1e-4)
        uf = unvis.reshape(N, M)
        has_u = (uf > 0.5)
        any_u = has_u.any(-1, keepdim=True).float()
        # Nearest unvisited cell in body frame
        d_masked = torch.where(has_u, dist, torch.full_like(dist, 1e6))
        j_min = d_masked.argmin(-1, keepdim=True)
        nbx = bx.gather(1, j_min); nby = by.gather(1, j_min); nd = dist.gather(1, j_min)
        near_vec = torch.cat([nbx / nd, nby / nd, (nd / 2.0).clamp(0.0, 1.5)], -1) * any_u         # (N, 3)
        # Unvisited center-of-mass in body frame
        usum = uf.sum(-1, keepdim=True).clamp(min=1e-6)
        cbx = (bx * uf).sum(-1, keepdim=True) / usum
        cby = (by * uf).sum(-1, keepdim=True) / usum
        cd = torch.hypot(cbx, cby).clamp(min=1e-4)
        com_vec = torch.cat([cbx / cd, cby / cd, (cd / 2.0).clamp(0.0, 1.5)], -1) * any_u          # (N, 3)
        u_frac = uf.mean(-1, keepdim=True)                                                        # (N, 1)
        # 8 body-frame 45-degree directional sectors (inverse-distance weighted unvisited density)
        ang = torch.atan2(by, bx)                                                                 # [-pi, pi], 0 = ahead
        sec_idx = (((ang + math.pi / 8.0) / (math.pi / 4.0)).floor().long() % 8)                  # 0 = front, 2 = left, 4 = back, 6 = right
        w_cell = uf / (0.25 + dist)
        sec = torch.zeros(N, 8, device=vis.device, dtype=torch.float32)
        sec.scatter_add_(1, sec_idx, w_cell)
        sec = (sec / 30.0).clamp(0.0, 2.0)                                                        # (N, 8)
        # Exact distance to domain walls [-1, 1]^2 along body +x, -x, +y, -y
        dirs = torch.stack([
            torch.cat([hx, hy], -1),
            torch.cat([-hx, -hy], -1),
            torch.cat([-hy, hx], -1),
            torch.cat([hy, -hx], -1),
        ], 1)                                                                                     # (N, 4, 2)
        p_exp = pos[:, None, :].expand_as(dirs)
        eps = 1e-6
        tx = torch.where(dirs[..., 0] > eps, (1.0 - p_exp[..., 0]) / dirs[..., 0].clamp(min=eps),
                         torch.where(dirs[..., 0] < -eps, (-1.0 - p_exp[..., 0]) / dirs[..., 0].clamp(max=-eps), torch.full_like(dirs[..., 0], 4.0)))
        ty = torch.where(dirs[..., 1] > eps, (1.0 - p_exp[..., 1]) / dirs[..., 1].clamp(min=eps),
                         torch.where(dirs[..., 1] < -eps, (-1.0 - p_exp[..., 1]) / dirs[..., 1].clamp(max=-eps), torch.full_like(dirs[..., 1], 4.0)))
        walls = (torch.minimum(tx, ty).clamp(0.0, 2.0) / 2.0)                                     # (N, 4) in [0, 1]

        parts = [loc_map, glo_map, near_vec, com_vec, u_frac, sec, walls]
        if self._has_pad:
            # Horizon-levelled pad_est (removes pitch/roll coupling at high altitude using proprio pitch & roll)
            prop = obs["proprio"].float().reshape(N, -1)
            th, ph = prop[:, 3], prop[:, 4]
            cy, sy, cx, sx = torch.cos(th), torch.sin(th), torch.cos(ph), torch.sin(ph)
            pe = obs["pad_est"].float().reshape(N, 3)
            lx_p = cy * pe[:, 0] + sy * sx * pe[:, 1] + sy * cx * pe[:, 2]
            ly_p = cx * pe[:, 1] - sx * pe[:, 2]
            lz_p = -sy * pe[:, 0] + cy * sx * pe[:, 1] + cy * cx * pe[:, 2]
            pe_lvl = torch.stack([lx_p, ly_p, lz_p], -1)
            pc_lvl = torch.tanh(pe_lvl * self._pad_close_ratio)
            parts += [(pe_lvl / 1.5).clamp(-3.0, 3.0), pc_lvl]
        return torch.cat(parts, -1).reshape(E, D, -1)

    def __call__(self, obs):
        chunks = []
        for p in self.parts:
            if p[1] == "ego_visited":
                chunks.append(self._ego_features(obs))
                continue
            x = obs[p[0]].float().flatten(2)
            if p[1] == "prox":
                _, _, sc, base, span = p
                chunks.append(((torch.exp(-x.clamp(min=0.0) / sc) - base) / max(span, 1e-6)).clamp(0.0, 1.0))
            else:
                _, _, mid, half = p
                chunks.append(((x - mid) / half).clamp(-3, 3))
        return torch.cat(chunks, -1)


class PPO:
    def __init__(self, env, groups: dict, keys, scale=None, **hp):
        assert env.auto_reset, "PPO needs UAVEnv(auto_reset=True)"
        self.env, self.hp = env, {**HP, **hp}
        self.dev = env.cfg.device
        self.enc = Encoder(env.obs_spec(), keys, scale, self.dev,
                           lidar_prox_scale=self.hp.get("lidar_prox_scale", 0.0),
                           ego_survey=self.hp.get("ego_survey", False))
        self.groups = {n: torch.tensor(i, device=self.dev, dtype=torch.long) for n, i in groups.items()}
        self.dual = bool(self.hp.get("dual_survey", False) and self.enc.mode_col is not None)
        def _make_net():
            if self.dual:
                return DualActorCritic(
                    self.enc.survey_cols, self.enc.land_cols, self.enc.mode_col, env.action_dim,
                    self.hp["hidden"], self.hp["init_log_std"], self.hp["min_log_std"], self.hp["max_log_std"], self.hp["squash"],
                ).to(self.dev)
            return ActorCritic(
                self.enc.dim, env.action_dim, self.hp["hidden"], self.hp["init_log_std"],
                self.hp["min_log_std"], self.hp["max_log_std"], self.hp["squash"],
            ).to(self.dev)
        self.nets = {n: _make_net() for n in groups}
        self.opts = {n: torch.optim.Adam(m.parameters(), lr=self.hp["lr"], eps=1e-5) for n, m in self.nets.items()}
        self.obs_norm = {n: RunningNorm((self.enc.dim,), self.dev, clip=5.0) for n in groups}
        self.obs_norm_l = {n: RunningNorm((self.enc.dim,), self.dev, clip=5.0) for n in groups} if self.dual else None
        self.rew_norm = {n: RunningNorm((1,), self.dev, clip=10.0) for n in groups}
        self._ret_run = {n: torch.zeros(env.cfg.n_env, len(idx), device=self.dev) for n, idx in self.groups.items()}
        self.obs, _ = env.reset()
        self.iteration, self.steps = 0, 0
        self.log = []

    def _norm_x(self, x, n, update=False):
        if not self.hp["norm_obs"]:
            return x
        if not self.dual:
            if update:
                self.obs_norm[n].update(x)
            return self.obs_norm[n].normalize(x)
        mc = self.enc.mode_col
        is_l = x[..., mc] > 0.5
        if update:
            if (~is_l).any():
                self.obs_norm[n].update(x[~is_l])
            if is_l.any() and not self.hp.get("freeze_land", False):
                self.obs_norm_l[n].update(x[is_l])
        xs = self.obs_norm[n].normalize(x)
        xl = self.obs_norm_l[n].normalize(x)
        xn = torch.where(is_l[..., None], xl, xs)
        xn[..., mc] = x[..., mc]
        return xn

    def init_land_from(self, path, log_std_l=-1.15, obs_count_cap=2e5, rew_count_cap=2e3):
        """Transfer a trained single-branch LandTask (v0.4.2) checkpoint into DualActorCritic's landing branch
        (`pi_l`, `v_l`, `obs_norm_l`, and `rew_norm` scale). Matching 110 input columns map 1-to-1; extra horizon-levelled
        pad columns start at 0 so the initial landing policy is bit-for-bit identical to the transferred LandTask policy."""
        assert self.dual, "init_land_from requires dual_survey=True"
        s = torch.load(path, map_location=self.dev)
        src_keys = list(s["keys"])
        # Build column offsets in source (land) and target (survey_land) encodings
        src_off, pos = {}, 0
        for k in src_keys:
            sz = int(np.prod(self.enc.spec[k]["shape"]))
            src_off[k] = (pos, sz)
            pos += sz
        tgt_off, pos = {}, 0
        for p in self.enc.parts:
            k = p[0]
            sz = self.enc._ego_dim if p[1] == "ego_visited" else int(np.prod(self.enc.spec[k]["shape"]))
            tgt_off[k] = (pos, sz)
            pos += sz
        l_col_to_local = {c: idx for idx, c in enumerate(self.enc.land_cols)}
        src_idx, tgt_raw_idx, tgt_loc_idx = [], [], []
        pad_known_pair = None
        for k in src_keys:
            s0, sz = src_off[k]
            t0, _ = tgt_off[k]
            for j in range(sz):
                src_idx.append(s0 + j)
                tgt_raw_idx.append(t0 + j)
                tgt_loc_idx.append(l_col_to_local[t0 + j])
                if k == "pad_known":
                    pad_known_pair = (s0 + j, l_col_to_local[t0 + j])
        src_i = torch.tensor(src_idx, dtype=torch.long, device=self.dev)
        tgt_ri = torch.tensor(tgt_raw_idx, dtype=torch.long, device=self.dev)
        tgt_li = torch.tensor(tgt_loc_idx, dtype=torch.long, device=self.dev)

        for n, net in self.nets.items():
            if n not in s["nets"]:
                continue
            sd = s["nets"][n]
            # Transfer obs_norm_l for matching columns
            pk_scale = 1.0
            if "obs_norm" in s and n in s["obs_norm"]:
                on = s["obs_norm"][n]
                sm = on["mean"].to(self.dev)
                sv = on["var"].to(self.dev)
                self.obs_norm_l[n].mean[tgt_ri] = sm[src_i]
                self.obs_norm_l[n].var[tgt_ri] = sv[src_i]
                self.obs_norm_l[n].count = min(float(on["count"]), float(obs_count_cap))
                if pad_known_pair is not None:
                    sk, _ = pad_known_pair
                    # In land_v0.4.2 pad_known==1 encodes to +1.0 then obs_norm; in dual mode mode_col stays unnormalised 1.0
                    pk_scale = float(((1.0 - sm[sk]) / torch.sqrt(sv[sk] + self.obs_norm_l[n].eps)).clamp(-5.0, 5.0).item())
            if "rew_norm" in s and n in s["rew_norm"]:
                rn = s["rew_norm"][n]
                self.rew_norm[n].mean.copy_(rn["mean"].to(self.dev))
                self.rew_norm[n].var.copy_(rn["var"].to(self.dev))
                self.rew_norm[n].count = min(float(rn["count"]), float(rew_count_cap))
            with torch.no_grad():
                for src_pref, dst_seq in (("pi", net.pi_l), ("v", net.v_l)):
                    w0 = sd[f"{src_pref}.0.weight"].to(self.dev)
                    b0 = sd[f"{src_pref}.0.bias"].to(self.dev)
                    dst_seq[0].weight.zero_()
                    dst_seq[0].weight[:, tgt_li] = w0[:, src_i]
                    if pad_known_pair is not None:
                        _, lk = pad_known_pair
                        dst_seq[0].weight[:, lk] *= pk_scale
                    dst_seq[0].bias.copy_(b0)
                    for layer_i in range(2, len(dst_seq), 2):
                        dst_seq[layer_i].weight.copy_(sd[f"{src_pref}.{layer_i}.weight"].to(self.dev))
                        dst_seq[layer_i].bias.copy_(sd[f"{src_pref}.{layer_i}.bias"].to(self.dev))
                net.log_std_l.fill_(float(log_std_l))

    def bc_warmstart(self, expert_fn, rollouts=16, epochs=12, lr=1e-3, noise_std=0.05, log_std_s=-1.35, log_std_l=-1.55, batch_size=2048):
        """Behavior-cloning warm-start from a reference policy (e.g. scripted_survey_lander) on the training env, using only `obs`.
        Collects consecutive rollouts with light DART state-perturbation noise (supervising on clean expert actions) so both phases
        (survey lanes and over-canopy vertical landing) are covered, then trains `pi_s` and `pi_l` with balanced MSE + CAPS."""
        env, T, hp = self.env, self.hp["horizon"], self.hp
        xs_buf = {n: [] for n in self.groups}
        us_buf = {n: [] for n in self.groups}
        self.obs, _ = env.reset()
        for n in self.groups:
            self._ret_run[n].zero_()
        with torch.no_grad():
            for _ in range(int(rollouts)):
                for _ in range(T):
                    x_raw = self.enc(self.obs)
                    a_clean = expert_fn(self.obs, env).clamp(-0.98, 0.98)
                    u_tgt = torch.atanh(a_clean) if hp["squash"] else a_clean
                    live = env.active.clone()
                    for n, idx in self.groups.items():
                        xn = self._norm_x(x_raw[:, idx], n, update=True)
                        m = live[:, idx].reshape(-1)
                        if m.any():
                            xs_buf[n].append(xn.reshape(-1, xn.shape[-1])[m])
                            us_buf[n].append(u_tgt[:, idx].reshape(-1, u_tgt.shape[-1])[m])
                    # Inject small action noise on half the envs during rollout so BC learns recovery from small off-lane drifts
                    if noise_std > 0.0:
                        half_m = (torch.arange(env.cfg.n_env, device=self.dev) % 2 == 1)[:, None, None]
                        a_exec = torch.where(half_m, (a_clean + noise_std * torch.randn_like(a_clean)).clamp(-1.0, 1.0), a_clean)
                    else:
                        a_exec = a_clean
                    self.obs, r, term, trunc, info = env.step(a_exec)
                    done = info["env_done"]
                    if hp["norm_rew"]:
                        for n, idx in self.groups.items():
                            rn_raw = r[:, idx]
                            self._ret_run[n] = self._ret_run[n] * hp["gamma"] + rn_raw
                            live_n = live[:, idx]
                            if live_n.any():
                                self.rew_norm[n].update(self._ret_run[n][live_n].unsqueeze(-1))
                            reset_m = term[:, idx] | done[:, None]
                            self._ret_run[n] = torch.where(reset_m, torch.zeros_like(self._ret_run[n]), self._ret_run[n])

        bc_stats = {}
        mc = self.enc.mode_col if self.dual else None
        for n, net in self.nets.items():
            X = torch.cat(xs_buf[n], 0)
            U = torch.cat(us_buf[n], 0)
            N = X.shape[0]
            if mc is not None:
                is_l = X[:, mc] > 0.5
                idx_s = (~is_l).nonzero().squeeze(1)
                idx_l = is_l.nonzero().squeeze(1)
                params = list(net.pi_s.parameters()) + list(net.pi_l.parameters())
            else:
                idx_s, idx_l = None, None
                params = list(net.pi.parameters())
            opt = torch.optim.Adam(params, lr=float(lr), eps=1e-5)
            last_s = last_l = 0.0
            n_steps = max(1, N // batch_size)
            for _ in range(int(epochs)):
                if mc is not None and len(idx_s) >= 32 and len(idx_l) >= 32:
                    half_b = max(32, batch_size // 2)
                    for _ in range(n_steps):
                        bs = idx_s[torch.randint(len(idx_s), (half_b,), device=self.dev)]
                        bl = idx_l[torch.randint(len(idx_l), (half_b,), device=self.dev)]
                        ms_pred, _, _ = net._dist_params(X[bs])
                        ml_pred, _, _ = net._dist_params(X[bl])
                        ls = F.mse_loss(ms_pred, U[bs])
                        ll = F.mse_loss(ml_pred, U[bl])
                        loss = ls + ll
                        opt.zero_grad(set_to_none=True); loss.backward()
                        nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                        last_s, last_l = float(ls.item()), float(ll.item())
                else:
                    perm = torch.randperm(N, device=self.dev)
                    for s0 in range(0, N, batch_size):
                        ii = perm[s0:s0 + batch_size]
                        pred, _, _ = net._dist_params(X[ii])
                        loss = F.mse_loss(pred, U[ii])
                        opt.zero_grad(set_to_none=True); loss.backward()
                        nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                        last_s = float(loss.item())
            with torch.no_grad():
                if self.dual:
                    net.log_std_s.fill_(float(log_std_s))
                    net.log_std_l.fill_(float(log_std_l))
                else:
                    net.log_std.fill_(float(log_std_s))
            bc_stats[n] = dict(samples=int(N), land_samples=int(len(idx_l)) if idx_l is not None else 0, mse_s=last_s, mse_l=last_l)
        self.obs, _ = env.reset()
        for n in self.groups:
            self._ret_run[n].zero_()
        return bc_stats

    def dagger(self, expert_fn, iterations=None, minutes=None, warm=6, expert_share=0.2, steps=128, epochs_per_iter=1.0, lr=1e-3, lr_final=1e-4,
               batch=8192, cap=1_200_000, land_weight=15.0, callback=None, minutes_done=0.0):
        """Imitation with dataset aggregation: the network flies (after `warm` iterations flown by the expert), the expert labels every visited
        state, and the policy is regressed on everything collected so far. Unlike plain behaviour cloning it learns to recover from its own
        mistakes. Every env is flown by the expert with probability `expert_share` per iteration. `warm=0` continues a trained network (its input
        normaliser stays fixed). The last metres weigh `land_weight` times more: there 0.1 m/s decides how soft the touchdown is."""
        env, hp, t0, it, log = self.env, self.hp, time.time() - 60.0 * minutes_done, 0, []
        assert len(self.groups) == 1, "dagger supports one agent group"
        (n, idx), = self.groups.items()
        net = self.nets[n]
        params = [p for k, p in net.named_parameters() if not k.startswith(("v", "log_std"))]
        opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
        half = torch.float16 if str(self.dev).startswith("cuda") else torch.float32
        X = torch.zeros(cap, self.enc.dim, dtype=half, device=self.dev)
        A = torch.zeros(cap, env.action_dim, dtype=half, device=self.dev)
        w = torch.tensor([3.0, 3.0, 0.5, 1.5][:env.action_dim], device=self.dev)
        S = torch.ones(cap, 1, dtype=half, device=self.dev)
        fill = ptr = 0
        self.obs, _ = env.reset()
        while (iterations is None or it < iterations) and (minutes is None or (time.time() - t0) / 60 < minutes):
            before = {k: v for k, v in env.outcomes.items() if k != "cause"}
            pilot = torch.rand(env.cfg.n_env, device=self.dev) < (1.0 if it < warm else expert_share)
            with torch.no_grad():
                for _ in range(steps):
                    x = self.enc(self.obs)
                    a_star = expert_fn(self.obs, env)
                    act = net.det_action(self._norm_x(x[:, idx], n, update=it < 3 * warm))
                    m = env.active[:, idx].reshape(-1)
                    xs, us = x[:, idx].reshape(-1, x.shape[-1])[m], a_star[:, idx].reshape(-1, a_star.shape[-1])[m]
                    j = (ptr + torch.arange(len(xs), device=self.dev)) % cap
                    X[j], A[j] = xs.to(half), us.to(half)
                    if hasattr(env.task, "tracker"):
                        low = env.task.tracker.known & (env.task.agl < 3.5) & (env.task.dh < 3.5)
                        S[j] = (1.0 + (land_weight - 1.0) * low[:, idx].reshape(-1)[m][:, None].float()).to(half)
                    ptr, fill = (ptr + len(xs)) % cap, min(cap, fill + len(xs))
                    self.obs, *_ = env.step(torch.where(pilot[:, None, None], a_star, act))
            frac = it / iterations if iterations else min(1.0, (time.time() - t0) / 60 / minutes)
            for g in opt.param_groups:
                g["lr"] = lr_final + 0.5 * (lr - lr_final) * (1 + math.cos(math.pi * frac))
            k, tot = max(1, min(400, int(epochs_per_iter * fill / batch))), 0.0
            for _ in range(k):
                j = torch.randint(fill, (min(batch, fill),), device=self.dev)
                loss = ((net.det_action(self._norm_x(X[j].float(), n)) - A[j].float()).pow(2) * w * S[j].float()).sum(-1).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                tot += loss.item()
            it += 1
            ep = {q: env.outcomes[q] - before[q] for q in before}
            e = max(ep["episodes"], 1)
            row = dict(iteration=it, minutes=(time.time() - t0) / 60, samples=fill, loss=tot / k, episodes=ep["episodes"],
                       success=ep["success"] / e, collision=ep["collision"] / e, truncated=ep["truncated"] / e)
            log.append(row)
            if callback:
                callback(self, row)
        self.obs, _ = env.reset()
        for g in self.groups:
            self._ret_run[g].zero_()
        return log

    # ---------------------------------------------------------------- acting
    def act(self, x, deterministic=False, update_norm=False):
        """x (E, D, F) -> actions (E, D, A) in [-1, 1], plus per-group (norm_x, raw_u, logp, value)."""
        E, D, _ = x.shape
        A = torch.zeros(E, D, self.env.action_dim, device=self.dev)
        extra = {}
        for n, idx in self.groups.items():
            xn = self._norm_x(x[:, idx], n, update=update_norm)
            act, u, lp, v = self.nets[n].act(xn, deterministic)
            A[:, idx] = act
            extra[n] = (xn, u, lp, v)
        return A.clamp(-1, 1), extra

    @torch.no_grad()
    def _values(self, x):
        return {n: self.nets[n].value(self._norm_x(x[:, idx], n, update=False)) for n, idx in self.groups.items()}

    # ---------------------------------------------------------------- rollout
    def collect(self):
        env, T, hp = self.env, self.hp["horizon"], self.hp
        buf = {n: {k: [] for k in ("x", "a", "lp", "v", "r", "raw_r", "live", "term", "vfin", "sw")} for n in self.groups}
        done_env_l = []
        before = {k: v for k, v in env.outcomes.items() if k != "cause"}
        sw_fn = getattr(env.task, "smooth_weight", None)
        for _ in range(T):
            x = self.enc(self.obs)
            act, extra = self.act(x, deterministic=False, update_norm=True)
            live = env.active.clone()
            sw_all = sw_fn() if sw_fn is not None else torch.ones_like(live, dtype=torch.float32)
            self.obs, r, term, trunc, info = env.step(act)
            done = info["env_done"]
            if done.any():
                vf = self._values(self.enc(info["final_obs"]))
            for n, idx in self.groups.items():
                b = buf[n]
                rn_raw = r[:, idx]
                if hp["norm_rew"]:
                    self._ret_run[n] = self._ret_run[n] * hp["gamma"] + rn_raw
                    live_n = live[:, idx]
                    if live_n.any():
                        self.rew_norm[n].update(self._ret_run[n][live_n].unsqueeze(-1))
                    rn = self.rew_norm[n].scale_only(rn_raw.unsqueeze(-1)).squeeze(-1)
                    reset_m = term[:, idx] | done[:, None]
                    self._ret_run[n] = torch.where(reset_m, torch.zeros_like(self._ret_run[n]), self._ret_run[n])
                else:
                    rn = rn_raw
                b["x"].append(extra[n][0]); b["a"].append(extra[n][1]); b["lp"].append(extra[n][2]); b["v"].append(extra[n][3])
                b["r"].append(rn); b["raw_r"].append(rn_raw); b["live"].append(live[:, idx]); b["term"].append(term[:, idx])
                b["sw"].append(sw_all[:, idx])
                b["vfin"].append(vf[n] * done[:, None] if done.any() else torch.zeros_like(rn))
            done_env_l.append(done)
        self.steps += T * env.cfg.n_env * env.cfg.n_uav
        last_x_raw = self.enc(self.obs)
        last_v = self._values(last_x_raw)
        done_env = torch.stack(done_env_l)                                                   # (T, E)
        out = {}
        for n, idx in self.groups.items():
            b = {k: torch.stack(v) for k, v in buf[n].items()}                              # (T, E, nA, ...)
            last_xn = self._norm_x(last_x_raw[:, idx], n, update=False)
            b["x_next"] = torch.cat([b["x"][1:], last_xn[None]], 0)
            nxt = torch.cat([b["v"][1:], last_v[n][None]], 0)
            boot = torch.where(done_env[..., None], b["vfin"], nxt)
            notterm = (~b["term"]).float()
            delta = b["r"] + hp["gamma"] * boot * notterm - b["v"]
            cont = notterm * (~done_env)[..., None].float()
            b["cont"] = cont
            adv, g = torch.zeros_like(delta), torch.zeros_like(delta[0])
            for t in reversed(range(T)):
                g = delta[t] + hp["gamma"] * hp["lam"] * cont[t] * g
                adv[t] = g
            b["adv"], b["ret"] = adv, adv + b["v"]
            out[n] = b
        after = {k: v for k, v in env.outcomes.items() if k != "cause"}
        self._episodes = {k: after[k] - before[k] for k in after}
        return out

    # ---------------------------------------------------------------- learning
    def update(self, data, critic_only=False):
        hp, stats = self.hp, {}
        for n, b in data.items():
            m = b["live"].reshape(-1)
            flat = {k: b[k].reshape(-1, *b[k].shape[3:])[m] for k in ("x", "x_next", "a", "lp", "adv", "ret", "v", "cont", "sw")}
            if m.sum() < 16:
                continue
            adv = flat["adv"]
            mc = self.enc.mode_col if self.dual else None
            if mc is not None:
                is_l_all = flat["x"][:, mc] > 0.5
                adv_n = torch.zeros_like(adv)
                for mm in (~is_l_all, is_l_all):
                    if mm.sum() >= 16:
                        am = adv[mm]
                        adv_n[mm] = (am - am.mean()) / (am.std() + 1e-8)
                flat["adv"] = adv_n
            else:
                flat["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
            N, mb = flat["x"].shape[0], max(1, flat["x"].shape[0] // hp["minibatches"])
            net, opt = self.nets[n], self.opts[n]
            caps_t, caps_s, caps_eps = float(hp.get("caps_t", 0.0)), float(hp.get("caps_s", 0.0)), float(hp.get("caps_eps", 0.05))
            caps_s_w = float(hp.get("caps_survey_scale", 1.0))
            pl = vl = kl = cf = en = 0.0; k = 0
            for _ in range(hp["epochs"]):
                perm = torch.randperm(N, device=self.dev)
                ep_kl = 0.0; ep_k = 0
                for s in range(0, N, mb):
                    i = perm[s:s + mb]
                    xi = flat["x"][i]
                    lp, ent = net.logp(xi, flat["a"][i])
                    log_r = lp - flat["lp"][i]
                    ratio = log_r.exp()
                    a = flat["adv"][i]
                    pg_vec = -torch.min(ratio * a, ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * a)
                    v = net.value(xi)
                    if hp["clip_v"]:
                        v_old = flat["v"][i]
                        v_clip = v_old + (v - v_old).clamp(-hp["clip"], hp["clip"])
                        vl_vec = 0.5 * torch.max((v - flat["ret"][i]) ** 2, (v_clip - flat["ret"][i]) ** 2)
                    else:
                        vl_vec = 0.5 * ((v - flat["ret"][i]) ** 2)
                    if mc is not None:
                        ml = xi[:, mc] > 0.5
                        ms = ~ml
                        pg = (pg_vec[ms].mean() if ms.sum() >= 8 else 0.0) + (pg_vec[ml].mean() if ml.sum() >= 8 else 0.0)
                        vloss = (vl_vec[ms].mean() if ms.sum() >= 8 else 0.0) + (vl_vec[ml].mean() if ml.sum() >= 8 else 0.0)
                        ent_term = (ent[ms].mean() if ms.sum() >= 8 else 0.0) + (ent[ml].mean() if ml.sum() >= 8 else 0.0)
                    else:
                        pg = pg_vec.mean()
                        vloss = vl_vec.mean()
                        ent_term = ent.mean()
                    caps_loss = 0.0
                    if caps_t > 0.0 or caps_s > 0.0:
                        mu = net.det_action(xi)
                        swi = flat["sw"][i]
                        if caps_t > 0.0:
                            ci = flat["cont"][i]
                            xn_i = flat["x_next"][i]
                            if mc is not None:
                                ci = ci * ((xn_i[:, mc] > 0.5) == ml).float()
                            mu_nxt = net.det_action(xn_i)
                            dt2 = (mu_nxt - mu).pow(2).sum(-1) * ci * swi
                            if mc is not None:
                                ct_s = (dt2[ms].sum() / ci[ms].sum().clamp(min=1.0)) if ms.sum() >= 8 else 0.0
                                ct_l = (dt2[ml].sum() / ci[ml].sum().clamp(min=1.0)) if ml.sum() >= 8 else 0.0
                                caps_loss = caps_loss + caps_t * (caps_s_w * ct_s + ct_l)
                            else:
                                caps_loss = caps_loss + caps_t * (dt2.sum() / ci.sum().clamp(min=1.0))
                        if caps_s > 0.0:
                            noise = caps_eps * torch.randn_like(xi)
                            if mc is not None:
                                noise[:, mc] = 0.0
                            mu_bar = net.det_action(xi + noise)
                            ds2 = (mu_bar - mu).pow(2).sum(-1) * swi
                            if mc is not None:
                                cs_s = ds2[ms].mean() if ms.sum() >= 8 else 0.0
                                cs_l = ds2[ml].mean() if ml.sum() >= 8 else 0.0
                                caps_loss = caps_loss + caps_s * (caps_s_w * cs_s + cs_l)
                            else:
                                caps_loss = caps_loss + caps_s * ds2.mean()
                    loss = (hp["vf"] * vloss) if critic_only else (pg + hp["vf"] * vloss - hp["ent"] * ent_term + caps_loss)
                    if not torch.is_tensor(loss):
                        continue
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), hp["max_grad"]); opt.step()
                    with torch.no_grad():
                        mb_kl = ((ratio - 1.0) - log_r).mean().item()
                        pl += float(pg.item() if torch.is_tensor(pg) else pg)
                        vl += float(vloss.item() if torch.is_tensor(vloss) else vloss)
                        kl += mb_kl; ep_kl += mb_kl; ep_k += 1
                        cf += ((ratio - 1).abs() > hp["clip"]).float().mean().item(); en += ent.mean().item(); k += 1
                if (not critic_only) and hp["target_kl"] and ep_k > 0 and (ep_kl / ep_k) > 1.5 * hp["target_kl"]:
                    break
            std_val = net.log_std.clamp(net.min_log_std, net.max_log_std).exp().mean().item()
            st_d = dict(policy_loss=pl / k, value_loss=vl / k, approx_kl=kl / k, clip_frac=cf / k, entropy=en / k,
                        std=std_val, live_frac=float(m.float().mean()))
            if self.dual:
                st_d["std_survey"] = net.log_std_s.clamp(net.min_log_std, net.max_log_std).exp().mean().item()
                st_d["std_land"] = net.log_std_l.clamp(net.min_log_std, net.max_log_std).exp().mean().item()
            stats[n] = st_d
        return stats

    def train(self, iterations=None, minutes=None, callback=None, lr_total=None, minutes_done=0.0):
        """Run until `iterations` or `minutes` is exhausted. lr decays linearly to lr*lr_final over `lr_total` iterations
        (default = iterations; with a time budget only, over an estimate refreshed every iteration).
        `minutes_done`: minutes of the budget already spent by an interrupted run, so that a resumed run continues its schedules."""
        t_start, hp = time.time() - 60.0 * minutes_done, self.hp
        while True:
            if iterations is not None and self.iteration >= iterations:
                break
            if minutes is not None and (time.time() - t_start) / 60 >= minutes:
                break
            if iterations is not None:
                frac = self.iteration / max(iterations, 1)
            else:
                frac = min(1.0, (time.time() - t_start) / 60 / minutes)
            if hp.get("lr_schedule") == "cosine":
                lr = hp["lr"] * (hp["lr_final"] + 0.5 * (1.0 - hp["lr_final"]) * (1.0 + math.cos(math.pi * frac)))
            else:
                lr = hp["lr"] * (1 - frac * (1 - hp["lr_final"]))
            if hp.get("std_anneal", False):
                st0 = float(hp.get("std_anneal_start", 0.0))
                sf = max(0.0, min(1.0, (frac - st0) / max(1.0 - st0, 1e-6)))
                cur_max = hp["max_log_std"] + 0.5 * (1.0 - math.cos(math.pi * sf)) * (hp["end_max_log_std"] - hp["max_log_std"])
                for m in self.nets.values():
                    m.max_log_std = float(cur_max)
            if hasattr(self.env.task, "set_progress"):
                p0 = float(hp.get("progress_start", 0.0))
                self.env.task.set_progress(p0 + (1.0 - p0) * frac)
            for o in self.opts.values():
                for g in o.param_groups:
                    g["lr"] = lr
            t0 = time.time()
            data = self.collect()
            sps = self.hp["horizon"] * self.env.cfg.n_env * self.env.cfg.n_uav / (time.time() - t0)
            stats = self.update(data, critic_only=(self.iteration < int(hp.get("critic_warmup", 0))))
            self.iteration += 1
            rew = {n: float((b["raw_r"] * b["live"]).sum() / b["live"].sum().clamp(min=1)) for n, b in data.items()}
            ep = self._episodes
            row = dict(iteration=self.iteration, steps=self.steps, minutes=(time.time() - t_start) / 60, lr=lr, sps=sps,
                       episodes=ep["episodes"], success=ep["success"] / max(ep["episodes"], 1), collision=ep["collision"] / max(ep["episodes"], 1),
                       truncated=ep["truncated"] / max(ep["episodes"], 1), **{f"reward_{n}": v for n, v in rew.items()},
                       **{f"{n}_{k}": v for n, s in stats.items() for k, v in s.items()})
            self.log.append(row)
            if callback:
                callback(self, row)
        return self.log

    # ---------------------------------------------------------------- persistence / evaluation
    def state(self):
        st = dict(nets={n: m.state_dict() for n, m in self.nets.items()},
                  obs_norm={n: r.state_dict() for n, r in self.obs_norm.items()},
                  rew_norm={n: r.state_dict() for n, r in self.rew_norm.items()},
                  hp={k: (list(v) if isinstance(v, tuple) else v) for k, v in self.hp.items()},
                  keys=self.enc.keys, groups={n: i.tolist() for n, i in self.groups.items()}, iteration=self.iteration, steps=self.steps)
        if self.obs_norm_l is not None:
            st["obs_norm_l"] = {n: r.state_dict() for n, r in self.obs_norm_l.items()}
        return st

    def save(self, path):
        torch.save(self.state(), path)

    def take_landing_from(self, path):
        """Replace the landing policy (`pi_l`, its noise and input normaliser) by the one of another checkpoint with the same observations."""
        assert self.dual, "take_landing_from requires dual_survey=True"
        s = torch.load(path, map_location=self.dev)
        assert list(s["keys"]) == list(self.enc.keys), "checkpoints must share observation keys"
        for n, m in self.nets.items():
            m.load_state_dict({k: v for k, v in s["nets"][n].items() if k.startswith(("pi_l", "log_std_l"))}, strict=False)
            self.obs_norm_l[n].load_state_dict(s["obs_norm_l"][n], self.dev)

    def freeze_landing(self, log_std=-2.8):
        """Keep the landing policy exactly as it is during `train` (its critic still learns): the reward pays for speed, which would harden it."""
        self.hp["freeze_land"] = True
        for m in self.nets.values():
            with torch.no_grad():
                m.log_std_l.fill_(log_std)
            for k, p in m.named_parameters():
                if k.startswith(("pi_l", "log_std_l")):
                    p.requires_grad_(False)

    def load(self, path):
        s = torch.load(path, map_location=self.dev)
        for n, m in self.nets.items():
            m.load_state_dict(s["nets"][n])
        if "obs_norm" in s:
            for n, r in self.obs_norm.items():
                if n in s["obs_norm"]:
                    r.load_state_dict(s["obs_norm"][n], self.dev)
        if self.obs_norm_l is not None:
            src_ol = s.get("obs_norm_l") or s.get("obs_norm") or {}
            for n, r in self.obs_norm_l.items():
                if n in src_ol:
                    r.load_state_dict(src_ol[n], self.dev)
        if "rew_norm" in s:
            for n, r in self.rew_norm.items():
                if n in s["rew_norm"]:
                    r.load_state_dict(s["rew_norm"][n], self.dev)
        if "hp" in s:
            saved_prox = float(s["hp"].get("lidar_prox_scale", 0.0))
            saved_ego = bool(s["hp"].get("ego_survey", False))
            if saved_prox != self.enc.lidar_prox_scale or saved_ego != self.enc.ego_survey:
                self.enc = Encoder(self.enc.spec, self.enc.keys, self.enc.scale, self.dev,
                                   lidar_prox_scale=saved_prox, ego_survey=saved_ego)
                self.hp["lidar_prox_scale"] = saved_prox
                self.hp["ego_survey"] = saved_ego
        self.iteration, self.steps = s["iteration"], s["steps"]

    @torch.no_grad()
    def policy(self, deterministic=True):
        """obs dict -> action tensor, for rollouts outside training (evaluation, rendering). Works on any env with the same obs spec."""
        return lambda obs, env=None: self.act(self.enc(obs), deterministic, update_norm=False)[0]
