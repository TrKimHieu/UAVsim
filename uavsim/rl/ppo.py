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

HP = dict(gamma=0.99, lam=0.95, lr=3e-4, lr_final=0.05, lr_schedule="cosine", epochs=4, minibatches=4, clip=0.2, ent=0.0, vf=0.5, max_grad=0.5,
          horizon=64, hidden=(256, 256), init_log_std=-0.5, min_log_std=-3.0, max_log_std=-0.35, end_max_log_std=-2.3, std_anneal=True,
          squash=True, norm_obs=True, norm_rew=True, clip_v=True, target_kl=0.03)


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

    @torch.no_grad()
    def act(self, x, deterministic=False):
        mean, _, std = self._dist_params(x)
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        act = torch.tanh(u) if self.squash else u.clamp(-1.0, 1.0)
        return act, u, self.logp(x, u)[0], self.value(x)


class Encoder:
    """obs dict -> flat float tensor (E, D, F). Each key is scaled to about [-1, 1] by its spec bounds, or by `scale[key]` (divisors,
    centred on 0) where the bounds are too loose to be informative (proprio)."""

    def __init__(self, spec, keys, scale=None, device="cpu"):
        self.keys, self.parts, self.dim = list(keys), [], 0
        for k in keys:
            sp = spec[k]
            n = int(np.prod(sp["shape"]))
            if scale and k in scale:
                mid, half = np.zeros(n), np.broadcast_to(np.asarray(scale[k], float), (n,))
            else:
                lo, hi = (np.broadcast_to(np.asarray(sp[b], float), sp["shape"]).reshape(-1) for b in ("low", "high"))
                mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
            self.parts.append((k, torch.tensor(mid, dtype=torch.float32, device=device), torch.tensor(half, dtype=torch.float32, device=device)))
            self.dim += n

    def __call__(self, obs):
        return torch.cat([((obs[k].float().flatten(2) - mid) / half).clamp(-3, 3) for k, mid, half in self.parts], -1)


class PPO:
    def __init__(self, env, groups: dict, keys, scale=None, **hp):
        assert env.auto_reset, "PPO needs UAVEnv(auto_reset=True)"
        self.env, self.hp = env, {**HP, **hp}
        self.dev = env.cfg.device
        self.enc = Encoder(env.obs_spec(), keys, scale, self.dev)
        self.groups = {n: torch.tensor(i, device=self.dev, dtype=torch.long) for n, i in groups.items()}
        self.nets = {
            n: ActorCritic(
                self.enc.dim, env.action_dim, self.hp["hidden"], self.hp["init_log_std"],
                self.hp["min_log_std"], self.hp["max_log_std"], self.hp["squash"],
            ).to(self.dev)
            for n in groups
        }
        self.opts = {n: torch.optim.Adam(m.parameters(), lr=self.hp["lr"], eps=1e-5) for n, m in self.nets.items()}
        self.obs_norm = {n: RunningNorm((self.enc.dim,), self.dev, clip=5.0) for n in groups}
        self.rew_norm = {n: RunningNorm((1,), self.dev, clip=10.0) for n in groups}
        self._ret_run = {n: torch.zeros(env.cfg.n_env, len(idx), device=self.dev) for n, idx in self.groups.items()}
        self.obs, _ = env.reset()
        self.iteration, self.steps = 0, 0
        self.log = []

    def _norm_x(self, x, n, update=False):
        if not self.hp["norm_obs"]:
            return x
        if update:
            self.obs_norm[n].update(x)
        return self.obs_norm[n].normalize(x)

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
        buf = {n: {k: [] for k in ("x", "a", "lp", "v", "r", "raw_r", "live", "term", "vfin")} for n in self.groups}
        done_env_l = []
        before = {k: v for k, v in env.outcomes.items() if k != "cause"}
        for _ in range(T):
            x = self.enc(self.obs)
            act, extra = self.act(x, deterministic=False, update_norm=True)
            live = env.active.clone()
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
                b["vfin"].append(vf[n] * done[:, None] if done.any() else torch.zeros_like(rn))
            done_env_l.append(done)
        self.steps += T * env.cfg.n_env * env.cfg.n_uav
        last_v = self._values(self.enc(self.obs))
        done_env = torch.stack(done_env_l)                                                   # (T, E)
        out = {}
        for n in self.groups:
            b = {k: torch.stack(v) for k, v in buf[n].items()}                              # (T, E, nA, ...)
            nxt = torch.cat([b["v"][1:], last_v[n][None]], 0)
            boot = torch.where(done_env[..., None], b["vfin"], nxt)
            notterm = (~b["term"]).float()
            delta = b["r"] + hp["gamma"] * boot * notterm - b["v"]
            cont = notterm * (~done_env)[..., None].float()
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
    def update(self, data):
        hp, stats = self.hp, {}
        for n, b in data.items():
            m = b["live"].reshape(-1)
            flat = {k: b[k].reshape(-1, *b[k].shape[3:])[m] for k in ("x", "a", "lp", "adv", "ret", "v")}
            if m.sum() < 16:
                continue
            adv = flat["adv"]
            flat["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
            N, mb = flat["x"].shape[0], max(1, flat["x"].shape[0] // hp["minibatches"])
            net, opt = self.nets[n], self.opts[n]
            pl = vl = kl = cf = en = 0.0; k = 0
            for _ in range(hp["epochs"]):
                perm = torch.randperm(N, device=self.dev)
                ep_kl = 0.0; ep_k = 0
                for s in range(0, N, mb):
                    i = perm[s:s + mb]
                    lp, ent = net.logp(flat["x"][i], flat["a"][i])
                    log_r = lp - flat["lp"][i]
                    ratio = log_r.exp()
                    a = flat["adv"][i]
                    pg = -torch.min(ratio * a, ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * a).mean()
                    v = net.value(flat["x"][i])
                    if hp["clip_v"]:
                        v_old = flat["v"][i]
                        v_clip = v_old + (v - v_old).clamp(-hp["clip"], hp["clip"])
                        vloss = 0.5 * torch.max((v - flat["ret"][i]) ** 2, (v_clip - flat["ret"][i]) ** 2).mean()
                    else:
                        vloss = 0.5 * ((v - flat["ret"][i]) ** 2).mean()
                    loss = pg + hp["vf"] * vloss - hp["ent"] * ent.mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), hp["max_grad"]); opt.step()
                    with torch.no_grad():
                        mb_kl = ((ratio - 1.0) - log_r).mean().item()
                        pl += pg.item(); vl += vloss.item(); kl += mb_kl; ep_kl += mb_kl; ep_k += 1
                        cf += ((ratio - 1).abs() > hp["clip"]).float().mean().item(); en += ent.mean().item(); k += 1
                if hp["target_kl"] and ep_k > 0 and (ep_kl / ep_k) > 1.5 * hp["target_kl"]:
                    break
            std_val = net.log_std.clamp(net.min_log_std, net.max_log_std).exp().mean().item()
            stats[n] = dict(policy_loss=pl / k, value_loss=vl / k, approx_kl=kl / k, clip_frac=cf / k, entropy=en / k,
                            std=std_val, live_frac=float(m.float().mean()))
        return stats

    def train(self, iterations=None, minutes=None, callback=None, lr_total=None):
        """Run until `iterations` or `minutes` is exhausted. lr decays linearly to lr*lr_final over `lr_total` iterations
        (default = iterations; with a time budget only, over an estimate refreshed every iteration)."""
        t_start, hp = time.time(), self.hp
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
                cur_max = hp["max_log_std"] + frac * (hp["end_max_log_std"] - hp["max_log_std"])
                for m in self.nets.values():
                    m.max_log_std = float(cur_max)
            if hasattr(self.env.task, "set_progress"):
                self.env.task.set_progress(frac)
            for o in self.opts.values():
                for g in o.param_groups:
                    g["lr"] = lr
            t0 = time.time()
            data = self.collect()
            sps = self.hp["horizon"] * self.env.cfg.n_env * self.env.cfg.n_uav / (time.time() - t0)
            stats = self.update(data)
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
        return dict(nets={n: m.state_dict() for n, m in self.nets.items()},
                    obs_norm={n: r.state_dict() for n, r in self.obs_norm.items()},
                    rew_norm={n: r.state_dict() for n, r in self.rew_norm.items()},
                    hp={k: (list(v) if isinstance(v, tuple) else v) for k, v in self.hp.items()},
                    keys=self.enc.keys, groups={n: i.tolist() for n, i in self.groups.items()}, iteration=self.iteration, steps=self.steps)

    def save(self, path):
        torch.save(self.state(), path)

    def load(self, path):
        s = torch.load(path, map_location=self.dev)
        for n, m in self.nets.items():
            m.load_state_dict(s["nets"][n])
        if "obs_norm" in s:
            for n, r in self.obs_norm.items():
                if n in s["obs_norm"]:
                    r.load_state_dict(s["obs_norm"][n], self.dev)
        if "rew_norm" in s:
            for n, r in self.rew_norm.items():
                if n in s["rew_norm"]:
                    r.load_state_dict(s["rew_norm"][n], self.dev)
        self.iteration, self.steps = s["iteration"], s["steps"]

    @torch.no_grad()
    def policy(self, deterministic=True):
        """obs dict -> action tensor, for rollouts outside training (evaluation, rendering). Works on any env with the same obs spec."""
        return lambda obs, env=None: self.act(self.enc(obs), deterministic, update_norm=False)[0]
