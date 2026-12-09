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

HP = dict(gamma=0.99, lam=0.95, lr=3e-4, lr_final=0.1, epochs=4, minibatches=4, clip=0.2, ent=0.0, vf=0.5, max_grad=0.5,
          horizon=64, hidden=(256, 256), init_log_std=-0.5)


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
    def __init__(self, n_in, n_act, hidden=(256, 256), init_log_std=-0.5):
        super().__init__()
        self.pi, self.v = _mlp(n_in, hidden, n_act, 0.01), _mlp(n_in, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((n_act,), float(init_log_std)))

    def value(self, x):
        return self.v(x).squeeze(-1)

    def logp(self, x, a):
        mean, std = self.pi(x), self.log_std.exp()
        lp = (-0.5 * ((a - mean) / std) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        ent = (self.log_std + 0.5 + 0.5 * math.log(2 * math.pi)).sum().expand_as(lp)
        return lp, ent

    @torch.no_grad()
    def act(self, x, deterministic=False):
        mean = self.pi(x)
        a = mean if deterministic else mean + self.log_std.exp() * torch.randn_like(mean)
        return a, self.logp(x, a)[0], self.value(x)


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
        self.nets = {n: ActorCritic(self.enc.dim, env.action_dim, self.hp["hidden"], self.hp["init_log_std"]).to(self.dev) for n in groups}
        self.opts = {n: torch.optim.Adam(m.parameters(), lr=self.hp["lr"], eps=1e-5) for n, m in self.nets.items()}
        self.obs, _ = env.reset()
        self.iteration, self.steps = 0, 0
        self.log = []

    # ---------------------------------------------------------------- acting
    def act(self, x, deterministic=False):
        """x (E, D, F) -> actions (E, D, A) clipped to [-1, 1], plus per-group (raw action, logp, value)."""
        E, D, _ = x.shape
        A = torch.zeros(E, D, self.env.action_dim, device=self.dev)
        extra = {}
        for n, idx in self.groups.items():
            a, lp, v = self.nets[n].act(x[:, idx], deterministic)
            A[:, idx] = a
            extra[n] = (a, lp, v)
        return A.clamp(-1, 1), extra

    @torch.no_grad()
    def _values(self, x):
        return {n: self.nets[n].value(x[:, idx]) for n, idx in self.groups.items()}

    # ---------------------------------------------------------------- rollout
    def collect(self):
        env, T, hp = self.env, self.hp["horizon"], self.hp
        buf = {n: {k: [] for k in ("x", "a", "lp", "v", "r", "live", "term", "vfin")} for n in self.groups}
        done_env_l = []
        before = {k: v for k, v in env.outcomes.items() if k != "cause"}
        for _ in range(T):
            x = self.enc(self.obs)
            act, extra = self.act(x)
            live = env.active.clone()
            self.obs, r, term, trunc, info = env.step(act)
            done = info["env_done"]
            vfin = None
            if done.any():
                vf = self._values(self.enc(info["final_obs"]))
            for n, idx in self.groups.items():
                b = buf[n]
                b["x"].append(x[:, idx]); b["a"].append(extra[n][0]); b["lp"].append(extra[n][1]); b["v"].append(extra[n][2])
                b["r"].append(r[:, idx]); b["live"].append(live[:, idx]); b["term"].append(term[:, idx])
                b["vfin"].append(vf[n] * done[:, None] if done.any() else torch.zeros_like(r[:, idx]))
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
                for s in range(0, N, mb):
                    i = perm[s:s + mb]
                    lp, ent = net.logp(flat["x"][i], flat["a"][i])
                    ratio = (lp - flat["lp"][i]).exp()
                    a = flat["adv"][i]
                    pg = -torch.min(ratio * a, ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * a).mean()
                    v = net.value(flat["x"][i])
                    vloss = 0.5 * ((v - flat["ret"][i]) ** 2).mean()
                    loss = pg + hp["vf"] * vloss - hp["ent"] * ent.mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), hp["max_grad"]); opt.step()
                    with torch.no_grad():
                        pl += pg.item(); vl += vloss.item(); kl += (flat["lp"][i] - lp).mean().item()
                        cf += ((ratio - 1).abs() > hp["clip"]).float().mean().item(); en += ent.mean().item(); k += 1
            stats[n] = dict(policy_loss=pl / k, value_loss=vl / k, approx_kl=kl / k, clip_frac=cf / k, entropy=en / k,
                            std=net.log_std.exp().mean().item(), live_frac=float(m.float().mean()))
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
            lr = hp["lr"] * (1 - frac * (1 - hp["lr_final"]))
            for o in self.opts.values():
                for g in o.param_groups:
                    g["lr"] = lr
            t0 = time.time()
            data = self.collect()
            sps = self.hp["horizon"] * self.env.cfg.n_env * self.env.cfg.n_uav / (time.time() - t0)
            stats = self.update(data)
            self.iteration += 1
            rew = {n: float((b["r"] * b["live"]).sum() / b["live"].sum().clamp(min=1)) for n, b in data.items()}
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
        return dict(nets={n: m.state_dict() for n, m in self.nets.items()}, hp={k: (list(v) if isinstance(v, tuple) else v) for k, v in self.hp.items()},
                    keys=self.enc.keys, groups={n: i.tolist() for n, i in self.groups.items()}, iteration=self.iteration, steps=self.steps)

    def save(self, path):
        torch.save(self.state(), path)

    def load(self, path):
        s = torch.load(path, map_location=self.dev)
        for n, m in self.nets.items():
            m.load_state_dict(s["nets"][n])
        self.iteration, self.steps = s["iteration"], s["steps"]

    @torch.no_grad()
    def policy(self, deterministic=True):
        """obs dict -> action tensor, for rollouts outside training (evaluation, rendering). Works on any env with the same obs spec."""
        return lambda obs, env=None: self.act(self.enc(obs), deterministic)[0]
