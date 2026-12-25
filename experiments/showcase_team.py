"""Fast GIFs of `team_survey_land`: the whole team on one map, played several times faster than real time.

    python experiments/showcase_team.py --run reports/team_survey_land                # gifs/stage_000/025/050/100.gif, report rebuilt
    python experiments/showcase_team.py --ckpt models/team_survey_land.pt --gif docs/media/team_survey_land.gif --seed 2010

Left: map from above. Tinted cells = scanned (colour of the UAV that scanned them), white line = the two UAVs hear each other, disc H = pad.
Right: height above ground, and what each UAV is doing. With --run every stage flies the SAME episode (same world, starts, wind): the first
seed that all stages land with all UAVs inside --max-s. So the GIFs illustrate the flight; they say nothing about the success rate.
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_team_survey as T
from missions import PROPRIO_SCALE, build
from uavsim import viz
from uavsim.rl import PPO

COL = [(225, 45, 45), (35, 105, 240), (170, 60, 215)]                     # not yellow: that is the pad
GIF_STAGES = (("000", "dagger"), ("025", "ppo_025"), ("050", "ppo_050"), ("100", "ppo_100"))
PAD, PANEL, H_MAX = (245, 200, 30), 210, 36.0


def font(size):
    try:                                                                  # matplotlib ships DejaVu, which has the Vietnamese letters
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default(size)


def zoom(d, pos, pad, x0, y0, w=158, half=6.0):
    """Close-up box: `half` metres around the pad; UAVs outside it are not drawn."""
    k, cx, cy = w / 2 / half, x0 + w / 2, y0 + w / 2
    d.rectangle([x0, y0, x0 + w, y0 + w], fill=(74, 92, 66, 255), outline=(255, 255, 255, 255), width=2)
    d.ellipse([cx - 2.25 * k, cy - 2.25 * k, cx + 2.25 * k, cy + 2.25 * k], fill=(255, 255, 255, 255))
    d.ellipse([cx - 2 * k, cy - 2 * k, cx + 2 * k, cy + 2 * k], fill=PAD + (255,))
    for u, p in enumerate(pos):
        x, y = cx + (p[0] - pad[0]) * k, cy - (p[1] - pad[1]) * k
        if x0 + 9 < x < x0 + w - 9 and y0 + 9 < y < y0 + w - 9:
            d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=COL[u % 3] + (255,), outline=(255, 255, 255, 255), width=1)
            d.text((x, y), str(u), fill=(255, 255, 255, 255), font=font(11), anchor="mm")
    d.text((x0 + 6, y0 + 4), "bãi đáp (12 × 12 m)", fill=(255, 255, 255, 255), font=font(11))


def frame(env, base, trail, speed, px):
    sim, task, D, k = env.sim, env.task, env.cfg.n_uav, px / env.cfg.size
    pos, yaw = sim.pos[0].cpu().numpy(), sim.yaw[0].cpu().numpy()
    seen, succ, coll = task.seen_by[0].cpu().numpy(), task.success()[0].tolist(), env._coll[0].tolist()
    known, links, agl = task.tracker.known[0].tolist(), task.links[0].cpu().numpy(), task.agl[0].tolist()
    img = base.img.copy()
    g = seen.shape[-1]
    n = seen.sum(0)
    tint = np.zeros((g, g, 4), np.float32)
    for u in range(D):
        tint[..., :3] += seen[u][..., None] * np.array(COL[u % 3], np.float32)
    tint[..., :3] /= np.maximum(n, 1)[..., None]
    tint[..., 3] = 62 * (n > 0)
    img = Image.alpha_composite(img, Image.fromarray(tint[::-1].astype(np.uint8), "RGBA").resize((px, px), Image.NEAREST))
    d = ImageDraw.Draw(img, "RGBA")
    X, Y = base.to_px(*sim.pads[0, 0, :2].tolist()); r = max(2.0 * k, 9)
    d.ellipse([X - r - 3, Y - r - 3, X + r + 3, Y + r + 3], fill=(255, 255, 255, 255))
    d.ellipse([X - r, Y - r, X + r, Y + r], fill=PAD + (255,), outline=(50, 50, 50, 255))
    d.text((X, Y), "H", fill=(30, 30, 30, 255), font=font(12), anchor="mm")
    P = [base.to_px(p[0], p[1]) for p in pos]
    for i in range(D):
        for j in range(i + 1, D):
            if links[i, j]:
                d.line([P[i], P[j]], fill=(255, 255, 255, 170), width=2)
    for u in range(D):
        if len(trail) > 1:
            d.line([base.to_px(p[u, 0], p[u, 1]) for p in trail], fill=COL[u % 3] + (235,), width=3)
    for u in range(D):
        (x, y), c = P[u], COL[u % 3]
        d.line([x, y, x + 17 * np.cos(yaw[u]), y - 17 * np.sin(yaw[u])], fill=(0, 0, 0, 255), width=3)
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=c + (255,), outline=(255, 255, 255, 255), width=2)
        d.text((x, y), str(u), fill=(255, 255, 255, 255), font=font(11), anchor="mm")
    if np.linalg.norm(pos[:, :2] - sim.pads[0, 0, :2].cpu().numpy(), axis=1).min() < 15.0:      # close-up of the pad, in the corner far from it
        zoom(d, pos, sim.pads[0, 0, :2].cpu().numpy(), px - 166 if X < px / 2 else 8, px - 166 if Y < px / 2 else 8)
    out = Image.new("RGB", (px + PANEL, px), (24, 26, 30))
    out.paste(img.convert("RGB"), (0, 0))
    d, x0 = ImageDraw.Draw(out), px + 14
    white, grey = (240, 240, 240), (165, 170, 178)
    d.text((x0, 12), f"{sim.t:.1f} s", fill=white, font=font(26))
    d.text((x0, 46), f"tua nhanh {speed:.0f}×", fill=grey, font=font(13))
    d.text((x0, 66), f"đã quét {100 * task.visited[0].float().mean():.0f}% bản đồ", fill=grey, font=font(13))
    top, bot = 118, px - 178
    d.text((x0, top - 24), "Độ cao so với đất (m)", fill=grey, font=font(12))
    ys = lambda h: bot - (bot - top) * min(max(h, 0.0), H_MAX) / H_MAX
    for h in (0, 10, 20, 30):
        d.line([x0 + 24, ys(h), px + PANEL - 14, ys(h)], fill=(70, 74, 82)); d.text((x0 + 18, ys(h)), str(h), fill=grey, font=font(11), anchor="rm")
    for u in range(D):
        x = x0 + 52 + 50 * u
        d.line([x, bot, x, ys(agl[u])], fill=COL[u % 3], width=6)
        d.ellipse([x - 9, ys(agl[u]) - 9, x + 9, ys(agl[u]) + 9], fill=COL[u % 3], outline=white, width=2)
    for u in range(D):
        y = px - 146 + 32 * u
        s = "đã hạ cánh" if succ[u] else "va chạm" if coll[u] else "bay tới bãi" if known[u] else "đang quét"
        d.ellipse([x0, y, x0 + 18, y + 18], fill=COL[u % 3]); d.text((x0 + 9, y + 9), str(u), fill=white, font=font(11), anchor="mm")
        d.text((x0 + 28, y + 9), s, fill=(120, 225, 140) if succ[u] else white, font=font(14), anchor="lm")
    d.line([x0, px - 34, x0 + 26, px - 34], fill=white, width=2); d.text((x0 + 34, px - 34), "nghe được nhau", fill=grey, font=font(12), anchor="lm")
    return np.asarray(out)


@torch.no_grad()
def fly(ppo, seed, device, render=False, px=560, stride=5, speed=7.0, style="classic"):
    """One episode. Returns (all landed, seconds, seconds of the first detection, frames). Drawing only reads the simulation."""
    env, _ = build(T.TASK, device, 1, seed, auto_reset=False)
    pol = ppo.policy(deterministic=True)
    obs, _ = env.reset(seed=seed)
    base = viz._Base(env, 0, px) if render and style == "grid" else None
    snap = (lambda: env.render(px=px)) if style == "classic" else (lambda: frame(env, base, trail, speed, px))
    trail, frames, found = [env.sim.pos[0].cpu().numpy().copy()], [], None
    if render:
        frames.append(snap())
    for k in range(int(env.episode_s / env.dt)):
        obs, *_, info = env.step(pol(obs, env))
        trail.append(env.sim.pos[0].cpu().numpy().copy())
        if found is None and bool(env.task.any_found[0]):
            found = env.sim.t
        done = bool(info["env_done"][0])
        if render and ((k + 1) % stride == 0 or done):
            frames.append(snap())
        if done:
            break
    if render and style == "classic":
        frames.extend([frames[-1]] * 6)
    return bool(env.task.success()[0].all()), env.sim.t, found, frames


def save_gif(frames, path, ms, hold_ms=1200):
    """One palette for all frames (the drawing colours kept exact), no dithering, and pixels that did not change left transparent: the file stays small."""
    pick = [Image.fromarray(frames[i]) for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
    sheet = Image.new("RGB", (pick[0].width, pick[0].height * len(pick)))
    for i, p in enumerate(pick):
        sheet.paste(p, (0, i * p.height))
    keep = [PAD, (255, 255, 255), (24, 26, 30), (120, 225, 140)] + COL
    n = 127 - len(keep)
    pal = Image.new("P", (1, 1))
    pal.putpalette(sheet.quantize(n, method=Image.Quantize.MEDIANCUT).getpalette()[:3 * n] + [v for c in keep for v in c])
    idx = [np.asarray(Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE)) for f in frames]
    clear, ims = 127, []
    for i, x in enumerate(idx):
        im = Image.fromarray(x if i == 0 else np.where(x == idx[i - 1], clear, x).astype(np.uint8), "P")
        im.putpalette(pal.getpalette()[:3 * clear] + [0, 0, 0]); ims.append(im)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=[ms] * (len(ims) - 1) + [hold_ms], loop=0, transparency=clear, disposal=1, optimize=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="folder of a finished train_team_survey.py run: make the four stage GIFs and rebuild its report")
    ap.add_argument("--ckpt", default="models/team_survey_land.pt")
    ap.add_argument("--gif", default="outputs/showcase/team_survey_land.gif")
    ap.add_argument("--seed", type=int, default=2001, help="first seed to try")
    ap.add_argument("--max-tries", type=int, default=30)
    ap.add_argument("--max-s", type=float, default=95.0, help="skip longer episodes (the GIF would be long)")
    ap.add_argument("--stride", type=int, default=5, help="control steps (0.1 s) between two frames")
    ap.add_argument("--speed", type=float, default=7.0, help="playback speed, x real time")
    ap.add_argument("--px", type=int, default=560)
    ap.add_argument("--style", choices=("classic", "grid"), default="classic")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    env, spec = build(T.TASK, a.device, 1, 0)
    ms = max(20, round(a.stride * env.dt * 1000 / a.speed / 10) * 10)     # GIF delays are multiples of 10 ms
    speed = a.stride * env.dt * 1000 / ms
    jobs = [(os.path.join(a.run, "checkpoints", ck + ".pt"), os.path.join(a.run, "gifs", f"stage_{tag}.gif")) for tag, ck in GIF_STAGES] if a.run else [(a.ckpt, a.gif)]
    nets = []
    for ck, _ in jobs:
        p = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp); p.load(ck); nets.append(p)
    for seed in range(a.seed, a.seed + a.max_tries):
        for p in nets:
            ok, t, found, _ = fly(p, seed, a.device)
            if not ok or t > a.max_s:
                print(f"seed {seed}: {'too long' if ok else 'not all landed'} ({t:.1f} s)", flush=True)
                break
        else:
            break
    else:
        raise SystemExit("no suitable episode; raise --max-tries or --max-s")
    info = {}
    for p, (ck, gif) in zip(nets, jobs):
        ok, t, found, frames = fly(p, seed, a.device, True, a.px, a.stride, speed, a.style)
        viz.save_gif(frames, gif, fps=1000.0 / ms) if a.style == "classic" else save_gif(frames, gif, ms)
        info[os.path.basename(gif)] = dict(checkpoint=os.path.basename(ck), seed=seed, all_landed=ok, episode_s=round(t, 1), first_detection_s=round(found, 1),
                                           speed=round(speed, 2), gif_s=round((len(frames) - 1) * ms / 1000 + 1.2, 1))
        print(gif, info[os.path.basename(gif)], f"{os.path.getsize(gif) / 1e6:.1f} MB", flush=True)
    if a.run:
        with open(os.path.join(a.run, "gifs", "gifs.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)
        T.rebuild_report(a.run)


if __name__ == "__main__":
    main()
