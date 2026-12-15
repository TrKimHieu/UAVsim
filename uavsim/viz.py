"""Visualisation of a `UAVEnv`: a top-down map of the world (hillshade, tree crowns, trunks) with the UAVs, their goals, trails and
lidar returns, landing pads painted on the ground, the camera's horizontal FOV, plus two on-board windows (forward camera, downward FOV). Pure numpy + Pillow (no display needed), so it works on Kaggle/Colab and in tests.

  render(env, e=0)           -> (H, W, 3) uint8 frame of env `e`            (what Gymnasium's render_mode="rgb_array" returns)
  save_gif(frames, path)     -> animated GIF
  show(frame)                -> matplotlib window (render_mode="human"), best effort

Rendering never changes the simulation: the camera inset uses its own Sensors instance and random stream.
Photoreal video comes from Blender (blender/render_frame.py) using the same world.
"""
import numpy as np
import torch
from PIL import Image, ImageDraw

from .sensors import SensorCfg, Sensors

PALETTE = [(230, 60, 60), (60, 120, 240), (240, 190, 40), (160, 80, 220), (40, 190, 150), (240, 130, 40), (200, 60, 160), (90, 90, 90)]


def hillshade(H: np.ndarray, res: float, exag: float = 2.0) -> np.ndarray:
    gy, gx = np.gradient(H * exag, res)
    return np.clip((-gx * 0.6 + gy * 0.6 + 1) / np.sqrt(1 + gx ** 2 + gy ** 2) / 1.6, 0, 1)


class _Base:
    """Static layer of one env's map at a given pixel size (terrain colour, crowns, trunks); cached."""

    def __init__(self, env, e: int, px: int):
        w, c = env.sim.world, env.cfg
        H = w.H[e].cpu().numpy()
        self.px, self.size = px, c.size
        t = (H - H.min()) / max(np.ptp(H), 1e-9)
        shade = hillshade(H, c.res)
        lo, hi = np.array([70, 100, 60]), np.array([225, 215, 190])
        rgb = (lo * (1 - t[..., None]) + hi * t[..., None]) * (0.45 + 0.75 * shade[..., None])
        img = Image.fromarray(np.clip(rgb[::-1], 0, 255).astype(np.uint8)).resize((px, px), Image.BILINEAR).convert("RGBA")
        n = int(w.n_trees[e])
        xy, r, cr = (a[e, :n].cpu().numpy() for a in (w.tree_xy, w.tree_r, w.crown_r))
        over = Image.new("RGBA", (px, px), (0, 0, 0, 0)); d = ImageDraw.Draw(over)
        k = px / c.size
        for (x, y), rc, rt in zip(xy, cr, r):                              # crowns first (translucent), trunks on top
            X, Y = (x + c.size / 2) * k, px - (y + c.size / 2) * k
            d.ellipse([X - rc * k, Y - rc * k, X + rc * k, Y + rc * k], fill=(20, 90, 25, 70))
        for (x, y), rc, rt in zip(xy, cr, r):
            X, Y = (x + c.size / 2) * k, px - (y + c.size / 2) * k
            d.ellipse([X - max(rt * k, 1), Y - max(rt * k, 1), X + max(rt * k, 1), Y + max(rt * k, 1)], fill=(70, 45, 25, 255))
        self.img = Image.alpha_composite(img, over)

    def to_px(self, x, y):
        k = self.px / self.size
        return (x + self.size / 2) * k, self.px - (y + self.size / 2) * k


PAD_RGB = np.array([0.96, 0.78, 0.12])


def _cam(env, name: str, **cfg):
    cams = env.__dict__.setdefault("_viz_cams", {})
    cam = cams.get(name)
    if cam is None or cam.sim is not env.sim:
        cams[name] = cam = Sensors(env.sim, SensorCfg(ray_trees=64, ray_step=3.0, cam_range=90.0, **cfg), names=("camera",))   # coarser rays: rendering stays cheap
    cam.update(force=True)
    return cam


def _pad_radius(env) -> float:
    c = getattr(env.task, "c", None)
    return float(getattr(c, "pad_r", None) or getattr(c, "reach_r", None) or 3.0)


def _camera(env, e: int, d: int, size=(84, 112), pitch=8.0, fov=(90.0, 60.0), name="front") -> np.ndarray:
    """Synthetic on-board RGB of agent d in env e (own Sensors instance: the sim's random stream is untouched). Landing pads are painted on
    the terrain pixels they cover (a yellow disc with a white rim), so they show up in the view exactly where they lie on the ground."""
    cam = _cam(env, name, cam_size=size, cam_pitch=pitch, cam_fov=fov)
    rgb = cam.out["rgb"][e, d].clone()
    pads = env.task.markers().get("pad")
    if pads is not None:
        dirs = torch.einsum("ij,rj->ri", cam.R[e, d], cam.dirs["camera"])
        hit = env.sim.pos[e, d] + dirs * cam.out["range"][e, d].reshape(-1, 1)
        dh = (hit[:, :2] - pads[e, d, :2]).norm(dim=-1).reshape(rgb.shape[:2])
        ground = cam.out["seg"][e, d] == 1
        R = _pad_radius(env)
        yellow = torch.tensor(PAD_RGB, device=rgb.device, dtype=rgb.dtype)
        rgb = torch.where((ground & (dh < R))[..., None], yellow * (0.55 + 0.45 * rgb.mean(-1, keepdim=True) / 0.3).clamp(max=1.0), rgb)
        rgb = torch.where((ground & (dh >= R) & (dh < 1.25 * R))[..., None], torch.ones_like(rgb), rgb)
    return (rgb.cpu().numpy() * 255).astype(np.uint8), cam


def _footprint(env, cam, e, d):
    """(N, 2) world xy of everything the camera really sees: the hit point of each pixel's ray on ground, trunk or crown (sky pixels give
    none). Trees hide what lies behind them and the ground footprint follows the terrain, so this is the true field of view, not a sector."""
    dirs = torch.einsum("ij,rj->ri", cam.R[e, d], cam.dirs["camera"])
    hit = env.sim.pos[e, d] + dirs * cam.out["range"][e, d].reshape(-1, 1)
    ok = (cam.out["seg"][e, d] > 0).reshape(-1)
    return hit[ok, :2].cpu().numpy()


def _inset(out, img, x, y, w, label):
    im = Image.fromarray(img).resize((w, int(w * img.shape[0] / img.shape[1])), Image.BILINEAR)
    out.paste(im, (x, y))
    dr = ImageDraw.Draw(out)
    dr.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=(255, 255, 255), width=2)
    dr.rectangle([x, y, x + im.width, y + 12], fill=(0, 0, 0))
    dr.text((x + 3, y), label, fill=(255, 255, 255))


def _seen_layer(img, base, groups):
    """Translucent tint on the map pixels the cameras see, one colour per camera (groups: [(xy, rgb), ...]); returns the new image."""
    px, k = base.px, base.px / base.size
    arr = np.asarray(img).astype(np.float32).copy()
    for xy, col in groups:
        if len(xy) == 0:
            continue
        X = ((xy[:, 0] + base.size / 2) * k).astype(int); Y = (px - 1 - (xy[:, 1] + base.size / 2) * k).astype(int)
        m = np.zeros((px, px), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                ok = (X + dx >= 0) & (X + dx < px) & (Y + dy >= 0) & (Y + dy < px)
                m[Y[ok] + dy, X[ok] + dx] = True
        arr[m, :3] = arr[m, :3] * 0.72 + np.array(col, np.float32) * 0.28
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def render(env, e: int = 0, px: int = 640, camera: bool = True, agent: int = 0, rays: bool = True, trails: bool = True) -> np.ndarray:
    key = (id(env.sim.world), e, px)
    cache = getattr(env, "_viz_base", None)
    if cache is None or cache[0] != key:
        env._viz_base = cache = (key, _Base(env, e, px))
    base = cache[1]
    img = base.img.copy(); d = ImageDraw.Draw(img, "RGBA")
    sim, D = env.sim, env.cfg.n_uav
    pos = sim.pos[e].cpu().numpy(); yaw = sim.yaw[e].cpu().numpy(); active = env.active[e].cpu().numpy()
    k = px / env.cfg.size
    if trails and getattr(env, "trail", None):
        start = int(env._trail_from[e]); pts = np.stack([t[e].numpy() for t in env.trail[start:]]) if len(env.trail) > start else None
        if pts is not None and len(pts) > 1:
            for u in range(D):
                xy = [base.to_px(p[u, 0], p[u, 1]) for p in pts]
                d.line(xy, fill=PALETTE[u % len(PALETTE)] + (190,), width=2)
    if rays and "lidar2d" in env.sens.out:
        r = env.sens.out["lidar2d"][e].cpu().numpy(); n = r.shape[-1]
        for u in range(D):
            ok = ~np.isnan(r[u]); a = yaw[u] + np.arange(n)[ok] * 2 * np.pi / n
            for ang, rr in zip(a[::2], r[u][ok][::2]):
                X, Y = base.to_px(pos[u, 0] + rr * np.cos(ang), pos[u, 1] + rr * np.sin(ang))
                d.ellipse([X - 1, Y - 1, X + 1, Y + 1], fill=(255, 255, 255, 160))
    elif rays and "lidar3d" in env.sens.out:
        r3 = env.sens.out["lidar3d"][e].cpu().numpy()
        az_n, el_n = env.sensor_cfg.lidar3d_az, env.sensor_cfg.lidar3d_el[2]
        ring = r3.reshape(D, el_n, az_n)[:, el_n // 2, :]
        for u in range(D):
            ok = ~np.isnan(ring[u]); a = yaw[u] + np.arange(az_n)[ok] * 2 * np.pi / az_n
            for ang, rr in zip(a, ring[u][ok]):
                X, Y = base.to_px(pos[u, 0] + rr * np.cos(ang), pos[u, 1] + rr * np.sin(ang))
                d.ellipse([X - 1, Y - 1, X + 1, Y + 1], fill=(255, 255, 255, 160))
    if camera:                                                                 # what the two cameras really see, under the UAV symbols
        front, cf = _camera(env, e, agent)
        down, cd = _camera(env, e, agent, size=(84, 84), pitch=75.0, fov=(70.0, 70.0), name="down")
        img = _seen_layer(img, base, [(_footprint(env, cf, e, agent), (255, 255, 255)), (_footprint(env, cd, e, agent), (80, 220, 255))])
        d = ImageDraw.Draw(img, "RGBA")
    for name, m in env.task.markers().items():
        if name == "pad":                                                      # landing pad: painted on the ground (disc + rim + H), not a symbol
            X, Y = base.to_px(*m[e, 0, :2].cpu().numpy()); rr = max(_pad_radius(env) * k, 7.0)
            d.ellipse([X - 1.25 * rr, Y - 1.25 * rr, X + 1.25 * rr, Y + 1.25 * rr], fill=(255, 255, 255, 235))
            d.ellipse([X - rr, Y - rr, X + rr, Y + rr], fill=(245, 200, 30, 255), outline=(60, 60, 60, 255))
            d.text((X - 3, Y - 5), "H", fill=(40, 40, 40, 255))
            continue
        for u in range(D):
            X, Y = base.to_px(*m[e, u, :2].cpu().numpy()); col = PALETTE[u % len(PALETTE)]
            d.ellipse([X - 7, Y - 7, X + 7, Y + 7], outline=col + (255,), width=3)
            d.line([X - 10, Y, X + 10, Y], fill=col + (255,), width=1); d.line([X, Y - 10, X, Y + 10], fill=col + (255,), width=1)
    for u in range(D):
        X, Y = base.to_px(pos[u, 0], pos[u, 1]); col = PALETTE[u % len(PALETTE)] if active[u] else (110, 110, 110)
        d.ellipse([X - 5, Y - 5, X + 5, Y + 5], fill=col + (255,), outline=(0, 0, 0, 255))
        d.line([X, Y, X + 14 * np.cos(yaw[u]), Y - 14 * np.sin(yaw[u])], fill=(0, 0, 0, 255), width=2)
    d.rectangle([0, 0, px, 18], fill=(0, 0, 0, 170))
    d.text((6, 3), f"t {sim.t:6.1f} s   env {e}   active {int(active.sum())}/{D}   z(agent {agent}) {pos[agent, 2]:.1f} m", fill=(255, 255, 255, 255))
    out = img.convert("RGB")
    if camera:                                                                 # two on-board windows: forward camera, and a downward FOV
        w = int(px * 0.27)
        _inset(out, front, px - 2 * w - 12, px - int(w * 0.75) - 6, w, "camera truoc (trang)")
        _inset(out, down, px - w - 6, px - w - 6, w, "FOV nhin xuong (xanh)")
    return np.asarray(out)


def save_gif(frames, path: str, fps: float = 10.0):
    ims = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    return path


_FIG = None
NON_INTERACTIVE = ("agg", "pdf", "svg", "ps", "cairo", "template")


def show(frame) -> bool:
    """render_mode="human": draw `frame` in one persistent matplotlib window (updated in place). Returns False, after a warning,
    when matplotlib has no interactive backend (headless: Kaggle, CI), so a missing window is never silent."""
    global _FIG
    import warnings
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("render_mode='human' needs matplotlib (pip install matplotlib); frame not shown")
        return False
    if matplotlib.get_backend().lower() in NON_INTERACTIVE:
        warnings.warn(f"render_mode='human' needs an interactive matplotlib backend (got {matplotlib.get_backend()}); frame not shown")
        return False
    if _FIG is None or not plt.fignum_exists(_FIG[0].number):
        plt.ion(); fig, ax = plt.subplots(figsize=(7, 7)); ax.axis("off"); fig.tight_layout(pad=0)
        _FIG = (fig, ax.imshow(frame))
    else:
        _FIG[1].set_data(frame)
    _FIG[0].canvas.draw_idle(); plt.pause(0.001)
    return True
