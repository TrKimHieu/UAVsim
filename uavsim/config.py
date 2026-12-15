"""All parameters in one place. SI units. Defaults are a ~1 kg quadrotor with an
onboard velocity controller (the usual research-drone interface)."""
from dataclasses import dataclass


@dataclass
class Cfg:
    # ---- world
    size: float = 200.0            # m, square side, centred on origin
    res: float = 0.5               # m per grid cell (heightmap + trunk SDF)
    relief: float = 30.0          # m, peak-to-peak terrain relief
    wavelength: float = 120.0      # m, longest terrain feature
    octaves: int = 4
    persistence: float = 0.35      # <0.5: fine octaves add less slope
    ridge_mix: float = 0.25       # 0 = smooth fBm hills, 1 = ridged mountains
    ridge_gain: float = 2.0        # how strongly ridges gate the next octave's detail
    ridge_persistence: float = 0.5
    ridge_round: float = 0.02     # >0 rounds the ridge crease (0 = razor edge, slopes explode)
    warp: float = 0.20           # domain warp, in wavelengths
    erosion: float = 0.35          # total stream-power cut as a fraction of relief
    erosion_iters: int = 6
    erosion_pct: float = 99.0      # K is set so this percentile of A^0.5 S cuts erosion*relief/iters per pass
    thermal_iters: int = 20
    talus_deg: float = 35.0        # angle of repose
    terrain_png: str | None = None # 16-bit grayscale heightmap instead of procedural (rescaled to `relief`)
    # ---- forest
    wet_bonus: float = 1.5         # density multiplier gain on valley floors
    tree_max_slope_deg: float = 35.0
    tree_line: float = 0.85        # relative elevation above which trees thin out to zero
    density_mean: float = 0.05     # trees / m^2 on average (500 / ha); typical dense plantation 0.06-0.1
    density_contrast: float = 0.8  # 0 = uniform, 1 = clearings to thickets
    density_wavelength: float = 60.0
    trunk_r: tuple = (0.15, 0.40)  # m, DBH 0.3-0.8 m
    tree_h: tuple = (12.0, 22.0)   # m
    min_tree_gap: float = 1.2      # m, centre-to-centre
    crown_base_frac: tuple = (0.45, 0.65)  # crown base height as a fraction of tree height
    crown_r: tuple = (2.0, 3.5)    # m, horizontal crown radius (crown = ellipsoid from base to tree top)
    species_file: str | None = None   # optional JSON table of tree hulls (trees = these hulls, uniformly scaled); the table's tooling is not in this repo
    species_scale: tuple = (0.7, 1.3) # uniform scale range applied to the hull
    species_weights: tuple | None = None
    crown_extinction: float = 0.4 # 1/m, optical extinction inside a crown (ASSUMED: leaf area density ~0.8 m2/m3 x G 0.5)
    # ---- UAV
    n_uav: int = 4
    uav_r: float = 0.30            # m, collision radius (incl. props)
    mass: float = 1.0
    v_max: float = 8.0             # m/s horizontal (slow: flying among trunks)
    climb_max: float = 3.0         # m/s
    a_z_max: float = 4.0           # m/s^2 vertical acceleration limit
    tilt_max: float = 0.61        # rad (35 deg) -> a_h_max = g*tan(tilt_max)
    yaw_rate_max: float = 2.0      # rad/s
    k_vel: float = 4.0             # 1/s, inner velocity loop gain (tau = 0.25 s)
    k_vel_i: float = 0.0           # 1/s^2, optional integral gain for steady-wind rejection (0 = pure P)
    vel_int_max: float = 2.5       # m/s, anti-windup clamp on velocity integral
    k_alt: float = 1.5             # 1/s, terrain-following altitude gain
    tau_att: float = 0.0           # s, first-order attitude lag on pitch/roll (0 = instantaneous)
    tau_cmd: float = 0.0           # s, first-order command low-pass filter (0 = direct step commands)
    action_slew: float = 0.0       # max per-step change per action channel in UAVEnv.step (0 = unlimited)
    cruise_agl: tuple = (3.0, 6.0) # m, per-drone AGL, drawn at reset (below canopy)
    min_clear: float = 0.5         # m, terrain clearance counted as a crash
    # ---- wind
    wind_speed: tuple = (0.0, 4.0)  # m/s, at ref_height
    wind_ref_h: float = 10.0
    canopy_shelter: float = 0.35   # wind factor under canopy (agl < tree height)
    k_drag: float = 0.25           # 1/s, air-relative linear drag, a = k_drag*(w - v)
    gust_sigma: float = 0.5        # m/s, Ornstein-Uhlenbeck std
    gust_tau: float = 5.0          # s
    # ---- contact
    # "flag": collisions are only reported (hit_* flags). "slide": trunks, ground and other UAVs are solid: the UAV is pushed out to
    # the surface and its velocity into it is removed (inelastic, frictionless), so it slides along; the contact is still flagged.
    # Crowns stay soft in both modes (leaves): flagged, never blocking.
    collision: str = "flag"
    # ---- time
    dt: float = 0.02               # s, physics step
    # ---- batch
    n_env: int = 8
    device: str = "cpu"
    seed: int = 0

    @classmethod
    def mountain(cls, **kw) -> "Cfg":
        """Preset G of scripts/sweep_terrain.py: 800 m domain, 120 m relief, eroded ridges (p95 slope ~41 deg)."""
        return cls(**{**dict(size=800.0, res=2.0, relief=120.0, ridge_mix=0.8, octaves=6, wavelength=500.0, warp=0.1,
                             erosion=0.5, erosion_iters=12, erosion_pct=90.0), **kw})

    @property
    def n_cells(self) -> int:
        return int(round(self.size / self.res))
