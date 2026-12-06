"""Roll out a scripted wander policy in 2D, save scene + trajectory, build the USD.
    python scripts/demo.py [seed] [mountain] [species]    # species: trees = hulls of the real meshes in assets/species.json
"""
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg, Sim
from uavsim.export import rollout, save

args = [a for a in sys.argv[1:] if a not in ("mountain", "species")]
seed = int(args[0]) if args else 0
species = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "species.json") if "species" in sys.argv else None
cfg = (Cfg.mountain if "mountain" in sys.argv else Cfg)(n_env=1, n_uav=4, seed=seed, species_file=species)
sim = Sim(cfg)
turn = torch.zeros(1, cfg.n_uav)


def wander(s):
    global turn
    turn = 0.97 * turn + 0.25 * torch.randn(turn.shape, generator=sim.gen)
    # slow down and turn away from trunks that are close ahead
    near = (s["trunk_clearance"] < 3.0).float()
    fwd = 0.6 * (1 - 0.8 * near)
    return torch.stack([fwd, torch.zeros_like(fwd), (turn + near).clamp(-1, 1)], -1)


traj = rollout(sim, wander, seconds=40.0, env=0)
os.makedirs("outputs", exist_ok=True)
sim.world.save("outputs/scene.npz"); save("outputs/traj.npz", traj)
sim.world.export_maps("outputs/maps")     # height16/slope16/wet16/density16 PNG: editable, reloadable via Cfg(terrain_png=...)
print("tree hits:", int(traj["hit_tree"].sum()), "uav hits:", int(traj["hit_uav"].sum()))
subprocess.check_call([sys.executable, "isaac/build_usd.py", "outputs/scene.npz", "outputs/traj.npz", "outputs/scene.usda"])
