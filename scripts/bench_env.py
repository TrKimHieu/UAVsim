"""Throughput of the native batched env (UAV-steps per second = envs x agents x control steps / wall time) and what it costs to build worlds.
    python scripts/bench_env.py [cpu|cuda] [size=100]
Control step = 5 physics steps (dt 0.02) + sensors + task. Run it on the machine you will train on: numbers do not transfer between GPUs.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg
from uavsim.env import UAVEnv
from uavsim.task import PointGoalTask

dev = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
size = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
res = 1.0 if size <= 100 else 0.5
print(f"device {dev}, world {size:.0f} m @ {res} m; {torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'}")
cases = [(16, ()), (16, ("lidar2d",)), (64, ("lidar2d",)), (128, ("lidar2d",)), (64, ("lidar2d", "depth", "imu", "gnss"))]
cases += [(256, ()), (1024, ())] if dev == "cuda" else []
for E, sensors in cases:
    t0 = time.time()
    env = UAVEnv(Cfg(n_env=E, n_uav=1, size=size, res=res, seed=0, device=dev), PointGoalTask(), sensors=sensors)
    build = time.time() - t0
    a = torch.rand(E, 1, 3, device=dev) * 2 - 1
    for _ in range(5):
        env.step(a)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time(); n = 30
    for _ in range(n):
        env.step(a)
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"E={E:4d} sensors={'+'.join(sensors) or 'none':24s} build {build:6.1f} s ({build / E:4.2f} s/world)   "
          f"{E * n / dt:9.0f} UAV-steps/s   ({dt / n * 1000:6.1f} ms per control step)")
