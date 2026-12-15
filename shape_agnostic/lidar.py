"""2D lidar: simulated by ray marching the world's signed-distance grid, and turned back into points.

A scan is `n_beams` ranges (m) at angles `beam_angles(cfg)` in the sensor frame; 0 = no return
within max_range. The sensor sits at `mount` = (x, y, yaw) in the robot frame (inside the footprint;
the robot's own body is not modelled as an occluder).
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class LidarConfig:
    n_beams: int = 720            # 0.5 deg resolution over 360 deg
    fov_deg: float = 360.0
    max_range: float = 12.0       # m
    min_range: float = 0.05
    hit_eps: float = 0.01         # m; ray marching stops this close to a surface
    noise_std: float = 0.01       # m, range noise (training augmentation and closed-loop eval)
    dropout: float = 0.01         # share of beams that return nothing (augmentation / eval)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)


def beam_angles(cfg: LidarConfig):
    fov = np.deg2rad(cfg.fov_deg)
    if cfg.fov_deg >= 360.0:
        return -np.pi + (np.arange(cfg.n_beams) + 0.5) * (2 * np.pi / cfg.n_beams)
    return np.linspace(-fov / 2, fov / 2, cfg.n_beams)


def simulate_scan(world, pose, mount, cfg: LidarConfig, rng=None, max_iter=300):
    """Ranges (n_beams,) float32 from robot pose (x, y, yaw) in `world` (a WorldMap). rng given ->
    range noise and dropout are added."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    o = np.array([pose[0] + c * mount[0] - s * mount[1], pose[1] + s * mount[0] + c * mount[1]])
    ang = pose[2] + mount[2] + beam_angles(cfg)
    d = np.stack([np.cos(ang), np.sin(ang)], 1)
    t = np.full(len(ang), cfg.min_range)
    hit = np.zeros(len(ang), bool)
    active = np.ones(len(ang), bool)
    for _ in range(max_iter):
        if not active.any():
            break
        idx = np.nonzero(active)[0]
        p = o + t[idx, None] * d[idx]
        inside = world.inside(p)
        sd = world.sdf_at(p)
        h = inside & (sd < cfg.hit_eps)
        hit[idx[h]] = True
        step = np.maximum(sd, cfg.hit_eps)
        t[idx] += np.where(h, 0.0, step)
        done = h | ~inside | (t[idx] > cfg.max_range)
        active[idx[done]] = False
    r = np.where(hit & (t <= cfg.max_range), t, 0.0)
    if rng is not None:
        r = add_noise(r, cfg, rng)
    return r.astype(np.float32)


def add_noise(ranges, cfg: LidarConfig, rng):
    r = np.asarray(ranges, np.float32).copy()
    ok = r > 0
    r[ok] = np.clip(r[ok] + rng.normal(0.0, cfg.noise_std, ok.sum()), cfg.min_range, cfg.max_range)
    if cfg.dropout > 0:
        r[rng.random(len(r)) < cfg.dropout] = 0.0
    return r


def scan_points(ranges, mount, cfg: LidarConfig):
    """Robot-frame (x, y) of every return, and of every beam's end (no return -> max_range), (n, 2)
    each, plus the sensor position (2,)."""
    ranges = np.asarray(ranges, np.float32)
    ang = mount[2] + beam_angles(cfg)
    rr = np.where(ranges > 0, ranges, cfg.max_range)
    c, s = np.cos(ang), np.sin(ang)
    ends = np.stack([mount[0] + rr * c, mount[1] + rr * s], 1)
    hits = ends[ranges > 0]
    return hits, ends, np.asarray(mount[:2], np.float32)
