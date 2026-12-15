"""PyTorch dataset: lidar scan + footprint -> local C-space (computed on the fly), goal, velocity, and the
expert's future (x, y, yaw) as normalised per-step increments.

The footprint never reaches the model as a parameter vector: its only way in is the C-space, so the
policy has to read "where can this robot be, at which heading" from the map.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .cspace import LocalMapConfig, local_cspace
from .lidar import LidarConfig, add_noise, beam_angles
from .shapes import Footprint

INDEX_KEYS = ("scans", "traj", "valid", "cur_vel", "goal_robot", "split", "episode_ids", "episode_mount")


def load_index(root):
    root = Path(root)
    d = np.load(root / "all_samples.npz")
    idx = {k: d[k] for k in INDEX_KEYS}
    idx["shapes"] = json.loads((root / "shapes.json").read_text())
    idx["meta"] = json.loads((root / "meta.json").read_text())
    idx["episode_family"] = d["episode_family"]
    idx["episode_world"] = d["episode_world"]
    return idx


# ----------------------------------------------------------------------------- preprocessing (shared)
def encode_goal(goal_xy, goal_clip):
    """Goal (x, y) in the robot frame -> (cos, sin, min(d, clip) / clip)."""
    g = np.asarray(goal_xy, np.float32)
    d = np.linalg.norm(g, axis=-1, keepdims=True)
    th = np.arctan2(g[..., 1:2], g[..., 0:1])
    return np.concatenate([np.cos(th), np.sin(th), np.minimum(d, goal_clip) / goal_clip], -1).astype(np.float32)


def encode_velocity(vel, vel_scale):
    return (np.asarray(vel, np.float32) / np.asarray(vel_scale, np.float32)).astype(np.float32)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_steps(traj):
    """(..., H, 3) keypoints [x, y, yaw] -> per-step increments; the yaw increment is wrapped."""
    traj = np.asarray(traj, np.float32)
    prev = np.concatenate([np.zeros_like(traj[..., :1, :]), traj[..., :-1, :]], axis=-2)
    d = traj - prev
    d[..., 2] = wrap(d[..., 2])
    return d


class StepNormalizer:
    """Per-step increments (dx, dy, dyaw) standardised per axis with train-set mean / std; denormalize
    integrates them back to keypoints (yaw wrapped to [-pi, pi))."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float32)
        self.std = np.maximum(np.asarray(std, np.float32), 1e-4)

    @classmethod
    def fit(cls, traj):
        d = to_steps(traj).reshape(-1, traj.shape[-1])
        return cls(d.mean(0), d.std(0))

    def normalize(self, traj):
        return (to_steps(traj) - self.mean) / self.std

    def denormalize(self, steps_n):
        if isinstance(steps_n, torch.Tensor):
            m = torch.as_tensor(self.mean, device=steps_n.device, dtype=steps_n.dtype)
            s = torch.as_tensor(self.std, device=steps_n.device, dtype=steps_n.dtype)
            out = torch.cumsum(steps_n * s + m, dim=-2)
            return torch.cat([out[..., :2], torch.remainder(out[..., 2:] + np.pi, 2 * np.pi) - np.pi], -1)
        out = np.cumsum(steps_n * self.std + self.mean, axis=-2)
        out[..., 2] = wrap(out[..., 2])
        return out

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class KernelCache:
    """Footprint kernels per (episode, n_theta, res); built lazily in each worker."""

    def __init__(self, shapes, map_cfg):
        self.shapes, self.map_cfg, self.cache = shapes, map_cfg, {}

    def __call__(self, e):
        if e not in self.cache:
            fp = Footprint.from_dict(self.shapes[e])
            self.cache[e] = fp.kernels(self.map_cfg.n_theta, self.map_cfg.res)
        return self.cache[e]


def augment_scan(ranges, lidar_cfg, rng, sector_dropout=0.2):
    r = add_noise(ranges, lidar_cfg, rng)
    if rng.random() < sector_dropout:                     # an occluded / absorbing sector
        ang = beam_angles(lidar_cfg)
        c = rng.uniform(-np.pi, np.pi)
        w = np.deg2rad(rng.uniform(5, 30))
        r[np.abs(wrap(ang - c)) < w / 2] = 0.0
    return r


class ShapeNavDataset(Dataset):
    def __init__(self, cfg, split, normalizer=None, index=None, augment=None):
        """cfg: train_config.Config (cfg.lidar / cfg.local_map filled from the dataset, see `dataset_maps`)."""
        dc = cfg.data
        self.cfg = cfg
        idx = index if index is not None else load_index(dc.root)
        keep = (idx["split"] == split) & idx["valid"]
        if not keep.any():
            raise ValueError(f"no valid frames for split {split!r} in {dc.root}")
        self.rows = np.nonzero(keep)[0]
        H = dc.horizon
        self.scans = idx["scans"]                 # all frames (indexed through rows)
        self.traj = idx["traj"][keep][:, :H].astype(np.float32)
        self.vel = idx["cur_vel"][keep].astype(np.float32)
        self.goal = idx["goal_robot"][keep][:, :2].astype(np.float32)
        self.episode_ids = idx["episode_ids"][keep]
        self.mounts = idx["episode_mount"]
        self.families = idx["episode_family"]
        self.normalizer = normalizer or StepNormalizer.fit(self.traj)
        self.steps = self.normalizer.normalize(self.traj).astype(np.float32)
        self.augment = dc.augment if augment is None else augment
        self.lidar_cfg = LidarConfig.from_dict(cfg.lidar)
        self.map_cfg = LocalMapConfig.from_dict(cfg.local_map)
        self.kernels = KernelCache(idx["shapes"], self.map_cfg)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        dc = self.cfg.data
        e = int(self.episode_ids[i])
        ranges = self.scans[self.rows[i]].astype(np.float32)
        if self.augment:
            ranges = augment_scan(ranges, self.lidar_cfg, np.random.default_rng(), dc.sector_dropout)
        cs, vis = local_cspace(ranges, self.mounts[e], self.kernels(e), self.lidar_cfg, self.map_cfg)
        return {
            "cspace": torch.from_numpy(cs.astype(np.float16)),             # (n_theta, nx, ny), metres
            "visible": torch.from_numpy(vis),                                # (nx, ny) uint8
            "goal": torch.from_numpy(encode_goal(self.goal[i], dc.goal_clip)),
            "vel": torch.from_numpy(encode_velocity(self.vel[i], dc.vel_scale)),
            "steps": torch.from_numpy(self.steps[i]),
            "traj": torch.from_numpy(self.traj[i]),
            "vel_raw": torch.from_numpy(self.vel[i]),
            "episode": torch.tensor(e),
        }


def dataset_maps(cfg, meta):
    """Fill cfg.lidar / cfg.local_map from the dataset's meta (+ data.local_map overrides)."""
    cfg.lidar = dict(meta["lidar"])
    cfg.local_map = {**meta["local_map"], **(cfg.data.local_map or {})}
    return cfg
