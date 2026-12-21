"""Deployment wrapper: lidar scan + robot footprint + goal + velocity -> keypoints (H, 3) [x, y, yaw]
in the robot frame, 0.1 s apart.

  runner = ShapeAgnosticRunner("runs/option_a/best.pt")
  runner.set_robot(footprint, lidar_mount)          # any shape; kernels are built once
  keypoints = runner.act(ranges, goal_xy, (v, w), pose=world_pose)

Each call draws k samples and keeps one:
  select="consistent"  the sample closest to the previous plan (the medoid on the first call), so the
                       robot does not switch sides of an obstacle at every replan (as in flownav);
  filter_collisions    first drop samples that put the footprint inside a C-obstacle of this scan's
                       local C-space (if any sample is left). Off by default, so evaluations measure
                       the learned policy itself.
  guidance             a dict of guidance.GuidanceConfig (or {} for the defaults): while sampling, nudge
                       the waypoints out of this scan's C-obstacles. Off by default.
"""
import numpy as np
import torch

from .cspace import LocalMapConfig, local_cspace, lookup_numpy
from .data import StepNormalizer, encode_goal, encode_velocity
from .guidance import CSpaceGuide, GuidanceConfig
from .lidar import LidarConfig
from .model import FlowPolicy
from .train_config import Config


def _to_frame(pts, frame):
    c, s = np.cos(frame[2]), np.sin(frame[2])
    dx, dy = pts[:, 0] - frame[0], pts[:, 1] - frame[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def _to_world(pts, frame):
    c, s = np.cos(frame[2]), np.sin(frame[2])
    return np.stack([frame[0] + c * pts[:, 0] - s * pts[:, 1], frame[1] + s * pts[:, 0] + c * pts[:, 1]], 1)


class ShapeAgnosticRunner:
    def __init__(self, checkpoint, device=None, k=8, steps=None, select="consistent", filter_collisions=False,
                 guidance=None):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.cfg = Config.from_dict(ck["config"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = FlowPolicy(self.cfg)
        self.model.load_state_dict(ck["ema"]["model"])
        self.model.to(self.device).eval()
        self.normalizer = StepNormalizer(**ck["normalizer"])
        self.lidar_cfg = LidarConfig.from_dict(self.cfg.lidar)
        self.map_cfg = LocalMapConfig.from_dict(self.cfg.local_map)
        self.k, self.steps = k, steps or self.cfg.train.flow_steps
        self.select, self.filter = select, filter_collisions
        self.guidance = None if guidance is None else GuidanceConfig.from_dict(guidance)
        self.kernels = self.mount = None
        self.prev = None                         # previous plan, world (x, y)
        self.last = {}

    def set_robot(self, footprint, mount=(0.0, 0.0, 0.0)):
        self.footprint = footprint
        self.kernels = footprint.kernels(self.map_cfg.n_theta, self.map_cfg.res)
        self.mount = np.asarray(mount, np.float32)
        self.reset()

    def reset(self):
        self.prev = None

    @torch.no_grad()
    def act(self, ranges, goal_xy, vel, pose=None):
        if self.kernels is None:
            raise RuntimeError("call set_robot(footprint, mount) first")
        dc = self.cfg.data
        cs, vis = local_cspace(np.asarray(ranges, np.float32), self.mount, self.kernels, self.lidar_cfg, self.map_cfg)
        batch = {
            "cspace": torch.from_numpy(cs)[None].to(self.device),
            "visible": torch.from_numpy(vis)[None].to(self.device),
            "goal": torch.from_numpy(encode_goal(np.asarray(goal_xy[:2], np.float32), dc.goal_clip))[None].to(self.device),
            "vel": torch.from_numpy(encode_velocity(np.asarray(vel, np.float32), dc.vel_scale))[None].to(self.device),
        }
        amp = self.device.type == "cuda" and self.cfg.train.amp
        guide = None
        if self.guidance is not None:
            guide = CSpaceGuide(cs, self.map_cfg, self.normalizer, self.guidance, self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            s = self.model.sample(batch, k=self.k, steps=self.steps, guide=guide,
                                  guide_start=self.guidance.start if guide else 0.5)
        samples = self.normalizer.denormalize(s.float())[0].cpu().numpy()       # (k, H, 3)
        clear = lookup_numpy(cs, samples, self.map_cfg).min(-1)                   # (k,)
        cand = np.arange(self.k)
        if self.filter and (clear > 0).any():
            cand = cand[clear > 0]
        if self.select == "consistent" and self.prev is not None and pose is not None:
            prev = _to_frame(self.prev, pose)
            n = min(len(prev), samples.shape[1])
            d = np.linalg.norm(samples[cand, :n, :2] - prev[None, :n], axis=-1).mean(-1)
            pick = cand[int(np.argmin(d))]
        elif self.select == "first":
            pick = cand[0]
        else:                                        # medoid of the candidates
            xy = samples[cand, :, :2]
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1).mean(-1).sum(-1)
            pick = cand[int(np.argmin(d))]
        out = samples[pick]
        if pose is not None:
            self.prev = _to_world(out[:, :2], pose)
        self.last = {"samples": samples, "clearance": clear, "pick": int(pick), "cspace": cs, "visible": vis,
                     "guided_waypoints": guide.pushes if guide else 0}
        return out
