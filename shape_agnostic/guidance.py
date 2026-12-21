"""C-space guidance at sampling time: nudge the waypoints out of C-obstacles of the policy's own input.

Uses only what the policy already has (the local C-space from this scan and the footprint); no
ground truth. At each guided denoising step:

  1. predict where the sample ends up: x1_hat = x + (1 - t) v (flow matching's straight path);
  2. integrate it to poses and look up their clearance in a *signed* version of the local C-space
     (positive outside C-obstacles as before, negative inside: minus the distance to the nearest free
     cell, so a waypoint already inside still gets a direction out);
  3. every waypoint with clearance below `margin` gets the smallest (x, y) move that would bring it to
     the margin to first order: strength * (margin - c) * g / |g|^2, with g the clearance gradient
     in (x, y), capped at `max_push` m;
  4. the moves are smoothed along the plan (so no kinks), turned back into per-step increments and
     added to x.

Headings are looked up as predicted but never pushed: the tracker follows (x, y) and ignores the planned
yaw, so rotating a waypoint would only hide a collision, not avoid it.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch

from .cspace import lookup_torch


@dataclass
class GuidanceConfig:
    margin: float = 0.10        # m; the expert's safety margin
    strength: float = 0.5       # share of the first-order correction applied per guided step
    start: float = 0.5          # guide the denoising steps with t >= start (and the final sample)
    max_push: float = 0.15      # m per waypoint per step
    smooth: float = 1.5         # Gaussian sigma along the plan, in waypoints (0 = off)

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))

    def to_dict(self):
        return asdict(self)


def signed_cspace(cs, res):
    """(n_theta, nx, ny) clearance, 0 inside C-obstacles -> same outside, minus the distance to the nearest
    free cell inside (0 on the boundary cells, -res one cell further in, ...)."""
    out = cs.astype(np.float32).copy()
    for k in range(cs.shape[0]):
        inside = cs[k] <= 0
        if inside.any():
            d = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            out[k][inside] = -(d[inside] - 1.0) * res
    return out


def _gauss(sigma, device):
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=device, dtype=torch.float32) / sigma) ** 2)
    return (k / k.sum()).view(1, 1, -1)


class CSpaceGuide:
    """Callable on normalised step increments (n, T, 3) -> corrected (n, T, 3)."""

    def __init__(self, cspace, map_cfg, normalizer, cfg: GuidanceConfig, device):
        self.cfg, self.map_cfg = cfg, map_cfg
        self.field = torch.from_numpy(signed_cspace(cspace, map_cfg.res))[None].to(device)
        self.mean = torch.as_tensor(normalizer.mean, device=device, dtype=torch.float32)
        self.std = torch.as_tensor(normalizer.std, device=device, dtype=torch.float32)
        self.kernel = _gauss(cfg.smooth, device) if cfg.smooth > 0 else None
        self.pushes = 0                       # waypoints moved, for logging

    def poses(self, x):
        return torch.cumsum(x.float() * self.std + self.mean, dim=1)

    def clearance(self, x):
        p = self.poses(x)
        return lookup_torch(self.field, p.reshape(1, -1, 3), self.map_cfg).view(p.shape[:2])

    def __call__(self, x):
        c = self.cfg
        with torch.enable_grad():
            p = self.poses(x).detach().requires_grad_(True)
            clr = lookup_torch(self.field, p.reshape(1, -1, 3), self.map_cfg).view(p.shape[:2])
            g = torch.autograd.grad(clr.sum(), p)[0][..., :2]                       # (n, T, 2)
        clr = clr.detach()
        need = (c.margin - clr).clamp(min=0)
        g2 = (g * g).sum(-1, keepdim=True)
        ok = (need > 0)[..., None] & (g2 > 1e-6)
        move = torch.where(ok, c.strength * need[..., None] * g / g2.clamp(min=1e-6), torch.zeros_like(g))
        n = move.norm(dim=-1, keepdim=True)
        move = move * (c.max_push / n.clamp(min=c.max_push))                       # cap the length
        self.pushes += int(ok.sum())
        if not ok.any():
            return x
        if self.kernel is not None:                                                 # smooth along the plan
            r = self.kernel.shape[-1] // 2
            m = move.transpose(1, 2).reshape(-1, 1, move.shape[1])
            m = torch.nn.functional.conv1d(torch.nn.functional.pad(m, (r, r), mode="replicate"), self.kernel)
            move = m.view(move.shape[0], 2, -1).transpose(1, 2)
        d = torch.diff(move, dim=1, prepend=torch.zeros_like(move[:, :1]))          # poses -> increments
        out = x.clone()
        out[..., :2] = x[..., :2] + d / self.std[:2]
        return out
