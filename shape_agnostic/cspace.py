"""Configuration space (x, y, theta) of a footprint, from a 2D map.

Local C-space (the policy's input), built from one lidar scan in the robot frame:
  1. occupancy: lidar returns rasterised on a robot-centred grid (x forward, y left); "visible" = the
     area swept by the beams (free as far as the lidar knows);
  2. distance field: distance (m) from every cell to the nearest return (cv2.distanceTransform);
  3. C-space: for each heading theta_k = 2 pi k / n_theta (relative to the robot's current heading),
     grayscale erosion of the distance field with the footprint rotated by theta_k. The value at
     (k, i, j) is the clearance of the robot placed at cell (i, j) with heading theta_k: <= 0 inside
     a C-obstacle (the Minkowski sum of the obstacles and the reflected footprint), > 0 free, and it
     grows with the distance to the nearest obstacle. Clipped at `clip` m.

Unknown space (behind obstacles, out of range) counts as free in the clearance; the separate
`visible` mask tells the model what the lidar actually saw.

The expert uses the same erosion on the ground-truth signed-distance grid (`global_cspace`).

Grid convention everywhere: array index [i, j] <-> cell centre (x0 + (i + 0.5) res, y0 + (j + 0.5) res).
"""
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .lidar import scan_points


@dataclass
class LocalMapConfig:
    x_range: list = field(default_factory=lambda: [-4.0, 8.0])    # m, robot frame (forward)
    y_range: list = field(default_factory=lambda: [-6.0, 6.0])    # m (left)
    res: float = 0.1                                                # m per cell
    n_theta: int = 16                                               # heading bins over 360 deg
    clip: float = 1.0                                               # m; clearance is clipped to [.., clip]

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)

    @property
    def shape(self):
        return (int(round((self.x_range[1] - self.x_range[0]) / self.res)),
                int(round((self.y_range[1] - self.y_range[0]) / self.res)))


# ----------------------------------------------------------------------------- local (from lidar)
def _cells(xy, x0, y0, res, shape):
    i = np.floor((xy[:, 0] - x0) / res).astype(np.int64)
    j = np.floor((xy[:, 1] - y0) / res).astype(np.int64)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    return i[ok], j[ok]


def scan_to_grids(ranges, mount, lidar_cfg, map_cfg: LocalMapConfig):
    """(hits, visible) uint8 grids of map_cfg.shape. hits = cells with a lidar return; visible = cells
    inside the polygon of beam end points (what the lidar swept)."""
    shape = map_cfg.shape
    x0, y0, res = map_cfg.x_range[0], map_cfg.y_range[0], map_cfg.res
    hits_xy, ends, origin = scan_points(ranges, mount, lidar_cfg)
    hits = np.zeros(shape, np.uint8)
    i, j = _cells(hits_xy, x0, y0, res, shape)
    hits[i, j] = 1
    # cv2 draws in (col, row) = (j, i) pixel coordinates; pixel centres are at integer coordinates
    poly = np.concatenate([origin[None], ends], 0)
    pix = np.stack([(poly[:, 1] - y0) / res - 0.5, (poly[:, 0] - x0) / res - 0.5], 1)
    visible = np.zeros(shape, np.uint8)
    if lidar_cfg.fov_deg >= 360.0:
        cv2.fillPoly(visible, [np.round(pix[1:] * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    else:
        cv2.fillPoly(visible, [np.round(pix * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    visible |= hits
    return hits, visible


def distance_field(hits, res, far=None):
    """Distance (m) from each cell centre to the nearest hit cell centre; `far` where there are no hits."""
    if not hits.any():
        return np.full(hits.shape, far if far is not None else 1e3, np.float32)
    d = cv2.distanceTransform((hits == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (d * res).astype(np.float32)


def erode_cspace(field, kernels, border_value):
    """field: (nx, ny) float32 (signed) distance; kernels: list of footprint kernels (one per heading).
    Returns (n_theta, nx, ny): min of `field` over the footprint at each cell and heading."""
    field = np.ascontiguousarray(field, np.float32)
    return np.stack([cv2.erode(field, k, borderType=cv2.BORDER_CONSTANT, borderValue=float(border_value))
                     for k in kernels])


def local_cspace(ranges, mount, kernels, lidar_cfg, map_cfg: LocalMapConfig):
    """C-space clearance (n_theta, nx, ny) float32 in [.., clip], and the visible mask (nx, ny) uint8.
    kernels = footprint.kernels(map_cfg.n_theta, map_cfg.res)."""
    hits, visible = scan_to_grids(ranges, mount, lidar_cfg, map_cfg)
    dist = np.minimum(distance_field(hits, map_cfg.res, far=map_cfg.clip), map_cfg.clip)
    cs = erode_cspace(dist, kernels, border_value=map_cfg.clip)
    return cs, visible


# ----------------------------------------------------------------------------- lookups
def lookup_numpy(cs, poses, map_cfg: LocalMapConfig, outside=None):
    """Clearance at continuous robot-frame poses (..., 3): trilinear, circular in heading (same as
    lookup_torch). Outside the window -> `outside` (default clip)."""
    poses = np.asarray(poses, float)
    shp = poses.shape[:-1]
    p = poses.reshape(-1, 3)
    n_theta, nx, ny = cs.shape
    res = map_cfg.res
    u = (p[:, 0] - map_cfg.x_range[0]) / res - 0.5
    v = (p[:, 1] - map_cfg.y_range[0]) / res - 0.5
    inside = (u >= 0) & (u <= nx - 1) & (v >= 0) & (v <= ny - 1)
    u, v = np.clip(u, 0, nx - 1.001), np.clip(v, 0, ny - 1.001)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - j
    w = (p[:, 2] % (2 * np.pi)) / (2 * np.pi) * n_theta
    k0 = np.floor(w).astype(int) % n_theta
    k1 = (k0 + 1) % n_theta
    fw = w - np.floor(w)
    out = []
    for k in (k0, k1):
        out.append((1 - fu) * (1 - fv) * cs[k, i, j] + fu * (1 - fv) * cs[k, i + 1, j]
                   + (1 - fu) * fv * cs[k, i, j + 1] + fu * fv * cs[k, i + 1, j + 1])
    val = (1 - fw) * out[0] + fw * out[1]
    val = np.where(inside, val, map_cfg.clip if outside is None else outside)
    return val.reshape(shp)


def lookup_torch(cs, poses, map_cfg: LocalMapConfig):
    """Batched lookup on the GPU. cs: (B, n_theta, nx, ny), poses: (B, ..., 3) robot frame.
    Returns (B, ...) clearance; trilinear with circular heading; outside the window -> clip."""
    import torch
    import torch.nn.functional as F
    B, n_theta, nx, ny = cs.shape
    shp = poses.shape[1:-1]
    p = poses.reshape(B, -1, 3).float()
    res = map_cfg.res
    u = (p[..., 0] - map_cfg.x_range[0]) / res - 0.5               # cell index along x
    v = (p[..., 1] - map_cfg.y_range[0]) / res - 0.5
    w = torch.remainder(p[..., 2], 2 * np.pi) / (2 * np.pi) * n_theta
    vol = torch.cat([cs, cs[:, :1]], dim=1).float().unsqueeze(1)     # (B, 1, n_theta + 1, nx, ny), wraps
    # grid_sample's last coordinate indexes the last dim: (ny, nx, n_theta+1) <- (v, u, w)
    g = torch.stack([v / (ny - 1) * 2 - 1, u / (nx - 1) * 2 - 1, w / n_theta * 2 - 1], -1)
    val = F.grid_sample(vol, g.view(B, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True)
    val = val.view(B, -1)
    inside = (u >= 0) & (u <= nx - 1) & (v >= 0) & (v <= ny - 1)
    val = torch.where(inside, val, torch.full_like(val, map_cfg.clip))
    return val.view(B, *shp)


# ----------------------------------------------------------------------------- global (expert)
class GlobalCSpace:
    """Ground-truth C-space of a footprint over a WorldMap grid: clear[k, i, j] = clearance (m) of the
    footprint at cell (i, j) with world heading 2 pi k / n_theta; negative = collision."""

    def __init__(self, world, footprint, n_theta=32, pad=None):
        self.world = world
        self.res = world.res
        self.x0, self.y0 = world.x0, world.y0
        self.n_theta = n_theta
        self.kernels = footprint.kernels(n_theta, world.res, pad)
        self.clear = erode_cspace(world.sdf, self.kernels, border_value=-1.0)

    def lookup(self, poses):
        """Clearance at continuous world poses (..., 3): bilinear in (x, y); between two heading bins
        the smaller of the two (conservative)."""
        poses = np.asarray(poses, float)
        shp = poses.shape[:-1]
        p = poses.reshape(-1, 3)
        _, nx, ny = self.clear.shape
        u = np.clip((p[:, 0] - self.x0) / self.res - 0.5, 0, nx - 1.001)
        v = np.clip((p[:, 1] - self.y0) / self.res - 0.5, 0, ny - 1.001)
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - i, v - j
        w = (p[:, 2] % (2 * np.pi)) / (2 * np.pi) * self.n_theta
        k0 = np.floor(w).astype(int) % self.n_theta
        k1 = (k0 + 1) % self.n_theta
        c = self.clear
        vals = [(1 - fu) * (1 - fv) * c[k, i, j] + fu * (1 - fv) * c[k, i + 1, j]
                + (1 - fu) * fv * c[k, i, j + 1] + fu * fv * c[k, i + 1, j + 1] for k in (k0, k1)]
        on_bin = (w - np.floor(w)) < 1e-6          # exactly on a bin: that bin only
        return np.where(on_bin, vals[0], np.minimum(*vals)).reshape(shp)
