"""Ground-truth 2D world for one episode: a signed-distance grid of every obstacle footprint and of the
edge of the drivable area. Used by the lidar simulator (ray marching), the expert (its C-space) and
collision checks of the robot's footprint. Never seen by the policy, which only gets lidar."""
import numpy as np

from .shapes import rotate


def _obstacle_sdf(p, X, Y):
    from jackal_nav_sim.expert import footprint_sdf
    return footprint_sdf(p, X, Y)


class WorldMap:
    """sdf[i, j]: signed distance (m) from the centre of cell (i, j) (x = x0 + (i + 0.5) res,
    y = y0 + (j + 0.5) res) to the nearest obstacle or edge of the drivable area; negative inside.
    Values are truncated at `trunc` (a lower bound beyond it, which is all ray marching needs)."""

    def __init__(self, obstacles, bounds, boundary=None, res=0.05, trunc=3.0):
        self.res = float(res)
        xmin, xmax, ymin, ymax = bounds
        self.x0, self.y0 = float(xmin), float(ymin)
        self.nx = int(np.ceil((xmax - xmin) / res))
        self.ny = int(np.ceil((ymax - ymin) / res))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * res
        if boundary is not None:
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            sdf = np.minimum(np.broadcast_to(boundary(X, Y), X.shape).astype(np.float32), trunc)
        else:
            sdf = np.full((self.nx, self.ny), trunc, np.float32)
        sdf = np.array(sdf, np.float32)
        for p in obstacles:
            reach = p.footprint_radius() + trunc
            i0, i1 = np.searchsorted(xs, [p.x - reach, p.x + reach])
            j0, j1 = np.searchsorted(ys, [p.y - reach, p.y + reach])
            if i1 <= i0 or j1 <= j0:
                continue
            Xw, Yw = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
            sdf[i0:i1, j0:j1] = np.minimum(sdf[i0:i1, j0:j1], _obstacle_sdf(p, Xw, Yw))
        self.sdf = sdf
        self.trunc = trunc
        self.bounds = (self.x0, self.x0 + self.nx * res, self.y0, self.y0 + self.ny * res)
        self.obstacles = list(obstacles)
        self.boundary = boundary

    @classmethod
    def for_episode(cls, env, layout, obstacles, res=0.05, margin=1.0, trunc=3.0):
        from .worlds import world_bounds
        return cls(obstacles, world_bounds(env, layout, margin), env.boundary_sdf, res, trunc)

    def regrid(self, res, bounds=None):
        """Same world on another grid (e.g. the expert's 0.1 m grid over a sub-region)."""
        return WorldMap(self.obstacles, bounds or self.bounds, self.boundary, res, self.trunc)

    def inside(self, pts):
        pts = np.atleast_2d(pts)
        x1, y1 = self.x0 + self.nx * self.res, self.y0 + self.ny * self.res
        return (pts[:, 0] >= self.x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= self.y0) & (pts[:, 1] <= y1)

    def sdf_at(self, pts):
        """Bilinear signed distance at world points (..., 2). Outside the grid: -1 (not drivable)."""
        pts = np.asarray(pts, float)
        shp = pts.shape[:-1]
        pts = pts.reshape(-1, 2)
        r = self.res
        u = np.clip((pts[:, 0] - self.x0) / r - 0.5, 0, self.nx - 1.001)
        v = np.clip((pts[:, 1] - self.y0) / r - 0.5, 0, self.ny - 1.001)
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - i, v - j
        s = self.sdf
        out = ((1 - fu) * (1 - fv) * s[i, j] + fu * (1 - fv) * s[i + 1, j]
               + (1 - fu) * fv * s[i, j + 1] + fu * fv * s[i + 1, j + 1])
        out = np.where(self.inside(pts), out, -1.0)
        return out.reshape(shp)

    def footprint_clearance(self, fp_points, poses):
        """Clearance (m) of a footprint at world poses (N, 3): min over the footprint's sample points
        (Footprint.sample_points()) of the signed distance. < 0 means a collision."""
        poses = np.atleast_2d(np.asarray(poses, float))
        pts = rotate(fp_points[None], poses[:, 2, None]) + poses[:, None, :2]     # (N, M, 2)
        return self.sdf_at(pts).min(-1)
