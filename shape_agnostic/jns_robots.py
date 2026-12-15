"""Jackals carrying a load: new robot shapes for the jackal-nav-sim (Isaac Sim) evaluation.

Each robot is the Jackal's chassis (0.508 x 0.430 m) plus rigid boxes bolted on top. One definition gives
  - its 2D footprint (a shapes.Footprint, union of the chassis and the loads' outlines): what the policy
    plans with, and what the collisions are scored on,
  - the boxes drawn on the robot in Isaac (visual only, no physics: the Jackal's own body still collides
    physically, and the geometric scoring catches the load).

  jackal_tray   a 0.9 m wide tray across the robot              (wide: needs the full width of a door)
  jackal_rack   a 1.15 m long rack sticking out behind           (long: the back swings out when it turns)
  jackal_arm    an arm reaching 0.44 m out on the left side      (asymmetric, like the L-shapes)

Coordinates: robot frame, metres, x forward, y left, z up from the ground (base_link).
"""
import numpy as np

from .shapes import Footprint, rect

CHASSIS = (-0.254, 0.254, -0.215, 0.215)

# name: (description, [(x0, x1, y0, y1, z0, z1, rgb), ...])
LOADS = {
    "jackal_tray": ("Jackal + 0.9 m wide tray", [
        (-0.20, 0.20, -0.45, 0.45, 0.27, 0.31, (0.95, 0.55, 0.10)),
        (-0.12, 0.08, -0.30, -0.08, 0.31, 0.46, (0.55, 0.35, 0.20)),       # cargo boxes on the tray
        (-0.10, 0.12, 0.10, 0.36, 0.31, 0.42, (0.55, 0.35, 0.20)),
    ]),
    "jackal_rack": ("Jackal + 1.15 m rack behind", [
        (-0.90, 0.20, -0.20, 0.20, 0.27, 0.31, (0.95, 0.55, 0.10)),
        (-0.86, -0.82, -0.20, 0.20, 0.31, 0.60, (0.30, 0.30, 0.30)),       # back frame
        (-0.80, -0.30, -0.16, 0.16, 0.31, 0.50, (0.55, 0.35, 0.20)),       # cargo
    ]),
    "jackal_arm": ("Jackal + 0.44 m arm on the left", [
        (-0.08, 0.08, 0.10, 0.65, 0.30, 0.36, (0.95, 0.55, 0.10)),
        (-0.04, 0.10, 0.55, 0.65, 0.20, 0.36, (0.30, 0.30, 0.30)),         # gripper hanging down
    ]),
}


def loaded_footprint(name):
    _, boxes = LOADS[name]
    parts = [rect(*CHASSIS)] + [rect(b[0], b[1], b[2], b[3]) for b in boxes]
    fp = Footprint(name, parts, {"base": "jackal"})
    return fp


def add_load_visuals(stage, robot_path, name):
    """Visual boxes under the robot's base_link (they move with it). No collision or mass."""
    from pxr import Gf, UsdGeom
    _, boxes = LOADS[name]
    root = f"{robot_path}/base_link/load"
    UsdGeom.Xform.Define(stage, root)
    for k, (x0, x1, y0, y1, z0, z1, rgb) in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, f"{root}/box_{k}")
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, z1 - z0))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*rgb)])
    return root


# ----------------------------------------------------------------------------- collision scoring
def _clearance_points(p, pts):
    """Signed distance from points (M, 2) to one jackal-nav-sim obstacle footprint (circle or box)."""
    s = p.spec
    d = pts - np.array([p.x, p.y])
    if s["shape"] == "circle":
        return np.hypot(d[:, 0], d[:, 1]) - s["radius"]
    c, sn = np.cos(p.yaw), np.sin(p.yaw)
    lx, ly = c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]
    qx, qy = np.abs(lx) - s["size"][0] / 2, np.abs(ly) - s["size"][1] / 2
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def footprint_tracker(footprint):
    """A jackal-nav-sim EpisodeTracker that scores collisions with `footprint` (any shape) instead of a
    disc: clearance = min over the footprint's sample points of the distance to each obstacle. Same
    bookkeeping (collisions, static/dynamic, near misses, min clearance) as the original."""
    from jackal_nav_sim.metrics import EpisodeTracker, _SceneContact
    fpts = footprint.sample_points()

    class FootprintTracker(EpisodeTracker):
        def update(self, t, pose, obstacles, dt):
            xy = np.asarray(pose[:2], float)
            self.r.path_length += float(np.linalg.norm(xy - self.last_xy))
            self.last_xy = xy
            self.r.time = t
            c, s = np.cos(pose[2]), np.sin(pose[2])
            pts = np.stack([xy[0] + c * fpts[:, 0] - s * fpts[:, 1], xy[1] + s * fpts[:, 0] + c * fpts[:, 1]], 1)
            new, now = [], set()
            min_dyn = np.inf
            for p in obstacles:
                reach = 15 + max(0.0, p.footprint_radius() - 6.0)
                if abs(p.x - xy[0]) > reach or abs(p.y - xy[1]) > reach:
                    continue
                cl = float(_clearance_points(p, pts).min())
                self.r.min_clearance = min(self.r.min_clearance, cl)
                if p.dynamic:
                    min_dyn = min(min_dyn, cl)
                if cl < 0:
                    now.add(p.name)
                    if p.name not in self.touching:
                        new.append(p)
            if self.boundary is not None:
                cl = float(np.min(self.boundary(pts[:, 0], pts[:, 1])))
                self.r.min_clearance = min(self.r.min_clearance, cl)
                if cl < 0:
                    now.add("scene")
                    if "scene" not in self.touching:
                        new.append(_SceneContact)
            self.r.min_clearance_dynamic = min(self.r.min_clearance_dynamic, min_dyn)
            if min_dyn < self.near:
                self.r.near_miss_time += dt
            for p in new:
                self.r.collisions += 1
                self.r.dynamic_collisions += int(p.dynamic)
                self.r.static_collisions += int(not p.dynamic)
                self.r.collided_with.append(p.name)
                self.r.collision_free = False
            self.touching = now
            return [p.name for p in new]

    return FootprintTracker
