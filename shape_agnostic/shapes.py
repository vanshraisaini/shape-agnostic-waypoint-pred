"""Robot footprints: random shape families, geometry queries and rasterised kernels for the C-space.

A footprint is a union of convex polygons ("parts") in the robot frame: x forward, y left, origin at
the rotation centre (the midpoint of the drive wheels for a differential-drive robot). Unions let the
same code describe convex bodies and non-convex ones (an arm sticking out, a wide front bar).

Families (see `sample_footprint`):
  circle      disc of radius r around the rotation centre
  rectangle   L x W box, rotation centre anywhere along its length
  l_shape     rectangle plus an arm sticking out of one side (asymmetric, non-convex)
  t_shape     rectangle plus a bar wider than the body at its front or back (plough, bumper)
  convex      convex hull of random points in an L x W ellipse (irregular convex body)
  jackal      fixed preset: Clearpath Jackal, 0.508 x 0.430 m
"""
from dataclasses import dataclass, field

import numpy as np

FAMILIES = ("circle", "rectangle", "l_shape", "t_shape", "convex")


# ----------------------------------------------------------------------------- polygon helpers
def rect(x0, x1, y0, y1):
    """Axis-aligned rectangle as a CCW polygon."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def convex_hull(pts):
    """Andrew's monotone chain; returns the hull CCW without repeating the first point."""
    pts = sorted(map(tuple, np.asarray(pts, float)))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def convex_sdf(poly, pts):
    """Signed distance from points (N, 2) to a convex CCW polygon (negative inside)."""
    pts = np.asarray(pts, float)
    a = poly
    b = np.roll(poly, -1, axis=0)
    e = b - a                                                     # (E, 2)
    w = pts[:, None, :] - a[None]                                 # (N, E, 2)
    t = np.clip((w * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0.0, 1.0)
    d = np.linalg.norm(w - t[..., None] * e, axis=-1).min(1)
    inside = ((e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]) >= 0).all(1)
    return np.where(inside, -d, d)


def rotate(pts, theta):
    c, s = np.cos(theta), np.sin(theta)
    pts = np.asarray(pts, float)
    return np.stack([c * pts[..., 0] - s * pts[..., 1], s * pts[..., 0] + c * pts[..., 1]], -1)


# ----------------------------------------------------------------------------- footprint
@dataclass
class Footprint:
    family: str
    parts: list                                  # list of (n_i, 2) CCW convex polygons, robot frame (m)
    params: dict = field(default_factory=dict)   # sampled parameters, for bookkeeping

    def __post_init__(self):
        self.parts = [np.asarray(p, float) for p in self.parts]

    # ---- serialisation (datasets store footprints as JSON)
    def to_dict(self):
        return {"family": self.family, "parts": [p.round(5).tolist() for p in self.parts],
                "params": {k: (round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v)
                           for k, v in self.params.items()}}

    @classmethod
    def from_dict(cls, d):
        return cls(d["family"], [np.asarray(p, float) for p in d["parts"]], dict(d.get("params", {})))

    # ---- geometry
    @property
    def vertices(self):
        return np.concatenate(self.parts, 0)

    @property
    def radius(self):
        """Distance from the rotation centre to the farthest point of the footprint."""
        return float(np.linalg.norm(self.vertices, axis=1).max())

    @property
    def bounds(self):
        v = self.vertices
        return float(v[:, 0].min()), float(v[:, 0].max()), float(v[:, 1].min()), float(v[:, 1].max())

    @property
    def length(self):
        b = self.bounds
        return b[1] - b[0]

    @property
    def width(self):
        """Lateral extent (along y): the narrowest opening it could drive straight through."""
        b = self.bounds
        return b[3] - b[2]

    @property
    def area(self):
        # union area by rasterisation (parts may overlap)
        res = 0.01
        xs = np.arange(self.bounds[0], self.bounds[1] + res, res)
        ys = np.arange(self.bounds[2], self.bounds[3] + res, res)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        return float((self.sdf(np.stack([X.ravel(), Y.ravel()], 1)) <= 0).sum() * res * res)

    def sdf(self, pts):
        """Signed distance (m) from robot-frame points (N, 2) to the footprint, negative inside. Exact
        outside; inside it is the depth into the deepest part (enough for every use here)."""
        pts = np.atleast_2d(pts)
        return np.min([convex_sdf(p, pts) for p in self.parts], axis=0)

    def contains(self, pts):
        return self.sdf(pts) <= 0

    def sample_points(self, spacing=0.03, interior=0.08):
        """Points covering the footprint for collision checks: the outline every `spacing` m plus an
        interior grid every `interior` m (so an obstacle smaller than the robot that is fully inside
        the footprint is still caught)."""
        pts = []
        for p in self.parts:
            for a, b in zip(p, np.roll(p, -1, axis=0)):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
                t = np.arange(n)[:, None] / n
                pts.append(a + t * (b - a))
        x0, x1, y0, y1 = self.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, interior) + interior / 2, np.arange(y0, y1, interior) + interior / 2,
                           indexing="ij")
        grid = np.stack([X.ravel(), Y.ravel()], 1)
        pts.append(grid[self.contains(grid)])
        return np.concatenate(pts, 0)

    def kernel(self, theta, res, pad=None):
        """Footprint rotated by `theta`, rasterised for grayscale erosion on a grid with cell size `res`
        whose array axes are (x, y). Returns an odd-sized uint8 kernel centred on the rotation centre.
        A cell is in the kernel when its centre is within `pad` (default res / 2) of the footprint, so
        parts thinner than a cell are not lost.

        With this kernel, cv2.erode(sdf, kernel)[i, j] = min over the footprint of sdf, i.e. the
        clearance of the footprint placed at cell (i, j) with heading theta (Minkowski sum of the
        obstacles with the reflected footprint, evaluated as a distance)."""
        pad = res / 2 if pad is None else pad
        n = int(np.ceil((self.radius + pad) / res))
        a = np.arange(-n, n + 1) * res
        A, B = np.meshgrid(a, a, indexing="ij")
        pts = np.stack([A.ravel(), B.ravel()], 1)
        local = rotate(pts, -theta)                    # cell offset expressed in the robot frame
        k = (self.sdf(local) <= pad).reshape(A.shape)
        return k.astype(np.uint8)

    def kernels(self, n_theta, res, pad=None):
        """Kernels for headings 2*pi*k/n_theta, k = 0..n_theta-1."""
        return [self.kernel(2 * np.pi * k / n_theta, res, pad) for k in range(n_theta)]

    def world_outline(self, pose):
        """Parts placed at a world pose (x, y, yaw), for plotting."""
        return [rotate(p, pose[2]) + np.asarray(pose[:2]) for p in self.parts]


# ----------------------------------------------------------------------------- families
def circle(r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # circumscribed polygon, so the polygon covers the disc
    rr = r / np.cos(np.pi / n)
    return Footprint("circle", [np.stack([rr * np.cos(a), rr * np.sin(a)], 1)], {"r": r})


def rectangle(L, W, cx=0.0):
    return Footprint("rectangle", [rect(cx - L / 2, cx + L / 2, -W / 2, W / 2)], {"L": L, "W": W, "cx": cx})


def l_shape(L, W, cx, arm_len, arm_thick, arm_x, side):
    """Body L x W plus an arm of thickness `arm_thick` (along x) reaching `arm_len` beyond one side."""
    body = rect(cx - L / 2, cx + L / 2, -W / 2, W / 2)
    y0, y1 = (W / 2 - 0.02, W / 2 + arm_len) if side > 0 else (-W / 2 - arm_len, -W / 2 + 0.02)
    arm = rect(arm_x - arm_thick / 2, arm_x + arm_thick / 2, y0, y1)
    return Footprint("l_shape", [body, arm], {"L": L, "W": W, "cx": cx, "arm_len": arm_len,
                                              "arm_thick": arm_thick, "arm_x": arm_x, "side": side})


def t_shape(L, W, cx, bar_w, bar_d, front):
    """Body L x W plus a bar `bar_w` wide (along y) and `bar_d` deep at the front (or back)."""
    body = rect(cx - L / 2, cx + L / 2, -W / 2, W / 2)
    if front:
        bar = rect(cx + L / 2 - bar_d, cx + L / 2, -bar_w / 2, bar_w / 2)
    else:
        bar = rect(cx - L / 2, cx - L / 2 + bar_d, -bar_w / 2, bar_w / 2)
    return Footprint("t_shape", [body, bar], {"L": L, "W": W, "cx": cx, "bar_w": bar_w, "bar_d": bar_d,
                                              "front": bool(front)})


def convex_blob(rng, L, W, cx, n_pts):
    a = rng.uniform(0, 2 * np.pi, n_pts)
    r = np.sqrt(rng.uniform(0.6, 1.0, n_pts))
    pts = np.stack([cx + L / 2 * r * np.cos(a), W / 2 * r * np.sin(a)], 1)
    # make sure the rotation centre is inside the body
    pts = np.vstack([pts, [[cx + L / 2, 0.0], [cx - L / 2, 0.0], [cx, W / 2], [cx, -W / 2]]])
    return Footprint("convex", [convex_hull(pts)], {"L": L, "W": W, "cx": cx, "n_pts": n_pts})


def jackal():
    return Footprint("jackal", [rect(-0.254, 0.254, -0.215, 0.215)], {"L": 0.508, "W": 0.430})


PRESETS = {
    "jackal": jackal,
    "small_disc": lambda: circle(0.2),
    "big_disc": lambda: circle(0.45),
    "long_cart": lambda: rectangle(1.3, 0.55, -0.35),
    "wide_bot": lambda: rectangle(0.6, 0.95),
    "arm_left": lambda: l_shape(0.6, 0.45, 0.0, 0.4, 0.15, 0.1, +1),
    "plough": lambda: t_shape(0.7, 0.5, -0.1, 0.95, 0.15, True),
}


def sample_footprint(rng, cfg=None, families=None):
    """Random footprint. cfg keys (all optional): families {name: weight}, length [lo, hi], width
    [lo, hi], max_radius, max_width, rot_center [lo, hi] (offset of the body centre from the rotation
    centre, as a fraction of L), arm_len, arm_thick, bar_extra, bar_depth, convex_points."""
    cfg = cfg or {}
    fam_w = dict(families or cfg.get("families") or {f: 1.0 for f in FAMILIES})
    names = list(fam_w)
    p = np.array([fam_w[n] for n in names], float)
    Lr = cfg.get("length", [0.35, 1.3])
    Wr = cfg.get("width", [0.3, 0.95])
    max_r = cfg.get("max_radius", 0.85)
    max_w = cfg.get("max_width", 1.1)
    rc = cfg.get("rot_center", [-0.3, 0.3])
    for _ in range(1000):
        fam = names[rng.choice(len(names), p=p / p.sum())]
        if fam in PRESETS:
            fp = PRESETS[fam]()
        elif fam == "circle":
            fp = circle(rng.uniform(Wr[0] / 2, min(Wr[1] / 2, max_r)))
        else:
            L = rng.uniform(*Lr)
            W = rng.uniform(*Wr)
            cx = rng.uniform(*rc) * L
            if fam == "rectangle":
                fp = rectangle(L, W, cx)
            elif fam == "l_shape":
                thick = rng.uniform(*cfg.get("arm_thick", [0.1, 0.3]))
                fp = l_shape(L, W, cx, rng.uniform(*cfg.get("arm_len", [0.15, 0.45])), min(thick, L),
                             cx + rng.uniform(-0.5, 0.5) * max(L - thick, 0.0), int(rng.choice([-1, 1])))
            elif fam == "t_shape":
                fp = t_shape(L, W, cx, W + rng.uniform(*cfg.get("bar_extra", [0.15, 0.5])),
                             min(rng.uniform(*cfg.get("bar_depth", [0.08, 0.25])), L), bool(rng.random() < 0.7))
            elif fam == "convex":
                fp = convex_blob(rng, L, W, cx, int(rng.integers(*cfg.get("convex_points", [5, 10]))))
            else:
                raise ValueError(f"unknown footprint family {fam!r}; known: {FAMILIES + tuple(PRESETS)}")
        if fp.radius <= max_r and fp.width <= max_w and fp.contains(np.zeros((1, 2)))[0]:
            return fp
    raise RuntimeError("could not sample a footprint within max_radius / max_width; check the shape config")


def get_footprint(spec, rng=None, cfg=None):
    """A preset name, a family name (sampled with rng), or a dict from Footprint.to_dict()."""
    if isinstance(spec, Footprint):
        return spec
    if isinstance(spec, dict):
        return Footprint.from_dict(spec)
    if spec in PRESETS:
        return PRESETS[spec]()
    if spec in FAMILIES:
        return sample_footprint(rng or np.random.default_rng(), cfg, families={spec: 1.0})
    from .jns_robots import LOADS, loaded_footprint        # Jackals carrying a load (jackal_tray, ...)
    if spec in LOADS:
        return loaded_footprint(spec)
    raise ValueError(f"unknown footprint {spec!r}; presets: {list(PRESETS) + list(LOADS)}, families: {list(FAMILIES)}")
