"""Privileged SE(2) expert for any footprint, differential drive. Pure numpy.

Planning happens in the footprint's ground-truth C-space (GlobalCSpace over a 0.1 m grid, 32 heading
bins), so the plan respects the real shape: a long robot turns where it fits, an arm on one side keeps
that side away from obstacles, a wide robot takes the opening it fits through.

  1. Lattice: states (heading h in 16 directions, cell i, j). Actions: drive forward to the neighbouring
     cell in direction h (16-connected: steps of 1, sqrt 2 or sqrt 5 cells), or turn in place by
     +-22.5 deg. A state is free when the footprint clears obstacles by `safety_margin` at heading h
     and at +-11.25 deg (tolerance for tracking errors).
  2. Cost-to-go to the goal for every state, by value iteration (vectorised numpy). The goal is fixed
     during an episode, so this runs once per episode and every replan is a cheap greedy descent.
     Forward steps cost their length times a multiplier >= 1 that is higher near obstacles (keeps
     clearance) plus a smooth random field per episode (so similar scenes do not always pick the same
     side); turning in place costs `rotation_cost` m per step.
  3. Path clean-up: Laplacian smoothing that only moves a point if the footprint, oriented along the
     new path, stays clear; then a speed profile (curvature, yaw rate, clearance, acceleration).
  4. The plan is tracked by jackal-nav-sim's pure-pursuit Follower, and labels are its noise-free
     rollouts from the robot's current state (x, y, yaw at 0.1 s steps), exactly as in jackal-nav-sim.
"""
from dataclasses import dataclass

import numpy as np

from .cspace import GlobalCSpace

# 16 lattice directions; index h points along angle ~ h * 22.5 deg
DIRS = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
        (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
N_H = 16


@dataclass
class SE2ExpertConfig:
    resolution: float = 0.1          # m, planning grid
    n_theta: int = 32                # C-space heading bins (lattice uses every 2nd)
    safety_margin: float = 0.10      # m kept between the footprint and obstacles (hard constraint)
    clearance_weight: float = 2.0    # step-cost multiplier added next to obstacles ...
    clearance_decay: float = 0.5     # ... decaying over this many metres
    cost_noise: float = 0.6          # amplitude of the random cost field (0 = deterministic paths)
    cost_noise_scale: float = 2.5    # m, size of the random cost blobs
    rotation_cost: float = 0.25      # m-equivalent per 22.5 deg turned in place
    smooth_iterations: int = 60
    plan_margin: float = 8.0         # m around start and goal for the first planning window
    max_iterations: int = 4000       # value-iteration sweeps (cap)
    goal_tolerance: float = 0.25     # m
    slow_clearance: float = 0.6      # m beyond the safety margin over which the robot slows down ...
    min_speed_factor: float = 0.5    # ... to this fraction of its speed limit
    preferred_speed: float = 1.2     # m/s
    max_speed: float = 1.5
    max_accel: float = 0.8
    max_decel: float = 1.2
    max_lateral_accel: float = 0.8
    max_angular: float = 1.5
    max_angular_accel: float = 4.0
    lookahead: float = 0.3           # m; pure pursuit lookahead = lookahead + lookahead_time * v
    lookahead_time: float = 0.4
    turn_in_place_angle: float = 0.8
    replan_period: float = 0.5
    replan_deviation: float = 0.25
    max_time: float = 90.0

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def follower_cfg(self):
        """jackal-nav-sim ExpertConfig for its Follower / unicycle model / rollout_label."""
        from jackal_nav_sim.expert import ExpertConfig
        keys = ("preferred_speed", "max_speed", "max_accel", "max_decel", "max_lateral_accel", "max_angular",
                "max_angular_accel", "lookahead", "lookahead_time", "turn_in_place_angle", "goal_tolerance",
                "replan_period", "replan_deviation", "max_time")
        return ExpertConfig(**{k: getattr(self, k) for k in keys})


def _shift(a, di, dj, fill):
    """out[..., i, j] = a[..., i + di, j + dj] (fill outside)."""
    out = np.full_like(a, fill)
    nx, ny = a.shape[-2:]
    si = slice(max(di, 0), nx + min(di, 0))
    sj = slice(max(dj, 0), ny + min(dj, 0))
    di_ = slice(max(-di, 0), nx + min(-di, 0))
    dj_ = slice(max(-dj, 0), ny + min(-dj, 0))
    out[..., di_, dj_] = a[..., si, sj]
    return out


class Lattice:
    """C-space, free states and step costs of one footprint on one (sub)grid."""

    def __init__(self, world, footprint, cfg: SE2ExpertConfig, rng):
        self.cfg = cfg
        self.world = world
        self.cs = GlobalCSpace(world, footprint, cfg.n_theta)
        self.res, self.x0, self.y0 = world.res, world.x0, world.y0
        c = self.cs.clear                                   # (32, nx, ny)
        nt = cfg.n_theta
        step = nt // N_H
        # clearance usable at lattice heading h: min over bins h*step-1 .. h*step+1
        ch = np.stack([np.minimum(np.minimum(c[(h * step - 1) % nt], c[h * step]), c[(h * step + 1) % nt])
                       for h in range(N_H)])
        self.clear_h = ch
        self.free = ch > cfg.safety_margin
        nx, ny = ch.shape[1:]
        # step-cost multiplier >= 1
        extra = np.maximum(ch - cfg.safety_margin, 0.0)
        mult = 1.0 + cfg.clearance_weight * np.exp(-extra / cfg.clearance_decay)
        if cfg.cost_noise > 0:
            X = self.x0 + (np.arange(nx) + 0.5) * self.res
            Y = self.y0 + (np.arange(ny) + 0.5) * self.res
            area = max((X[-1] - X[0]) * (Y[-1] - Y[0]), 1.0)
            n_blobs = max(1, int(area / cfg.cost_noise_scale ** 2 / 2))
            field = np.zeros((nx, ny))
            for _ in range(n_blobs):
                cx, cy = rng.uniform(X[0], X[-1]), rng.uniform(Y[0], Y[-1])
                field += rng.uniform(0, 1) * np.exp(-((X[:, None] - cx) ** 2 + (Y[None, :] - cy) ** 2)
                                                    / (2 * cfg.cost_noise_scale ** 2))
            field /= max(field.max(), 1e-9)
            mult = mult + cfg.cost_noise * field[None]
        # forward step costs (inf where the move is blocked)
        self.fwd = np.full((N_H, nx, ny), np.inf, np.float32)
        for h, (di, dj) in enumerate(DIRS):
            f = self.free[h]
            ok = f & _shift(f, di, dj, False)
            if abs(di) == 2 or abs(dj) == 2:                 # knight move: both cells it passes
                hi, hj = int(np.sign(di)) * (abs(di) // 2 or 0), int(np.sign(dj)) * (abs(dj) // 2 or 0)
                ok &= _shift(f, hi, hj, False) & _shift(f, int(np.sign(di)), int(np.sign(dj)), False)
            L = np.hypot(di, dj) * self.res
            cost = L * 0.5 * (mult[h] + _shift(mult[h], di, dj, np.inf))
            self.fwd[h] = np.where(ok, cost, np.inf)
        # turning in place h -> h+1 needs h and h+1 free (each already covers +-1 bin)
        self.rot_up = np.where(self.free & np.roll(self.free, -1, axis=0), cfg.rotation_cost, np.inf).astype(np.float32)
        self.rot_dn = np.where(self.free & np.roll(self.free, 1, axis=0), cfg.rotation_cost, np.inf).astype(np.float32)
        self.V = None

    # ------------------------------------------------------------------ cells
    def cell(self, xy):
        nx, ny = self.free.shape[1:]
        i = int(np.clip(np.floor((xy[0] - self.x0) / self.res), 0, nx - 1))
        j = int(np.clip(np.floor((xy[1] - self.y0) / self.res), 0, ny - 1))
        return i, j

    def center(self, i, j):
        return np.array([self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res])

    @staticmethod
    def heading_index(yaw):
        return int(np.round(yaw / (2 * np.pi / N_H))) % N_H

    # ------------------------------------------------------------------ cost-to-go
    def solve(self, goal_xy):
        """Value iteration: V[h, i, j] = cost to reach the goal (any heading) from that state."""
        cfg = self.cfg
        nx, ny = self.free.shape[1:]
        X = self.x0 + (np.arange(nx) + 0.5) * self.res
        Y = self.y0 + (np.arange(ny) + 0.5) * self.res
        near = np.hypot(X[:, None] - goal_xy[0], Y[None, :] - goal_xy[1]) <= max(cfg.goal_tolerance, self.res)
        goal = self.free & near[None]
        if not goal.any():                       # goal too close to obstacles for this robot: nearest free cells
            d = np.hypot(X[:, None] - goal_xy[0], Y[None, :] - goal_xy[1])
            anyfree = self.free.any(0)
            if not anyfree.any():
                self.V = np.full(self.free.shape, np.inf, np.float32)
                return 0
            dmin = d[anyfree].min()
            if dmin > 0.6:
                self.V = np.full(self.free.shape, np.inf, np.float32)
                return 0
            goal = self.free & (d <= dmin + self.res)[None]
        V = np.where(goal, 0.0, np.inf).astype(np.float32)
        it = 0
        for it in range(1, cfg.max_iterations + 1):
            new = V.copy()
            for h, (di, dj) in enumerate(DIRS):
                np.minimum(new[h], self.fwd[h] + _shift(V[h], di, dj, np.inf), out=new[h])
            np.minimum(new, self.rot_up + np.roll(V, -1, axis=0), out=new)
            np.minimum(new, self.rot_dn + np.roll(V, 1, axis=0), out=new)
            if np.array_equal(new, V):
                break
            V = new
        self.V = V
        return it

    def start_state(self, pose, search=0.5):
        """Lattice state for a pose: its own cell and heading if it has a finite cost-to-go, else the
        cheapest one within `search` m (cost + distance penalty)."""
        i, j = self.cell(pose[:2])
        h = self.heading_index(pose[2])
        if np.isfinite(self.V[h, i, j]):
            return h, i, j
        k = int(np.ceil(search / self.res))
        nx, ny = self.free.shape[1:]
        i0, i1, j0, j1 = max(i - k, 0), min(i + k + 1, nx), max(j - k, 0), min(j + k + 1, ny)
        win = self.V[:, i0:i1, j0:j1]
        if not np.isfinite(win).any():
            return None
        hh, ii, jj = np.meshgrid(np.arange(N_H), np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        dh = np.abs((hh - h + N_H // 2) % N_H - N_H // 2)
        score = win + 3.0 * np.hypot(ii - i, jj - j) * self.res + self.cfg.rotation_cost * dh
        n = np.unravel_index(np.argmin(score), score.shape)
        return int(hh[n]), int(ii[n]), int(jj[n])

    def extract(self, pose, max_steps=20000):
        """Greedy descent of the cost-to-go from `pose`: list of (x, y) cell centres (turns in place
        collapse into one point), or None."""
        s = self.start_state(pose)
        if s is None:
            return None
        h, i, j = s
        nx, ny = self.free.shape[1:]
        pts = [self.center(i, j)]
        V = self.V
        for _ in range(max_steps):
            if V[h, i, j] == 0:
                break
            best, nxt = np.inf, None
            di, dj = DIRS[h]
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny:
                c = self.fwd[h, i, j] + V[h, a, b]
                if c < best:
                    best, nxt = c, (h, a, b)
            for dh, rc in ((1, self.rot_up[h, i, j]), (-1, self.rot_dn[h, i, j])):
                c = rc + V[(h + dh) % N_H, i, j]
                if c < best:
                    best, nxt = c, ((h + dh) % N_H, i, j)
            if nxt is None or not np.isfinite(best):
                return None
            moved = nxt[1:] != (i, j)
            h, i, j = nxt
            if moved:
                pts.append(self.center(i, j))
        return np.array(pts)


# ----------------------------------------------------------------------------- path post-processing
def _resample(pts, ds):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return pts[:1].copy()
    n = max(int(np.ceil(s[-1] / ds)), 1)
    q = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def path_headings(pts):
    d = np.gradient(pts, axis=0) if len(pts) > 2 else np.diff(np.vstack([pts, pts[-1:]]), axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def path_clearance(cs: GlobalCSpace, pts):
    return cs.lookup(np.concatenate([pts, path_headings(pts)[:, None]], 1))


def smooth_path(cs: GlobalCSpace, pts, cfg: SE2ExpertConfig, ds=0.1):
    """Laplacian smoothing with fixed end points; a point only moves if the footprint, oriented along
    the smoothed path, keeps the safety margin there."""
    p = _resample(pts, ds)
    if len(p) < 3:
        return p
    lim = cfg.safety_margin
    for _ in range(cfg.smooth_iterations):
        cand = p.copy()
        cand[1:-1] += 0.4 * (p[:-2] + p[2:] - 2 * p[1:-1])
        ok = path_clearance(cs, cand)[1:-1] > lim
        p[1:-1][ok] = cand[1:-1][ok]
    return p


def speed_profile(pts, clearance, cfg: SE2ExpertConfig, v0, ds):
    from jackal_nav_sim.geometry import wrap_angle
    n = len(pts)
    if n < 2:
        return np.zeros(n)
    d = np.diff(pts, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    th = np.concatenate([th, th[-1:]])
    k = np.zeros(n)
    k[1:-1] = np.abs(wrap_angle(th[1:-1] - th[:-2])) / ds
    if n >= 5:
        k = np.convolve(k, np.ones(5) / 5, mode="same")
    vmax = np.full(n, min(cfg.preferred_speed, cfg.max_speed))
    vmax = np.minimum(vmax, np.sqrt(cfg.max_lateral_accel / np.maximum(k, 1e-6)))
    vmax = np.minimum(vmax, cfg.max_angular / np.maximum(k, 1e-6))
    extra = np.clip((clearance - cfg.safety_margin) / cfg.slow_clearance, 0, 1)
    vmax *= cfg.min_speed_factor + (1 - cfg.min_speed_factor) * extra
    v = vmax.copy()
    v[0] = min(max(v0, 0.0), vmax[0])
    for i in range(n - 1):
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * cfg.max_accel * ds))
    v[-1] = 0.0
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * cfg.max_decel * ds))
    return v


class SE2Expert:
    """One episode's expert: the lattice and cost-to-go over a planning window around start and goal
    (the whole map if the window has no path), and plans from any pose."""

    def __init__(self, world, footprint, cfg: SE2ExpertConfig, start, goal_xy, rng):
        self.cfg, self.footprint, self.goal_xy = cfg, footprint, np.asarray(goal_xy, float)
        self.iterations = 0
        full = world.bounds
        m = cfg.plan_margin
        xs, ys = [start[0], goal_xy[0]], [start[1], goal_xy[1]]
        win = (max(min(xs) - m, full[0]), min(max(xs) + m, full[1]), max(min(ys) - m, full[2]), min(max(ys) + m, full[3]))
        windows = [win] if win == full else [win, full]
        self.lattice = None
        for b in windows:
            grid = world.regrid(cfg.resolution, b)
            lat = Lattice(grid, footprint, cfg, rng)
            self.iterations += lat.solve(self.goal_xy)
            self.lattice = lat
            if lat.start_state(start) is not None:
                break
        self.cs = self.lattice.cs

    @property
    def reachable(self):
        return self.lattice.V is not None and np.isfinite(self.lattice.V).any()

    def plan(self, pose, v0=0.0, ds=0.05):
        """jackal-nav-sim Plan from `pose` to the goal, or None."""
        from jackal_nav_sim.expert import Plan
        pts = self.lattice.extract(pose)
        if pts is None:
            return None
        pts = np.vstack([np.asarray(pose[:2], float)[None], pts[1:]]) if len(pts) > 1 else pts
        if np.linalg.norm(pts[-1] - self.goal_xy) < 0.6 and path_clearance(self.cs, np.vstack([pts[-1:], self.goal_xy[None]]))[-1] > self.cfg.safety_margin:
            pts = np.vstack([pts, self.goal_xy[None]])
        pts = smooth_path(self.cs, pts, self.cfg)
        pts = _resample(pts, ds)
        if len(pts) < 2:
            pts = np.vstack([pts, pts])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        clear = path_clearance(self.cs, pts)
        v = speed_profile(pts, clear, self.cfg, v0, ds)
        return Plan(pts, s, v, clear)
