"""Worlds the robot drives in: the scene layouts of ../jackal-nav-sim (street, warehouse, house, park;
pure-numpy halves only, imported read-only) plus `gates`, defined here: walls across a corridor with
openings of different widths, so the right way through depends on the robot's shape.

  make_world("street", world_cfg)       a jackal-nav-sim environment with this repo's overrides
  make_world("gates", world_cfg)        GatesEnv
"""
import copy
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def import_jns(path=None):
    """Put ../jackal-nav-sim (or `path`) on sys.path so `jackal_nav_sim` imports. Only its numpy parts
    (layouts, environments' layout halves, expert helpers, tracker) are used; Isaac is never imported."""
    p = Path(path) if path else REPO.parent / "jackal-nav-sim"
    if not p.is_absolute():
        p = (REPO / p).resolve()
    if not (p / "jackal_nav_sim").is_dir():
        raise FileNotFoundError(f"jackal-nav-sim not found at {p} (set jns_path in the config)")
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    return p


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def jns_config(env, overrides=None, jns_path=None):
    """jackal-nav-sim's configs/default.yaml + configs/envs/<env>.yaml, then `overrides` (nested dict)."""
    root = import_jns(jns_path)
    from jackal_nav_sim.config import load_config
    cfg = load_config(str(root / "configs" / "default.yaml"), env=env)
    cfg["scene"]["agent_mode"] = "static"
    return deep_merge(cfg, overrides)


_CACHE = {}


def make_world(name, world_cfg):
    """Environment `name` from the `worlds` section of a config (cached per process: fixed geometry and
    connectivity grids are computed once)."""
    import json
    spec = world_cfg["worlds"][name]
    key = json.dumps([name, spec, world_cfg.get("gates"), world_cfg.get("jns_path")], sort_keys=True, default=str)
    if key not in _CACHE:
        import_jns(world_cfg.get("jns_path"))
        if name == "gates":
            cfg = jns_config("street", None, world_cfg.get("jns_path"))
            cfg["scene"] = deep_merge(world_cfg.get("gates", {}), spec.get("overrides", {}).get("scene"))
            _CACHE[key] = GatesEnv(cfg)
        else:
            from jackal_nav_sim.envs import make_env
            _CACHE[key] = make_env(jns_config(spec.get("env", name), spec.get("overrides"), world_cfg.get("jns_path")))
    return _CACHE[key]


def world_obstacles(env, layout):
    """Every obstacle of an episode (hidden pool members, parked at x < -500, are dropped)."""
    return [p for p in layout.static if p.x > -500] + list(env.fixed_obstacles())


def world_bounds(env, layout, margin=1.0):
    b = env.planning_bounds(layout)
    return (b[0] - margin, b[1] + margin, b[2] - margin, b[3] + margin)


# ----------------------------------------------------------------------------- gates
def _gates_base():
    import_jns()
    from jackal_nav_sim.envs.base import NavEnv
    return NavEnv


class GatesEnv(_gates_base()):
    """A straight corridor along x with `walls` walls across it. Each wall has openings; one of them is
    just wide enough for the episode's robot (its lateral width + 2 x safety margin + `tight_margin`),
    the others are random and may be too narrow for it. A small robot can take the nearest gap, a
    large one has to find the one it fits through. Set `robot_width` (and optionally `robot_length`)
    before `sample_episode`.

    scene keys: corridor_width, length, walls, wall_spacing, wall_thickness, openings, tight_margin,
    narrow_width, clutter {kind: count}, clutter_fraction, min_gap, safety_margin, start_lateral."""

    name = "gates"
    chase_distance = 4.5
    chase_height = 3.0

    def __init__(self, cfg):
        super().__init__(cfg)
        self.static_names = []
        self.agent_names = []
        self.robot_width = 0.5
        self.robot_length = 0.5
        self._corr = None

    def _rect(self):
        return self._corr

    def sample_episode(self, seed):
        from jackal_nav_sim.layout import EpisodeLayout, Placement, OBSTACLE_TYPES
        sc = self.sc
        rng = np.random.default_rng(seed)
        W = rng.uniform(*sc.get("corridor_width", [5.0, 9.0]))
        L = rng.uniform(*sc.get("length", [22.0, 34.0]))
        half = W / 2
        self._corr = (0.0, L, -half, half)
        thick = sc.get("wall_thickness", 0.2)
        margin = sc.get("safety_margin", 0.1)
        n_walls = int(rng.integers(sc.get("walls", [2, 4])[0], sc.get("walls", [2, 4])[1] + 1))
        spacing = sc.get("wall_spacing", 5.0)
        # wall x positions: between 4 m after the start and 3 m before the goal, >= spacing apart
        xs = []
        for _ in range(500):
            if len(xs) == n_walls:
                break
            x = rng.uniform(4.0, L - 3.0)
            if all(abs(x - o) >= spacing for o in xs):
                xs.append(x)
        xs.sort()
        static = []
        need = self.robot_width + 2 * margin + 0.2 * self.robot_length
        openings_all = []
        for wi, wx in enumerate(xs):
            n_open = int(rng.integers(sc.get("openings", [1, 3])[0], sc.get("openings", [1, 3])[1] + 1))
            widths = [need + rng.uniform(*sc.get("tight_margin", [0.1, 0.6]))]
            widths += [rng.uniform(*sc.get("narrow_width", [0.35, 1.4])) for _ in range(n_open - 1)]
            rng.shuffle(widths)
            # place openings along y without overlap, >= 0.3 m of wall between them and the sides
            for _ in range(200):
                ys = np.sort(rng.uniform(-half + 0.3, half - 0.3, n_open))
                lo = ys - np.array(widths) / 2
                hi = ys + np.array(widths) / 2
                if lo[0] >= -half + 0.3 and hi[-1] <= half - 0.3 and np.all(lo[1:] - hi[:-1] >= 0.3):
                    break
            else:                                  # too many openings for this corridor: keep the needed one
                widths = [w for w in widths if w >= need][:1]
                lo = np.array([-widths[0] / 2])
                hi = np.array([widths[0] / 2])
            openings_all.append((wx, list(zip(lo.tolist(), hi.tolist()))))
            edges = [-half - 0.5, *np.ravel(np.stack([lo, hi], 1)).tolist(), half + 0.5]
            for k in range(0, len(edges), 2):
                y0, y1 = edges[k], edges[k + 1]
                if y1 - y0 < 0.05:
                    continue
                static.append(Placement(f"wall_{wi}_{k // 2}", "wall", float(wx), float((y0 + y1) / 2),
                                        0.0, dims={"size": (thick, float(y1 - y0), 1.2)}))
        # start, goal
        sl = sc.get("start_lateral", 0.7)
        start = np.array([1.5, rng.uniform(-sl, sl) * half, rng.uniform(-0.5, 0.5)])
        goal_xy = np.array([L - 1.5, rng.uniform(-sl, sl) * half])
        goal = np.array([*goal_xy, 0.0])
        # clutter between the walls, not in the openings' approach zones
        lo_f, hi_f = sc.get("clutter_fraction", [0.3, 1.0])
        frac = rng.uniform(lo_f, hi_f)
        gap = sc.get("min_gap", 0.6)
        n = 0
        for kind, count in sc.get("clutter", {}).items():
            for _ in range(int(count)):
                if rng.random() > frac:
                    continue
                for _ in range(100):
                    p = Placement(f"clutter_{n:02d}", kind, rng.uniform(3.0, L - 2.5),
                                  rng.uniform(-half + 0.4, half - 0.4), rng.uniform(-np.pi, np.pi))
                    r = p.footprint_radius()
                    if np.hypot(p.x - start[0], p.y - start[1]) < 2.0 + r or np.hypot(p.x - goal[0], p.y - goal[1]) < 1.5 + r:
                        continue
                    if any(abs(p.x - wx) < r + 1.2 for wx in xs):          # keep 1.2 m on both sides of walls free
                        continue
                    if half - abs(p.y) < r + gap:
                        continue
                    if all(np.hypot(p.x - o.x, p.y - o.y) >= r + o.footprint_radius() + gap
                           for o in static if o.kind != "wall"):
                        static.append(p)
                        n += 1
                        break
        lay = EpisodeLayout(seed=seed, start=start, goal=goal, static=static)
        lay.gates = openings_all
        lay.corridor = self._corr
        return lay

    def planning_bounds(self, layout):
        x0, x1, y0, y1 = layout.corridor
        return (x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5)

    def boundary_sdf(self, X, Y):
        x0, x1, y0, y1 = self._corr
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        dx = np.minimum(X - x0, x1 - X)
        dy = np.minimum(Y - y0, y1 - Y)
        return np.minimum(dx, dy)

    def build_usd(self, stage, root):
        raise NotImplementedError("gates is a 2D-only world")
