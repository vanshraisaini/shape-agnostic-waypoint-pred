"""The shape-agnostic policy in jackal-nav-sim's Isaac Sim evaluation (run it with tools/jns_eval.sh).

jackal-nav-sim gives a policy RGB-D, pose, goal and velocity, but no lidar. This adapter makes the 2D
lidar the same way the training data did: it ray-casts a scan (same beams, range and noise as the
dataset) against the 2D footprints of the episode's obstacles. Those are the same footprints
jackal-nav-sim scores collisions on. Static obstacles come from the episode layout. People and carts
are added at their current positions at every call, so `scene.agent_mode=moving` works too.

The robot's footprint is a disc of jackal-nav-sim's `robot.radius` (0.30 m), the shape it scores
collisions with; `radius=` or `shape=` (a shapes.py preset) override it.

The evaluation loop does not hand the policy the scene, so tools/jns_eval.py calls `attach(eval_env)`.
That wraps the environment's `sample_episode` to see each episode's layout. Running it through
jackal-nav-sim's own run_eval.sh fails with a message saying so.
"""
import numpy as np

from jackal_nav_sim.policy import EpisodeInfo, Observation, Policy

from .inference import ShapeAgnosticRunner
from .lidar import LidarConfig, simulate_scan
from .shapes import circle, get_footprint
from .worldmap import WorldMap, _obstacle_sdf
from .worlds import world_obstacles


class ShapeAgnosticJNSPolicy(Policy):
    keypoint_dt = 0.1          # the policy's waypoints are 0.1 s apart

    def __init__(self, checkpoint, radius=None, shape=None, k=8, steps=None, select="consistent", guidance=None,
                 filter_collisions=False, lidar_noise=True, device=None, mount=(0.0, 0.0, 0.0)):
        self.runner = ShapeAgnosticRunner(checkpoint, device=device, k=k, steps=steps, select=select,
                                          filter_collisions=filter_collisions, guidance=guidance)
        self.lcfg = LidarConfig.from_dict(self.runner.cfg.lidar)
        self.radius, self.shape = radius, shape
        self.mount = np.asarray(mount, float)
        self.lidar_noise = lidar_noise
        self.eval_env = None
        self.layout = self.layout_seed = None
        self.static = None
        self.rng = None
        self.footprint = None

    # ------------------------------------------------------------------ wiring
    def attach(self, eval_env):
        """Called by tools/jns_eval.py once the jackal-nav-sim EvalEnv exists."""
        self.eval_env = eval_env
        if self.shape:
            self.footprint = get_footprint(self.shape)
        else:
            self.footprint = circle(float(self.radius or eval_env.cfg["robot"]["radius"]))
        self.runner.set_robot(self.footprint, self.mount)
        env = eval_env.env
        orig = env.sample_episode

        def sample_episode(seed, *a, **kw):
            layout = orig(seed, *a, **kw)
            self._new_layout(layout, seed)
            return layout

        env.sample_episode = sample_episode

    def _new_layout(self, layout, seed):
        env = self.eval_env.env
        self.layout, self.layout_seed = layout, seed
        self.agents = list(layout.agents)
        # static world: layout obstacles + fixed scene geometry + the edge of the drivable area
        self.static = WorldMap.for_episode(env, layout, world_obstacles(env, layout), res=0.05)   # as in datagen

    # ------------------------------------------------------------------ Policy
    def reset(self, episode: EpisodeInfo) -> None:
        if self.eval_env is None:
            raise RuntimeError("ShapeAgnosticJNSPolicy needs the scene for its lidar: run it with "
                               "shape_agnostic/tools/jns_eval.sh, not jackal-nav-sim's run_eval.sh")
        if self.layout_seed != episode.seed:
            raise RuntimeError(f"layout for seed {self.layout_seed} but episode seed {episode.seed}")
        self.rng = np.random.default_rng([episode.seed, 7]) if self.lidar_noise else None
        self.runner.reset()

    def _world(self, pose):
        """The static map, plus people/carts at their current positions in a window around the robot."""
        if not self.agents:
            return self.static
        s, res, R = self.static, self.static.res, self.lcfg.max_range + 0.5
        i0 = max(0, int((pose[0] - R - s.x0) / res)); i1 = min(s.nx, int((pose[0] + R - s.x0) / res) + 1)
        j0 = max(0, int((pose[1] - R - s.y0) / res)); j1 = min(s.ny, int((pose[1] + R - s.y0) / res) + 1)
        sdf = s.sdf[i0:i1, j0:j1].copy()
        xs = s.x0 + (np.arange(i0, i1) + 0.5) * res
        ys = s.y0 + (np.arange(j0, j1) + 0.5) * res
        for a in self.agents:
            p = a.placement()
            reach = p.footprint_radius() + s.trunc
            a0, a1 = np.searchsorted(xs, [p.x - reach, p.x + reach])
            b0, b1 = np.searchsorted(ys, [p.y - reach, p.y + reach])
            if a1 <= a0 or b1 <= b0:
                continue
            X, Y = np.meshgrid(xs[a0:a1], ys[b0:b1], indexing="ij")
            sdf[a0:a1, b0:b1] = np.minimum(sdf[a0:a1, b0:b1], _obstacle_sdf(p, X, Y))
        w = object.__new__(WorldMap)
        w.res, w.trunc, w.sdf = res, s.trunc, sdf
        w.x0, w.y0 = s.x0 + i0 * res, s.y0 + j0 * res
        w.nx, w.ny = sdf.shape
        w.bounds = (w.x0, w.x0 + w.nx * res, w.y0, w.y0 + w.ny * res)
        w.obstacles, w.boundary = [], None
        return w

    def scan(self, pose):
        return simulate_scan(self._world(pose), np.asarray(pose, float), self.mount, self.lcfg, self.rng)

    def act(self, obs: Observation) -> np.ndarray:
        ranges = self.scan(obs.pose)
        return self.runner.act(ranges, obs.goal_robot[:2], obs.velocity, pose=obs.pose)
