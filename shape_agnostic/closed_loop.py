"""Closed-loop evaluation in the 2D simulator: the policy sees only the simulated lidar (with noise) and
its footprint; the robot tracks the policy's keypoints with pure pursuit on a unicycle model, and
collisions are checked with the exact footprint against the ground-truth world.

  python -m shape_agnostic.closed_loop --checkpoint runs/option_a/best.pt --episodes 50
  python -m shape_agnostic.closed_loop --checkpoint runs/option_a/best.pt --shapes jackal long_cart arm_left
  python -m shape_agnostic.closed_loop --checkpoint ... --worlds gates --shapes t_shape --plots 5
  python -m shape_agnostic.closed_loop --policy expert --episodes 20          # privileged expert, upper bound

Seeds start at eval.seed_offset (0); datasets use 100000+, so evaluation layouts are never in the data.
--shapes takes presets (jackal, small_disc, big_disc, long_cart, wide_bot, arm_left, plough) or families
(circle, rectangle, l_shape, t_shape, convex; sampled per episode), cycled over episodes; default:
the config's `shapes` distribution. Episodes where the expert has no path for that shape are skipped
(reported as `infeasible`), so every counted episode is solvable.

Writes outputs/<name>/: summary.json (overall, per shape family, per world), episodes.csv,
plots/ (top-down figures of the first --plots episodes), videos/ (--videos N: mp4 per episode with the
footprint, lidar returns, the k samples and the chosen plan; --montage COLS tiles them into one video).
--fixed-seed S runs every episode in the same scene, e.g. to compare robots side by side.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_world_config, resolve
from .datagen import setup_episode
from .lidar import LidarConfig, simulate_scan
from .shapes import get_footprint
from .worlds import import_jns


class ExpertPolicy:
    """The privileged expert as a policy (same tracker as the learned one): an upper bound."""

    def __init__(self, ep, horizon=32):
        self.ep, self.h = ep, horizon

    def act(self, pose, v, w):
        from jackal_nav_sim.expert import rollout_label
        plan = self.ep["expert"].plan(pose, max(v, 0.0))
        if plan is None:
            return None
        rel, _ = rollout_label(plan, self.ep["ecfg"].follower_cfg(), pose, v, w, horizon=self.h)
        return rel


def run_episode(ep, policy, cfg, rng, record=False):
    from jackal_nav_sim.controller import KeypointTracker, TrackerConfig
    from jackal_nav_sim.expert import unicycle_step
    from jackal_nav_sim.geometry import pose_in_frame

    ev = cfg["eval"]
    ecfg = ep["ecfg"]
    fcfg = ecfg.follower_cfg()
    lcfg = LidarConfig.from_dict(cfg["lidar"])
    tracker = KeypointTracker(TrackerConfig(max_linear=ecfg.max_speed, max_angular=ecfg.max_angular))
    wm, fp_pts, lay = ep["worldmap"], ep["fp_points"], ep["layout"]
    goal = lay.goal
    pose = lay.start.copy()
    v = w = 0.0
    dt = 0.05
    replan_every = max(1, int(round(ev["replan_period"] / dt)))
    t, step = 0.0, 0
    progress_t, progress_d = 0.0, float(np.hypot(*(goal[:2] - pose[:2])))
    path = [pose.copy()]
    plans, latencies, replans = [], [], []
    min_clear = np.inf
    collisions = 0
    in_collision = False
    outcome = None
    if isinstance(policy, ExpertPolicy) is False:
        policy.set_robot(ep["footprint"], ep["mount"])
    while outcome is None:
        if step % replan_every == 0:
            t0 = time.perf_counter()
            scan = None
            if isinstance(policy, ExpertPolicy):
                kp = policy.act(pose, v, w)
                if record:
                    scan = simulate_scan(wm, pose, ep["mount"], lcfg, rng)
            else:
                scan = simulate_scan(wm, pose, ep["mount"], lcfg, rng)
                kp = policy.act(scan, pose_in_frame(goal, pose)[:2], (v, w), pose=pose)
            latencies.append(time.perf_counter() - t0)
            if kp is not None:
                tracker.set_plan(kp, pose, 0.1)
                if record:
                    from .lidar import scan_points
                    c, s = np.cos(pose[2]), np.sin(pose[2])

                    def world(p):
                        return np.stack([pose[0] + c * p[..., 0] - s * p[..., 1], pose[1] + s * p[..., 0] + c * p[..., 1]], -1)
                    plan_w = np.concatenate([world(kp), (pose[2] + kp[:, 2])[:, None]], 1)
                    plans.append(plan_w)
                    samp = getattr(policy, "last", {}).get("samples") if not isinstance(policy, ExpertPolicy) else None
                    replans.append({"step": step, "plan": plan_w, "hits": world(scan_points(scan, ep["mount"], lcfg)[0]),
                                    "samples": None if samp is None else world(samp)})
        vc, wc = tracker.command(pose)
        pose, v, w = unicycle_step(pose, v, w, vc, wc, dt, fcfg)
        t += dt
        step += 1
        path.append(pose.copy())
        clear = float(wm.footprint_clearance(fp_pts, pose[None])[0])
        min_clear = min(min_clear, clear)
        if clear < 0:
            if not in_collision:
                collisions += 1
            in_collision = True
            if ev.get("terminate_on_collision", True):
                outcome = "collision"
                break
        else:
            in_collision = False
        d = float(np.hypot(*(goal[:2] - pose[:2])))
        if d < ev["goal_tolerance"]:
            outcome = "success"
        elif t >= ev["max_time"]:
            outcome = "timeout"
        elif d < progress_d - 0.25:
            progress_t, progress_d = t, d
        elif t - progress_t > ev["stuck_time"]:
            outcome = "stuck"
    path = np.array(path)
    length = float(np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)))
    ref = ep["ref_length"]
    success = outcome == "success"
    return dict(outcome=outcome, success=success, collision_free_success=success and collisions == 0,
                collisions=collisions, time=round(t, 2), path_length=round(length, 2), expert_length=round(ref, 2),
                spl=float(success) * ref / max(length, ref, 1e-6), min_clearance=round(min_clear, 3),
                latency_ms=round(1000 * float(np.mean(latencies)), 1)), path, {"poses": path, "replans": replans, "plans": plans}


def summarize(rows):
    if not rows:
        return {}
    out = {"episodes": len(rows)}
    for k in ("success", "collision_free_success", "spl"):
        out[k] = round(float(np.mean([r[k] for r in rows])), 3)
    out["collision_rate"] = round(float(np.mean([r["collisions"] > 0 for r in rows])), 3)
    for o in ("timeout", "stuck"):
        out[f"{o}_rate"] = round(float(np.mean([r["outcome"] == o for r in rows])), 3)
    out["min_clearance_mean"] = round(float(np.mean([r["min_clearance"] for r in rows])), 3)
    out["latency_ms"] = round(float(np.mean([r["latency_ms"] for r in rows])), 1)
    return out


def guide_settings(args):
    import yaml
    return {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.guide_set)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--policy", choices=["learned", "expert"], default="learned")
    ap.add_argument("--config", default=None, help="world config (default configs/datagen.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--shapes", nargs="*", default=None)
    ap.add_argument("--worlds", nargs="*", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--select", default="consistent", choices=["consistent", "medoid", "first"])
    ap.add_argument("--filter-collisions", action="store_true", help="drop samples in C-obstacles before selecting")
    ap.add_argument("--guide", action="store_true", help="C-space guidance while sampling (shape_agnostic/guidance.py)")
    ap.add_argument("--guide-set", action="append", default=[], metavar="KEY=VALUE",
                    help="guidance setting, e.g. margin=0.1 strength=0.5 start=0.5 max_push=0.15 smooth=1.5")
    ap.add_argument("--plots", type=int, default=5)
    ap.add_argument("--videos", type=int, default=0, help="mp4 of the first N episodes (videos/)")
    ap.add_argument("--montage", type=int, default=0, metavar="COLS",
                    help="also tile the episode videos into videos/montage.mp4 with this many columns")
    ap.add_argument("--fixed-seed", type=int, default=None,
                    help="every episode uses this seed (same world and start/goal; with --shapes: same scene, different robots)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_world_config(args.config, args.set)
    import_jns(cfg.get("jns_path"))
    ev = cfg["eval"]
    n = args.episodes or ev["episodes"]
    shapes = args.shapes if args.shapes is not None else ev.get("shapes")
    if args.worlds:
        cfg["worlds"] = {w: cfg["worlds"][w] for w in args.worlds}
    runner = None
    if args.policy == "learned":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy learned")
        from .inference import ShapeAgnosticRunner
        runner = ShapeAgnosticRunner(args.checkpoint, device=args.device, k=args.k, select=args.select,
                                     filter_collisions=args.filter_collisions,
                                     guidance=guide_settings(args) if args.guide else None)
        cfg["lidar"] = {**cfg["lidar"], **{k: v for k, v in runner.cfg.lidar.items() if k not in ("noise_std", "dropout")}}
    name = args.name or f"{args.policy}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = resolve(ev["output_dir"]) / name
    (out / "plots").mkdir(parents=True, exist_ok=True)
    rows, videos = [], []
    for i in range(n):
        seed = args.fixed_seed if args.fixed_seed is not None else int(ev["seed_offset"]) + i
        rng = np.random.default_rng([seed, 99])
        fp = None
        if shapes:
            fp = get_footprint(shapes[i % len(shapes)], rng, cfg["shapes"])
        ep = setup_episode(seed, cfg, footprint=fp)
        plan0 = ep["expert"].plan(ep["layout"].start)
        base = dict(episode=i, seed=seed, world=ep["world"], family=ep["footprint"].family,
                    length=round(ep["footprint"].length, 2), width=round(ep["footprint"].width, 2))
        if plan0 is None or ep["worldmap"].footprint_clearance(ep["fp_points"], ep["layout"].start[None])[0] < 0:
            rows.append({**base, "outcome": "infeasible"})
            print(f"[eval] {i:3d} {ep['world']:9s} {ep['footprint'].family:9s} infeasible for this shape, skipped")
            continue
        ep["ref_length"] = plan0.length
        policy = ExpertPolicy(ep) if args.policy == "expert" else runner
        if runner is not None:
            runner.reset()
            torch.manual_seed(seed)                  # same sampling noise on every run, for paired comparisons
        record = i < max(args.plots, args.videos)
        res, path, rec = run_episode(ep, policy, cfg, rng, record=record)
        plans = rec["plans"]
        rows.append({**base, **res})
        print(f"[eval] {i:3d} {ep['world']:9s} {ep['footprint'].family:9s} L {base['length']:.2f} W {base['width']:.2f}  "
              f"{res['outcome']:9s} t {res['time']:5.1f}s  spl {res['spl']:.2f}  min clr {res['min_clearance']:.2f}", flush=True)
        if i < args.plots:
            import matplotlib.pyplot as plt
            from .plotting import episode_figure
            fig = episode_figure(ep, executed=path, plans=plans[::2],
                                 title=f"{name} ep {i} {ep['world']} {ep['footprint'].family} -> {res['outcome']}")
            fig.savefig(out / "plots" / f"ep_{i:03d}.png", dpi=110)
            plt.close(fig)
        if i < args.videos:
            from .video import render_episode
            (out / "videos").mkdir(exist_ok=True)
            fpn = ep["footprint"]
            vp = out / "videos" / f"ep_{i:03d}_{ep['world']}_{fpn.family}.mp4"
            vt = f"{ep['world']} | {fpn.family} {fpn.length:.2f} x {fpn.width:.2f} m | {res['outcome']}"
            render_episode(ep, rec, vp, title=vt)                       # world + C-space slice
            if args.montage:                                           # world-only tile for the montage
                (out / "videos" / "tiles").mkdir(exist_ok=True)
                videos.append(render_episode(ep, rec, out / "videos" / "tiles" / vp.name, title=vt, cspace_panel=False))
    done = [r for r in rows if r["outcome"] != "infeasible"]
    summary = {"overall": summarize(done), "infeasible_skipped": len(rows) - len(done),
               "by_family": {f: summarize([r for r in done if r["family"] == f]) for f in sorted({r["family"] for r in done})},
               "by_world": {w: summarize([r for r in done if r["world"] == w]) for w in sorted({r["world"] for r in done})},
               "args": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    keys = sorted({k for r in rows for k in r})
    with open(out / "episodes.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    if args.montage and videos:
        from .video import montage
        montage(videos, out / "videos" / "montage.mp4", cols=args.montage)
        print(f"[eval] montage {out / 'videos' / 'montage.mp4'}")
    print(json.dumps(summary["overall"], indent=2))
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
