"""Evaluate a shape_agnostic checkpoint in jackal-nav-sim's Isaac Sim environments.

Run with Isaac Sim's Python (jns_eval.sh does this):
  tools/jns_eval.sh --checkpoint runs/option_a/best_epoch14.pt --env house --episodes 20 --headless
  tools/jns_eval.sh --checkpoint runs/option_a/best_epoch14.pt                  # GUI, street, 5 episodes
  tools/jns_eval.sh --checkpoint ... --env warehouse --set scene.agent_mode=moving --headless
  tools/jns_eval.sh --checkpoint ... --env house --shape jackal_tray --seeds 0 3 --headless

This uses jackal-nav-sim's own evaluation loop, robot, tracker and metrics unchanged. The only addition is
a 2D lidar for the policy, ray-cast against the scene's obstacle footprints (see shape_agnostic/jns_policy.py).

Own options: --checkpoint (required), --k, --select, --filter-collisions, --guide, --guide-set, --radius, --shape,
--no-lidar-noise, --seeds S1 S2 ..., --score-disc, --jns-path.

Other robots: --shape jackal_tray | jackal_rack | jackal_arm (Jackals carrying a load, see
shape_agnostic/jns_robots.py: drawn on the robot in Isaac) or any shapes.py preset. With --shape the
policy plans for that footprint, and collisions are scored with it unless you pass --score-disc.
Every other option goes to jackal-nav-sim's run_eval.py: --env, --episodes, --seed, --headless,
--no-video, --name, --set KEY=VALUE.
Results go to shape_agnostic/outputs/jns/<name>/ (set run.output_dir to change).
"""
import argparse
import copy
import sys
import time
import traceback
from pathlib import Path

import yaml

SA = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 add_help=False)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--select", default="consistent", choices=["consistent", "medoid", "first"])
    ap.add_argument("--filter-collisions", action="store_true")
    ap.add_argument("--guide", action="store_true", help="C-space guidance while sampling (shape_agnostic/guidance.py)")
    ap.add_argument("--guide-set", action="append", default=[], metavar="KEY=VALUE", help="e.g. margin=0.1 strength=0.5")
    ap.add_argument("--radius", type=float, default=None, help="robot disc radius (default: jns robot.radius)")
    ap.add_argument("--shape", default=None, help="a shapes.py preset instead of the disc (scoring stays a disc)")
    ap.add_argument("--no-lidar-noise", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="run exactly these seeds (instead of --seed/--episodes)")
    ap.add_argument("--score-disc", action="store_true",
                    help="with --shape: keep jackal-nav-sim's disc collision scoring (default: score the shape)")
    ap.add_argument("--jns-path", default=None, help="jackal-nav-sim folder (default: jns_path in configs/datagen.yaml)")
    ap.add_argument("-h", "--help", action="store_true")
    args, rest = ap.parse_known_args()
    if args.help:
        print(__doc__)
        return

    sys.path.insert(0, str(SA))
    from shape_agnostic.worlds import import_jns   # numpy only; resolves jns_path like the rest of the repo
    jns = import_jns(args.jns_path or yaml.safe_load(open(SA / "configs" / "datagen.yaml")).get("jns_path"))
    import run_eval                                 # jackal-nav-sim's run_eval.py (its parse_args / load_config)

    sys.argv = [sys.argv[0]] + rest
    jargs = run_eval.parse_args()
    cfg = run_eval.load_config(jargs)
    ckpt = Path(args.checkpoint).resolve()
    cfg["policy"]["spec"] = "shape_agnostic.jns_policy:ShapeAgnosticJNSPolicy"
    cfg["policy"]["kwargs"] = dict(checkpoint=str(ckpt), k=args.k, select=args.select,
                                   filter_collisions=args.filter_collisions, radius=args.radius, shape=args.shape,
                                   lidar_noise=not args.no_lidar_noise,
                                   guidance={k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.guide_set)}
                                   if args.guide else None)
    if not any(s.startswith("run.output_dir=") for s in jargs.set):
        cfg["run"]["output_dir"] = str(SA / "outputs" / "jns")

    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": cfg["run"]["headless"], "width": 1280, "height": 720})

    from jackal_nav_sim.env import EvalEnv
    from jackal_nav_sim.metrics import write_results
    from jackal_nav_sim.policy import load_policy

    env_name = cfg["scene"].get("env", "street").split(":")[-1].lower()
    name = cfg["run"]["name"] or f"{ckpt.parent.name}_{ckpt.stem}_{env_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = (Path(cfg["run"]["output_dir"]) / name).resolve()
    (out / "videos").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)

    policy = load_policy(cfg["policy"]["spec"], cfg["policy"]["kwargs"])
    env = EvalEnv(cfg, simulation_app, jns, out)
    policy.attach(env)
    if args.shape and not args.score_disc:
        # score collisions with the robot's real footprint instead of jackal-nav-sim's 0.30 m disc
        import jackal_nav_sim.env as jenv
        from shape_agnostic.jns_robots import LOADS, add_load_visuals, footprint_tracker
        jenv.EpisodeTracker = footprint_tracker(policy.footprint)
        if args.shape in LOADS:
            add_load_visuals(env.stage, env.robot.path, args.shape)
            simulation_app.update()
    print(f"[jns] checkpoint {ckpt}  env {env_name}  robot {policy.footprint.family} "
          f"{policy.footprint.length:.2f} x {policy.footprint.width:.2f} m  -> {out}", flush=True)

    results = []
    try:
        seeds = args.seeds if args.seeds else [cfg["run"]["seed"] + i for i in range(cfg["episodes"]["count"])]
        for i, seed in enumerate(seeds):
            if not cfg["run"]["headless"] and not simulation_app.is_running():
                break
            wall = time.time()
            r = env.run_episode(i, seed, policy)
            results.append(r)
            print(f"[jns] episode {i:3d} seed {seed}: {r.outcome:9s} time {r.time:5.1f}s path {r.path_length:5.1f}m "
                  f"collisions {r.collisions} (static {r.static_collisions}, dynamic {r.dynamic_collisions}) "
                  f"min clearance {r.min_clearance:+.2f}m goal dist {r.final_goal_distance:.2f}m "
                  f"[{time.time() - wall:.0f}s wall]" + (f"  error: {r.error}" if r.error else ""), flush=True)
            write_results(results, out)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        policy.close()
        summary = write_results(results, out)
        print("[jns] summary:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"[jns] results in {out}")
        simulation_app.close()


if __name__ == "__main__":
    main()
