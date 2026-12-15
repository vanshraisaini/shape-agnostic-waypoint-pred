"""Videos of dataset episodes (the expert's demonstrations): the robot's footprint along the recorded poses,
the stored lidar scan and the expert's label (orange, next 6.4 s) at every frame.

  python tools/dataset_video.py datasets/shapes_v1 --episodes 11 14                  # given episodes
  python tools/dataset_video.py datasets/shapes_v1 --family l_shape --per-world 1     # one successful episode per world
  python tools/dataset_video.py datasets/shapes_v1 --family t_shape --per-world 1 --montage 3

Picks clean (no recovery noise) successful episodes first; --include-recovery allows the others.
Videos go to <dataset>/videos/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_agnostic.lidar import LidarConfig, scan_points       # noqa: E402
from shape_agnostic.shapes import Footprint                     # noqa: E402

WORLDS = ("gates", "street", "warehouse", "house", "park")


def to_world(rel, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * rel[:, 0] - s * rel[:, 1], pose[1] + s * rel[:, 0] + c * rel[:, 1],
                     pose[2] + (rel[:, 2] if rel.shape[1] > 2 else 0)], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--episodes", type=int, nargs="*", default=[])
    ap.add_argument("--family", default=None)
    ap.add_argument("--per-world", type=int, default=0)
    ap.add_argument("--include-recovery", action="store_true")
    ap.add_argument("--montage", type=int, default=0, metavar="COLS")
    ap.add_argument("--name", default=None, help="montage file name (default <family>_montage.mp4)")
    args = ap.parse_args()
    root = Path(args.dataset)
    cfg = yaml.safe_load(open(root / "config.yaml"))
    idx = np.load(root / "all_samples.npz")
    shapes = json.loads((root / "shapes.json").read_text())
    lcfg = LidarConfig.from_dict(cfg["lidar"])
    out = root / "videos"
    out.mkdir(exist_ok=True)
    eps = list(args.episodes)
    if args.family and args.per_world:
        for w in WORLDS:
            m = (idx["episode_family"] == args.family) & (idx["episode_world"] == w) & (idx["episode_outcome"] == "success")
            clean = np.nonzero(m & ~idx["episode_noisy"])[0]
            pool = clean if len(clean) or not args.include_recovery else np.nonzero(m)[0]
            if not len(pool):
                print(f"[video] no successful {args.family} episode in {w}")
            eps += pool[:args.per_world].tolist()

    from shape_agnostic.datagen import setup_episode
    from shape_agnostic.video import montage, render_episode
    paths = []
    for e in eps:
        fp = Footprint.from_dict(shapes[e])
        world = str(idx["episode_world"][e])
        ep = setup_episode(int(idx["episode_seed"][e]), cfg, footprint=fp, world=world)
        sel = np.nonzero(idx["episode_ids"] == e)[0]
        poses = idx["world_pose"][sel].astype(np.float64)
        mount = idx["episode_mount"][e]
        replans = []
        for k, i in enumerate(sel):
            hits = scan_points(idx["scans"][i].astype(np.float32), mount, lcfg)[0]
            replans.append({"step": k, "plan": to_world(idx["traj"][i], poses[k]),
                            "hits": to_world(np.c_[hits, np.zeros(len(hits))], poses[k])[:, :2], "samples": None})
        noisy = " recovery" if idx["episode_noisy"][e] else ""
        title = f"dataset ep {e} | {world} | {fp.family} {fp.length:.2f} x {fp.width:.2f} m | expert{noisy}"
        p = out / f"ep_{e:05d}_{world}_{fp.family}.mp4"
        rec = {"poses": poses, "replans": replans}
        render_episode(ep, rec, p, title=title, fps=10, sim_dt=0.1)            # world + C-space slice
        print(f"[video] {p}  ({len(sel) / 10:.1f} s)")
        if args.montage:                                                      # world-only tile for the montage
            (out / "tiles").mkdir(exist_ok=True)
            paths.append(render_episode(ep, rec, out / "tiles" / p.name, title=title, fps=10, sim_dt=0.1,
                                        cspace_panel=False))
    if args.montage and paths:
        mp = out / (args.name or f"{args.family or 'episodes'}_montage.mp4")
        montage(paths, mp, cols=args.montage)
        print(f"[video] montage {mp}")


if __name__ == "__main__":
    main()
