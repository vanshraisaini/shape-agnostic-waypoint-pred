"""Check a generated dataset by eye.

  python tools/plot_dataset.py datasets/shapes_v1 --episodes 0 1 2          # top-down episodes
  python tools/plot_dataset.py datasets/shapes_v1 --frames 100 2000 5000    # lidar + local C-space + label

Figures go to <dataset>/plots/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_agnostic.cspace import LocalMapConfig, local_cspace          # noqa: E402
from shape_agnostic.lidar import LidarConfig                            # noqa: E402
from shape_agnostic.shapes import Footprint                             # noqa: E402


def to_world(rel, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * rel[:, 0] - s * rel[:, 1], pose[1] + s * rel[:, 0] + c * rel[:, 1],
                     pose[2] + rel[:, 2]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--episodes", type=int, nargs="*", default=[])
    ap.add_argument("--frames", type=int, nargs="*", default=[])
    args = ap.parse_args()
    root = Path(args.dataset)
    cfg = yaml.safe_load(open(root / "config.yaml"))
    out = root / "plots"
    out.mkdir(exist_ok=True)
    idx = np.load(root / "all_samples.npz")
    shapes = json.loads((root / "shapes.json").read_text())
    lcfg = LidarConfig.from_dict(cfg["lidar"])
    mcfg = LocalMapConfig.from_dict(cfg["local_map"])
    import matplotlib.pyplot as plt
    from shape_agnostic.datagen import setup_episode
    from shape_agnostic.plotting import episode_figure, frame_figure
    for e in args.episodes:
        fp = Footprint.from_dict(shapes[e])
        ep = setup_episode(int(idx["episode_seed"][e]), cfg, footprint=fp, world=str(idx["episode_world"][e]))
        sel = np.nonzero(idx["episode_ids"] == e)[0]
        poses = idx["world_pose"][sel]
        labels = [to_world(idx["traj"][i], poses[k]) for k, i in enumerate(sel) if k % 20 == 0]
        fig = episode_figure(ep, executed=poses, labels=labels,
                             title=f"ep {e} ({idx['episode_name'][e]}) {ep['world']} {fp.family} "
                                   f"L {fp.length:.2f} W {fp.width:.2f}  {idx['episode_outcome'][e]}")
        fig.savefig(out / f"episode_{e:05d}.png", dpi=110)
        plt.close(fig)
        print(out / f"episode_{e:05d}.png")
    for i in args.frames:
        e = int(idx["episode_ids"][i])
        fp = Footprint.from_dict(shapes[e])
        ranges = idx["scans"][i].astype(np.float32)
        mount = idx["episode_mount"][e]
        cs, vis = local_cspace(ranges, mount, fp.kernels(mcfg.n_theta, mcfg.res), lcfg, mcfg)
        fig = frame_figure(cs, vis, fp, mcfg, ranges, mount, lcfg, label=idx["traj"][i][:32],
                           title=f"frame {i}  ep {e}  {fp.family}  valid {bool(idx['valid'][i])}")
        fig.savefig(out / f"frame_{i:07d}.png", dpi=100)
        plt.close(fig)
        print(out / f"frame_{i:07d}.png")


if __name__ == "__main__":
    main()
