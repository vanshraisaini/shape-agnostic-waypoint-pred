"""Why does the learned policy collide? Re-runs closed-loop episodes with every replan logged and, for each
collision, looks at the replans just before it:

  plan_gt     ground-truth clearance of the chosen plan (exact footprint, true map) over the part the robot
              drives before the next replan (+0.5 s) and over the whole horizon
  plan_local  clearance of the chosen plan in the policy's own input (lidar C-space, 16 heading bins;
              0 inside C-obstacles, never negative)
  free_gt     how many of the k samples were collision-free on the true map
  dev / dyaw  how far the executed robot was from the plan (position, heading) when it touched
  motion      driving / turning in place at contact; which part of the footprint touched

Categories (last replan before contact):
  policy-ignored-input   plan collides (or touches, <= 2 cm) in the policy's own input -> learning/precision
  input-missed-it        plan clear in the input but collides on the true map -> perception/discretization
  execution              plan clear on the true map, the robot left it (tracking / heading) -> controller

  python tools/diagnose_collisions.py --checkpoint runs/option_a/best_epoch14.pt --episodes 50
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_agnostic.closed_loop import run_episode                        # noqa: E402
from shape_agnostic.config import load_world_config, resolve               # noqa: E402
from shape_agnostic.cspace import lookup_numpy                             # noqa: E402
from shape_agnostic.datagen import setup_episode                           # noqa: E402
from shape_agnostic.inference import ShapeAgnosticRunner                   # noqa: E402
from shape_agnostic.worlds import import_jns                               # noqa: E402

DT, KP_DT = 0.05, 0.1


class LoggingRunner(ShapeAgnosticRunner):
    def reset(self):
        super().reset()
        self.log = deque(maxlen=12)

    def act(self, ranges, goal_xy, vel, pose=None):
        out = super().act(ranges, goal_xy, vel, pose=pose)
        L = self.last
        self.log.append({"pose": np.array(pose, float), "samples": L["samples"].copy(), "pick": L["pick"],
                         "clear_local": L["clearance"].copy(), "cspace": L["cspace"], "vel": tuple(vel)})
        return out


def to_world(kp, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * kp[..., 0] - s * kp[..., 1], pose[1] + s * kp[..., 0] + c * kp[..., 1],
                     pose[2] + kp[..., 2]], -1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def analyse(ep, rec, log, runner):
    wm, fpp, fp = ep["worldmap"], ep["fp_points"], ep["footprint"]
    poses = rec["poses"]
    n_c = len(poses) - 1
    pc = poses[n_c]
    # contact: footprint points inside obstacles, in the robot frame
    c, s = np.cos(pc[2]), np.sin(pc[2])
    pts_w = np.stack([pc[0] + c * fpp[:, 0] - s * fpp[:, 1], pc[1] + s * fpp[:, 0] + c * fpp[:, 1]], 1)
    sd = wm.sdf_at(pts_w)
    contact = fpp[np.argmin(sd)]
    ang = np.degrees(np.arctan2(contact[1], contact[0]))
    where = "front" if abs(ang) < 45 else "back" if abs(ang) > 135 else ("left" if ang > 0 else "right")
    k0 = max(0, n_c - 5)
    lin = np.linalg.norm(poses[n_c, :2] - poses[k0, :2]) / ((n_c - k0) * DT + 1e-9)
    rot = wrap(poses[n_c, 2] - poses[k0, 2]) / ((n_c - k0) * DT + 1e-9)
    motion = "turn-in-place" if lin < 0.1 and abs(rot) > 0.3 else "reversing?" if lin < 0.05 else "driving"
    reps = []
    t_c = n_c * DT
    replan_steps = [r["step"] for r in rec["replans"]]
    for back, entry in enumerate(reversed(list(log)[-3:])):
        st = replan_steps[len(replan_steps) - 1 - back]
        pose = entry["pose"]
        samp_w = to_world(entry["samples"], pose)                       # (k, H, 3)
        k, H = samp_w.shape[:2]
        gt = wm.footprint_clearance(fpp, samp_w.reshape(-1, 3)).reshape(k, H)
        pick = entry["pick"]
        dt_until = t_c - st * DT
        near = min(H, int(np.ceil((dt_until + 0.5) / KP_DT)))
        loc_steps = lookup_numpy(entry["cspace"], entry["samples"][pick][None], runner.map_cfg)[0]
        plan = samp_w[pick]
        # executed poses since this replan vs the plan
        ex = poses[st:n_c + 1]
        d = np.linalg.norm(ex[:, None, :2] - plan[None, :, :2], axis=-1)
        j = d.argmin(1)
        dev = d[np.arange(len(ex)), j]
        dyaw = np.degrees(np.abs(wrap(ex[:, 2] - plan[j, 2])))
        # ground-truth clearance of the plan's (x, y) driven with the executed heading at the contact
        reps.append(dict(
            back=back, t_replan=round(st * DT, 2), t_until_contact=round(dt_until, 2),
            plan_gt_near=round(float(gt[pick, :near].min()), 3), plan_gt_full=round(float(gt[pick].min()), 3),
            plan_local_near=round(float(loc_steps[:near].min()), 3), plan_local_full=round(float(loc_steps.min()), 3),
            free_gt=int((gt.min(1) > 0).sum()), free_gt_near=int((gt[:, :near].min(1) > 0).sum()),
            free_local=int((entry["clear_local"] > 0).sum()), k=int(k),
            dev_at_contact=round(float(dev[-1]), 3), dev_max=round(float(dev.max()), 3),
            dyaw_at_contact=round(float(dyaw[-1]), 1), dyaw_max=round(float(dyaw.max()), 1),
            plan_yaw_vs_motion=None))
    r0 = reps[0]
    if r0["plan_gt_near"] >= 0:
        cat = "execution"
    elif r0["plan_local_near"] <= 0.02:       # the local C-space is 0 (not negative) inside C-obstacles;
        cat = "policy-ignored-input"         # <= 2 cm: inside or touching at the 0.1 m grid
    else:
        cat = "input-missed-it"
    return dict(t_contact=round(t_c, 2), contact_part=where, contact_angle=round(float(ang), 0), motion=motion,
                lin_speed=round(float(lin), 2), yaw_rate=round(float(rot), 2), min_sdf=round(float(sd.min()), 3),
                category=cat, replans=reps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-offset", type=int, default=None)
    ap.add_argument("--filter-collisions", action="store_true")
    ap.add_argument("--guide", action="store_true", help="C-space guidance while sampling (shape_agnostic/guidance.py)")
    ap.add_argument("--guide-set", action="append", default=[], metavar="KEY=VALUE", help="e.g. margin=0.1 strength=0.5")
    ap.add_argument("--worlds", nargs="*", default=None, help="only these worlds, as in closed_loop")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--name", default="diagnose")
    args = ap.parse_args()
    cfg = load_world_config(None, args.set)
    import_jns(cfg.get("jns_path"))
    ev = cfg["eval"]
    if args.worlds:
        cfg["worlds"] = {w: cfg["worlds"][w] for w in args.worlds}
    from shape_agnostic.closed_loop import guide_settings
    runner = LoggingRunner(args.checkpoint, k=8, filter_collisions=args.filter_collisions,
                           guidance=guide_settings(args) if args.guide else None)
    cfg["lidar"] = {**cfg["lidar"], **{k: v for k, v in runner.cfg.lidar.items() if k not in ("noise_std", "dropout")}}
    off = int(ev["seed_offset"]) if args.seed_offset is None else args.seed_offset
    out = resolve(ev["output_dir"]) / args.name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.episodes):
        seed = off + i
        torch.manual_seed(seed)
        rng = np.random.default_rng([seed, 99])
        ep = setup_episode(seed, cfg)
        plan0 = ep["expert"].plan(ep["layout"].start)
        if plan0 is None or ep["worldmap"].footprint_clearance(ep["fp_points"], ep["layout"].start[None])[0] < 0:
            continue
        ep["ref_length"] = plan0.length
        runner.reset()
        res, path, rec = run_episode(ep, runner, cfg, rng, record=True)
        row = dict(episode=i, seed=seed, world=ep["world"], family=ep["footprint"].family,
                   L=round(ep["footprint"].length, 2), W=round(ep["footprint"].width, 2), outcome=res["outcome"],
                   time=res["time"])
        if res["outcome"] == "collision":
            row.update(analyse(ep, rec, runner.log, runner))
            r0 = row["replans"][0]
            print(f"[diag] {i:3d} {row['world']:9s} {row['family']:9s} t {row['time']:5.1f}  {row['category']:21s} "
                  f"{row['motion']:13s} part {row['contact_part']:5s}  plan_gt near {r0['plan_gt_near']:+.3f} "
                  f"full {r0['plan_gt_full']:+.3f}  local near {r0['plan_local_near']:+.3f}  "
                  f"free gt {r0['free_gt_near']}/{r0['k']} local {r0['free_local']}/{r0['k']}  "
                  f"dev {r0['dev_at_contact']:.2f} m  dyaw {r0['dyaw_at_contact']:.0f} deg", flush=True)
        else:
            print(f"[diag] {i:3d} {row['world']:9s} {row['family']:9s} {res['outcome']}", flush=True)
        rows.append(row)
    (out / "collisions.json").write_text(json.dumps(rows, indent=1))
    col = [r for r in rows if r["outcome"] == "collision"]
    print(f"\n[diag] {len(col)} collisions / {len(rows)} episodes")
    for key in ("category", "motion", "contact_part", "family", "world"):
        vals = {}
        for r in col:
            vals[r[key]] = vals.get(r[key], 0) + 1
        print(f"  {key:13s}", dict(sorted(vals.items(), key=lambda x: -x[1])))
    print(f"[diag] wrote {out / 'collisions.json'}")


if __name__ == "__main__":
    main()
