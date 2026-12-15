"""Synthetic dataset: expert episodes with a different robot shape in every episode. Pure numpy.

  python -m shape_agnostic.datagen                                  # configs/datagen.yaml
  python -m shape_agnostic.datagen --set datagen.episodes=20 --set datagen.name=small
  python -m shape_agnostic.datagen --stage index                    # only rebuild all_samples.npz

Each episode:
  - draws a world (gates / street / warehouse / house / park, `worlds` weights) and its layout,
  - draws a footprint (`shapes`) and a lidar mount on it,
  - builds the ground-truth SDF, the footprint's C-space and the expert's cost-to-go (expert.py),
  - drives the robot with the expert's follower (recovery episodes: command noise, turn kicks,
    off-course starts, replanning), and every `frame_period` s records the 2D lidar scan, the robot
    state and the label: the expert's noise-free rollout from that state (64 x [x, y, yaw], 0.1 s apart,
    robot frame, like jackal-nav-sim's `traj`).

Only scans are stored: the policy's local C-space is built from the scan and the footprint at training
time (data.py), so the same data can be re-used with other map windows / resolutions.

Output (datasets/<name>/):
  config.yaml                exact settings
  episodes/ep_XXXXX/samples.npz, info.json   (or FAILED.json)
  all_samples.npz            index over all frames (see `build_index`)
  shapes.json                footprint of every episode in the index (list, by episode id)
  meta.json                  counts, outcomes, shape families, splits
"""
import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from .config import load_world_config, resolve
from .expert import SE2Expert, SE2ExpertConfig
from .lidar import LidarConfig, simulate_scan
from .shapes import Footprint, sample_footprint
from .worldmap import WorldMap
from .worlds import import_jns, make_world, world_obstacles

LABEL_DT = 0.1
SIM_DT = 0.05


class OUNoise:
    def __init__(self, std, tau, rng):
        self.std, self.tau, self.rng, self.x = std, tau, rng, 0.0

    def step(self, dt):
        a = dt / self.tau
        self.x += -a * self.x + self.std * np.sqrt(2 * a) * self.rng.normal()
        return self.x


def pick_world(cfg, rng):
    names = list(cfg["worlds"])
    w = np.array([cfg["worlds"][n].get("weight", 1.0) for n in names], float)
    return names[rng.choice(len(names), p=w / w.sum())]


def lidar_mount(fp, cfg, rng):
    lo, hi = cfg["shapes"].get("lidar_mount_x", [0.0, 0.8])
    front = max(fp.bounds[1], 0.0)
    m = np.array([rng.uniform(lo, hi) * front, 0.0, 0.0])
    if not fp.contains(m[None, :2])[0]:
        m[:2] = 0.0
    return m


def setup_episode(seed, cfg, footprint=None, world=None):
    """World, layout, footprint, lidar mount, ground truth and expert for one seed. Shared by data
    generation and closed-loop evaluation. Returns a dict."""
    import_jns(cfg.get("jns_path"))
    rng = np.random.default_rng([seed, 3])
    world = world or pick_world(cfg, rng)
    env = make_world(world, cfg)
    ecfg = SE2ExpertConfig.from_dict(cfg["expert"])
    tries = 1 if footprint is not None else 1 + int(cfg["shapes"].get("retries", 0))
    for attempt in range(tries):
        # no path for this shape (e.g. too wide for every door): same world and seed, another shape
        fp = footprint if footprint is not None else sample_footprint(rng, cfg["shapes"])
        if hasattr(env, "robot_width"):
            env.robot_width, env.robot_length = fp.width, fp.length
        layout = env.sample_episode(seed)
        obstacles = world_obstacles(env, layout)
        wm = WorldMap.for_episode(env, layout, obstacles, res=cfg.get("world_res", 0.05))
        expert = SE2Expert(wm, fp, ecfg, layout.start, layout.goal[:2], np.random.default_rng([seed, 11]))
        fp_points = fp.sample_points()
        if (wm.footprint_clearance(fp_points, layout.start[None])[0] >= 0
                and expert.plan(layout.start) is not None):
            break
    return dict(seed=seed, world=world, env=env, layout=layout, footprint=fp, fp_points=fp_points,
                mount=lidar_mount(fp, cfg, rng), worldmap=wm, expert=expert, ecfg=ecfg, rng=rng,
                shape_attempts=attempt + 1)


def episode_plan(index, cfg):
    dg = cfg["datagen"]
    seed = int(dg["seed_offset"]) + index
    noisy = np.random.default_rng([seed, 7]).random() < dg["recovery_fraction"]
    return seed, bool(noisy)


def simulate_episode(index, cfg):
    """Returns (arrays, info); arrays is None if the episode could not be planned."""
    from jackal_nav_sim.expert import Follower, rollout_label, unicycle_step
    from jackal_nav_sim.geometry import pose_in_frame, wrap_angle

    dg, nz = cfg["datagen"], cfg["noise"]
    seed, noisy = episode_plan(index, cfg)
    t0 = time.perf_counter()
    ep = setup_episode(seed, cfg)
    fp, wm, expert, ecfg, layout = ep["footprint"], ep["worldmap"], ep["expert"], ep["ecfg"], ep["layout"]
    fcfg = ecfg.follower_cfg()
    lcfg = LidarConfig.from_dict(cfg["lidar"])
    rng = np.random.default_rng([seed, 13])
    horizon = int(dg["horizon"])
    info = dict(index=index, seed=seed, noisy=noisy, world=ep["world"], family=fp.family,
                footprint=fp.to_dict(), mount=ep["mount"].tolist(), outcome="", replans=0,
                setup_s=round(time.perf_counter() - t0, 2), vi_iterations=expert.iterations,
                shape_attempts=ep["shape_attempts"])

    pose = layout.start.copy()
    if noisy and rng.random() < nz["offcourse_prob"]:
        pose[2] = float(wrap_angle(pose[2] + rng.uniform(-1, 1) * nz["offcourse_yaw"]))
    goal = layout.goal
    if wm.footprint_clearance(ep["fp_points"], pose[None])[0] < 0:
        info["outcome"] = "start_in_collision"
        return None, info
    plan = expert.plan(pose, 0.0)
    if plan is None:
        info["outcome"] = "no_path"
        return None, info

    follower = Follower(plan, fcfg)
    v = w = 0.0
    v_noise = OUNoise(nz["v_std"], nz["tau"], rng) if noisy else None
    w_noise = OUNoise(nz["w_std"], nz["tau"], rng) if noisy else None
    kick_left, kick_w = 0.0, 0.0
    frame_every = max(1, int(round(dg["frame_period"] / SIM_DT)))
    log_every = int(round(LABEL_DT / SIM_DT))
    last_plan_t = 0.0
    keys = ("t", "pose", "vel", "traj", "goal_robot", "label_clearance", "clearance", "plan_id", "scan")
    frames = {k: [] for k in keys}
    log_pose = []
    plan_id = 0
    t, step = 0.0, 0
    progress_t, progress_d = 0.0, np.hypot(*(goal[:2] - pose[:2]))
    outcome = None
    while outcome is None:
        if step % log_every == 0:
            log_pose.append(pose.copy())
        if step % frame_every == 0:
            if noisy:
                _, dev = follower.project(pose[:2])
                if t - last_plan_t >= ecfg.replan_period or dev > ecfg.replan_deviation:
                    new = expert.plan(pose, max(v, 0.0))
                    info["replans"] += 1
                    last_plan_t = t
                    if new is not None:
                        plan, follower = new, Follower(new, fcfg)
                        plan_id += 1
            label, label_world = rollout_label(plan, fcfg, pose, v, w, horizon=horizon, label_dt=LABEL_DT)
            frames["t"].append(t)
            frames["pose"].append(pose.copy())
            frames["vel"].append((v, w))
            frames["traj"].append(label)
            frames["goal_robot"].append(pose_in_frame(goal, pose))
            frames["label_clearance"].append(float(wm.footprint_clearance(ep["fp_points"], label_world).min()))
            frames["clearance"].append(float(wm.footprint_clearance(ep["fp_points"], pose[None])[0]))
            frames["plan_id"].append(plan_id)
            frames["scan"].append(simulate_scan(wm, pose, ep["mount"], lcfg).astype(np.float16))

        v_cmd, w_cmd = follower.command(pose)
        if noisy:
            v_cmd += v_noise.step(SIM_DT)
            w_cmd += w_noise.step(SIM_DT)
            if kick_left <= 0 and rng.random() < nz["kick_rate"] * SIM_DT:
                kick_left = rng.uniform(*nz["kick_duration"])
                kick_w = rng.choice([-1, 1]) * rng.uniform(*nz["kick_w"])
            if kick_left > 0:
                w_cmd += kick_w
                kick_left -= SIM_DT
        pose, v, w = unicycle_step(pose, v, w, v_cmd, w_cmd, SIM_DT, fcfg)
        t += SIM_DT
        step += 1
        d = float(np.hypot(*(goal[:2] - pose[:2])))
        if wm.footprint_clearance(ep["fp_points"], pose[None])[0] < 0:
            outcome = "collision"
        elif d < ecfg.goal_tolerance + 0.05 and abs(v) < 0.05:
            outcome = "success"
        elif t >= ecfg.max_time:
            outcome = "timeout"
        elif d < progress_d - 0.25:
            progress_t, progress_d = t, d
        elif t - progress_t > 15.0:
            outcome = "stuck"
    log_pose.append(pose.copy())
    info["outcome"] = outcome

    F = len(frames["t"])
    arr = {}
    for k in keys:
        dt = {"plan_id": np.int32, "t": np.float64, "pose": np.float64, "scan": np.float16}.get(k, np.float32)
        arr[k] = np.asarray(frames[k], dtype=dt)
    log_pose = np.asarray(log_pose)
    executed = np.zeros((F, horizon, 3), np.float32)
    exec_valid = np.zeros(F, bool)
    for i in range(F):
        k0 = int(round(arr["t"][i] / LABEL_DT))
        fut = log_pose[k0 + 1:k0 + 1 + horizon]
        if len(fut) == horizon:
            exec_valid[i] = True
        elif outcome == "success":
            fut = np.vstack([fut, np.repeat(log_pose[-1:], horizon - len(fut), 0)]) if len(fut) else \
                np.repeat(log_pose[-1:], horizon, 0)
            exec_valid[i] = True
        if len(fut):
            executed[i, :len(fut)] = _to_frame(fut, arr["pose"][i])
    # train on frames whose label keeps the footprint collision-free and with no collision ahead
    valid = arr["label_clearance"] >= 0.0
    if outcome == "collision":
        valid &= arr["t"] < t - horizon * LABEL_DT
    arr.update(traj_executed=executed, executed_valid=exec_valid, valid=valid,
               goal=goal.astype(np.float64), start=layout.start.astype(np.float64), seed=np.int64(seed),
               noisy=np.bool_(noisy), outcome=np.array(outcome), mount=ep["mount"].astype(np.float32),
               footprint_json=np.array(json.dumps(fp.to_dict())), world=np.array(ep["world"]))
    info.update(frames=F, valid_frames=int(valid.sum()), duration=round(t, 2),
                path_length=float(np.sum(np.linalg.norm(np.diff(log_pose[:, :2], axis=0), axis=1))),
                min_clearance=float(np.min(arr["clearance"])), total_s=round(time.perf_counter() - t0, 2))
    return arr, info


def _to_frame(fut, pose):
    from jackal_nav_sim.geometry import wrap_angle
    c, s = np.cos(pose[2]), np.sin(pose[2])
    dx, dy = fut[:, 0] - pose[0], fut[:, 1] - pose[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap_angle(fut[:, 2] - pose[2])], 1)


# ----------------------------------------------------------------------------- stage 1: episodes
def _worker(args):
    index, cfg, out_dir = args
    ep_dir = Path(out_dir) / "episodes" / f"ep_{index:05d}"
    if (ep_dir / "samples.npz").exists() or (ep_dir / "FAILED.json").exists():
        return {"index": index, "skipped": True}
    try:
        arr, info = simulate_episode(index, cfg)
    except Exception as e:
        info = {"index": index, "outcome": "error", "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()}
        arr = None
    ep_dir.mkdir(parents=True, exist_ok=True)
    if arr is None:
        (ep_dir / "FAILED.json").write_text(json.dumps(info, indent=2, default=str))
    else:
        tmp = ep_dir / "samples.tmp.npz"
        np.savez_compressed(tmp, **arr)
        tmp.replace(ep_dir / "samples.npz")
        (ep_dir / "info.json").write_text(json.dumps(info, indent=2, default=float))
    return info


def run_episodes(cfg, out_dir, workers, log=print):
    n = int(cfg["datagen"]["episodes"])
    jobs = [(i, cfg, str(out_dir)) for i in range(n)]
    t0 = time.time()
    done, outcomes = 0, {}
    ctx = mp.get_context("fork")
    with ctx.Pool(max(1, workers)) as pool:
        for info in pool.imap_unordered(_worker, jobs, chunksize=1):
            done += 1
            if info.get("skipped"):
                continue
            outcomes[info["outcome"]] = outcomes.get(info["outcome"], 0) + 1
            if info.get("error"):
                log(f"[datagen] episode {info['index']} failed: {info['error']}")
            if done % 25 == 0 or done == n:
                rate = done / max(time.time() - t0, 1e-6)
                log(f"[datagen] {done}/{n} episodes  {rate:.2f}/s  outcomes {outcomes}", flush=True)
    return outcomes


# ----------------------------------------------------------------------------- stage 2: index
def build_index(cfg, out_dir, log=print):
    """all_samples.npz (per frame): scans (N, n_beams) f16, traj (N, 64, 3), traj_executed, executed_valid,
    valid, cur_vel (N, 2), goal_robot (N, 3), world_pose (N, 3), frame_times, clearance, episode_ids,
    split; per episode: episode_name, episode_seed, episode_world, episode_family, episode_mount (E, 3),
    episode_noisy, episode_outcome, episode_split. shapes.json: footprints by episode id."""
    out_dir = Path(out_dir)
    eps = sorted(p for p in (out_dir / "episodes").glob("ep_*") if (p / "samples.npz").exists())
    if not eps:
        raise SystemExit(f"no episodes under {out_dir}")
    sp = cfg["datagen"]["split"]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(eps))
    n_val = int(round(sp.get("validation", 0.05) * len(eps)))
    n_test = int(round(sp.get("test", 0.05) * len(eps)))
    ep_split = np.array(["train"] * len(eps), dtype=object)
    ep_split[order[:n_val]] = "validation"
    ep_split[order[n_val:n_val + n_test]] = "test"
    cols = {k: [] for k in ("scans", "traj", "traj_executed", "executed_valid", "valid", "cur_vel", "goal_robot",
                            "world_pose", "frame_times", "clearance", "episode_ids", "split")}
    per_ep = {k: [] for k in ("name", "seed", "world", "family", "mount", "noisy", "outcome", "split")}
    shapes = []
    for e, ep in enumerate(eps):
        a = np.load(ep / "samples.npz")
        F = len(a["t"])
        cols["scans"].append(a["scan"])
        cols["traj"].append(a["traj"])
        cols["traj_executed"].append(a["traj_executed"])
        cols["executed_valid"].append(a["executed_valid"])
        cols["valid"].append(a["valid"])
        cols["cur_vel"].append(a["vel"])
        cols["goal_robot"].append(a["goal_robot"])
        cols["world_pose"].append(a["pose"].astype(np.float32))
        cols["frame_times"].append(a["t"].astype(np.float32))
        cols["clearance"].append(a["clearance"])
        cols["episode_ids"].append(np.full(F, e, np.int32))
        cols["split"].append(np.array([ep_split[e]] * F))
        fpd = json.loads(str(a["footprint_json"]))
        shapes.append(fpd)
        per_ep["name"].append(ep.name)
        per_ep["seed"].append(int(a["seed"]))
        per_ep["world"].append(str(a["world"]))
        per_ep["family"].append(fpd["family"])
        per_ep["mount"].append(a["mount"])
        per_ep["noisy"].append(bool(a["noisy"]))
        per_ep["outcome"].append(str(a["outcome"]))
        per_ep["split"].append(ep_split[e])
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    arr["split"] = arr["split"].astype("U10")
    for k, v in per_ep.items():
        arr[f"episode_{k}"] = np.asarray(v) if k != "mount" else np.asarray(v, np.float32)
    arr["episode_split"] = arr["episode_split"].astype("U10")
    arr["traj_times"] = (np.arange(arr["traj"].shape[1]) + 1) * LABEL_DT
    np.savez(out_dir / "all_samples.npz", **arr)
    (out_dir / "shapes.json").write_text(json.dumps(shapes))
    failed = [json.loads(p.read_text()) for p in (out_dir / "episodes").glob("ep_*/FAILED.json")]
    fam = {}
    for f, s in zip(per_ep["family"], per_ep["split"]):
        fam.setdefault(f, 0)
        fam[f] += 1
    meta = {
        "episodes": len(eps), "frames": int(len(arr["valid"])), "valid_frames": int(arr["valid"].sum()),
        "failed_episodes": len(failed),
        "failed_outcomes": {o: sum(f.get("outcome") == o for f in failed) for o in {f.get("outcome") for f in failed}},
        "outcomes": {o: per_ep["outcome"].count(o) for o in set(per_ep["outcome"])},
        "worlds": {w: per_ep["world"].count(w) for w in set(per_ep["world"])},
        "families": fam,
        "splits": {s: int(np.sum(ep_split == s)) for s in ("train", "validation", "test")},
        "valid_frames_by_split": {s: int(arr["valid"][arr["split"] == s].sum()) for s in ("train", "validation", "test")},
        "lidar": cfg["lidar"], "local_map": cfg["local_map"],
        "disk_mb": round(sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"[datagen] index: {meta['episodes']} episodes, {meta['valid_frames']}/{meta['frames']} valid frames, "
        f"outcomes {meta['outcomes']}, failed {meta['failed_outcomes']}, worlds {meta['worlds']}, families {fam}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stage", choices=["all", "episodes", "index"], default="all")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="continue even if the saved config differs")
    args = ap.parse_args()
    cfg = load_world_config(args.config, args.set)
    dg = cfg["datagen"]
    out = resolve(dg["output_dir"]) / dg["name"]
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "config.yaml"
    if saved.exists() and not args.force:
        old = yaml.safe_load(open(saved))
        keep = ("datagen",)
        strip = lambda c: {k: v for k, v in c.items() if k not in keep}
        if strip(old) != strip(cfg) or {k: v for k, v in old["datagen"].items() if k not in ("episodes", "workers")} != \
                {k: v for k, v in dg.items() if k not in ("episodes", "workers")}:
            raise SystemExit(f"{saved} has different settings; use a new datagen.name or --force")
    yaml.safe_dump(cfg, open(saved, "w"), sort_keys=False)
    import_jns(cfg.get("jns_path"))
    if args.stage in ("all", "episodes"):
        run_episodes(cfg, out, args.workers or dg["workers"])
    if args.stage in ("all", "index"):
        build_index(cfg, out)


if __name__ == "__main__":
    main()
