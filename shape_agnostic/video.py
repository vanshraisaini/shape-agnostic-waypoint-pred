"""Videos of episodes: top-down world, the robot's footprint as it drives, its trail, the lidar returns, all k
policy samples (thin) and the chosen plan (thick) at the latest replan; next to it the footprint's C-space
slice at the robot's current heading, with the robot as a point moving through it. Plus a montage that tiles
several (world-only) episode videos into one (shorter ones hold their last frame)."""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def to_h264(path):
    """Re-encode an OpenCV mp4v file as H.264 (plays in browsers, VS Code, Slack); no-op without ffmpeg."""
    if shutil.which("ffmpeg") is None:
        return path
    path = Path(path)
    tmp = path.with_suffix(".h264.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", "-movflags", "+faststart", str(tmp)], capture_output=True)
    if r.returncode == 0:
        tmp.replace(path)
    return path


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def render_episode(ep, rec, path, title="", fps=10, sim_dt=0.05, width_px=960, max_height_px=720,
                   cspace_panel=True, cspace_bins=64):
    """ep: setup_episode() dict; rec: run_episode(record=True) recording with
    poses (N, 3) every sim step and replans [{step, hits (M, 2), samples (k, H, 2), plan (H, 3)}].

    cspace_panel: second panel with the footprint's ground-truth C-space over the whole map, the slice at
    the robot's current world heading (cspace_bins bins over 360 deg): black = the footprint at that
    position and heading would overlap an obstacle (C-obstacle), mid grey -> white = free, clearance 0 -> 0.6 m. The robot is a
    point (red if it is inside a C-obstacle) with a heading arrow, its trail and the current plan."""
    plt = _mpl()
    from matplotlib.patches import Polygon
    from .plotting import draw_world
    wm, fp, lay = ep["worldmap"], ep["footprint"], ep["layout"]
    b = wm.bounds
    aspect = (b[3] - b[2]) / (b[1] - b[0])
    w_in = width_px / 100
    h_map = min(max(w_in * aspect, 2.5), max_height_px / 100)
    if not cspace_panel:
        fig, ax = plt.subplots(figsize=(w_in, h_map + 0.5), dpi=100)
    elif aspect < 0.55:                                        # long, flat maps: panels stacked
        fig, (ax, axc) = plt.subplots(2, 1, figsize=(w_in, 2 * h_map + 1.0), dpi=100)
    else:                                                      # panels side by side
        fig, (ax, axc) = plt.subplots(1, 2, figsize=(2 * w_in, h_map + 0.5), dpi=100)
    draw_world(ax, wm)
    ax.plot(*lay.start[:2], "go", ms=7)
    ax.plot(*lay.goal[:2], "r*", ms=12)
    ax.set_xlim(b[0], b[1])
    ax.set_ylim(b[2], b[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ttl = ax.set_title(title, fontsize=10)
    trail, = ax.plot([], [], "-", color="tab:blue", lw=1.2)
    hits, = ax.plot([], [], ".", color="tab:cyan", ms=1.5)
    samples = [ax.plot([], [], "-", color="tab:purple", lw=0.7, alpha=0.6)[0] for _ in range(16)]
    plan, = ax.plot([], [], "-", color="tab:orange", lw=2.0)
    patches = [ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, fc="tab:blue", ec="navy", alpha=0.75, lw=1.2))
               for _ in fp.parts]
    if cspace_panel:
        from .cspace import GlobalCSpace
        grid = wm.regrid(0.1)
        gcs = GlobalCSpace(grid, fp, n_theta=cspace_bins)
        gb = grid.bounds
        def shade(c):                       # C-obstacle black; free from mid grey (touching) to white (>= 0.6 m)
            return np.where(c <= 0, 0.0, 0.5 + 0.5 * np.clip(c / 0.6, 0, 1)).T
        im = axc.imshow(shade(gcs.clear[0]), origin="lower", extent=gb, cmap="gray", vmin=0.0, vmax=1.0,
                        interpolation="nearest")
        axc.plot(*lay.start[:2], "go", ms=7)
        axc.plot(*lay.goal[:2], "r*", ms=12)
        c_trail, = axc.plot([], [], "-", color="tab:blue", lw=1.2)
        c_plan, = axc.plot([], [], "-", color="tab:orange", lw=1.5)
        c_head, = axc.plot([], [], "-", color="tab:red", lw=2.0)
        c_pt, = axc.plot([], [], "o", ms=6, mec="k", mew=0.8)
        axc.set_xlim(b[0], b[1])
        axc.set_ylim(b[2], b[3])
        axc.set_aspect("equal")
        axc.set_xticks([])
        axc.set_yticks([])
        c_ttl = axc.set_title("", fontsize=10)
        cur_bin = -1
        arrow = max(0.6, 0.04 * (b[1] - b[0]))
    fig.tight_layout()
    poses = rec["poses"]
    every = max(1, int(round(1.0 / (fps * sim_dt))))
    replans = rec["replans"]
    writer = None
    r = -1
    frames = list(range(0, len(poses), every)) + [len(poses) - 1] * fps     # hold the end for 1 s
    for k in frames:
        while r + 1 < len(replans) and replans[r + 1]["step"] <= k:
            r += 1
        pose = poses[k]
        trail.set_data(poses[:k + 1, 0], poses[:k + 1, 1])
        for patch, part in zip(patches, fp.world_outline(pose)):
            patch.set_xy(part)
        if r >= 0:
            rp = replans[r]
            h = rp.get("hits")
            hits.set_data(*(h.T if h is not None and len(h) else ([], [])))
            s = rp.get("samples")
            for j, line in enumerate(samples):
                if s is not None and j < len(s):
                    line.set_data(s[j][:, 0], s[j][:, 1])
                else:
                    line.set_data([], [])
            plan.set_data(rp["plan"][:, 0], rp["plan"][:, 1])
        ttl.set_text(f"{title}   t = {k * sim_dt:4.1f} s")
        if cspace_panel:
            yaw = float(pose[2]) % (2 * np.pi)
            kb = int(np.round(yaw / (2 * np.pi / cspace_bins))) % cspace_bins
            if kb != cur_bin:
                im.set_data(shade(gcs.clear[kb]))
                cur_bin = kb
            c_trail.set_data(poses[:k + 1, 0], poses[:k + 1, 1])
            if r >= 0:
                c_plan.set_data(replans[r]["plan"][:, 0], replans[r]["plan"][:, 1])
            c_head.set_data([pose[0], pose[0] + arrow * np.cos(pose[2])], [pose[1], pose[1] + arrow * np.sin(pose[2])])
            clr = float(gcs.lookup(np.asarray(pose, float)[None])[0])
            c_pt.set_data([pose[0]], [pose[1]])
            c_pt.set_color("tab:red" if clr <= 0 else "tab:blue")
            c_pt.set_markeredgecolor("k")
            c_ttl.set_text(f"C-space slice at the robot's heading theta = {np.rad2deg(kb * 2 * np.pi / cspace_bins):5.1f} deg"
                           f"   (robot = point, clearance {clr:+.2f} m)")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if writer is None:
            h_px, w_px = img.shape[:2]
            h_px, w_px = h_px - h_px % 2, w_px - w_px % 2                 # H.264 needs even sizes
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_px, h_px))
        writer.write(cv2.cvtColor(np.ascontiguousarray(img[:h_px, :w_px]), cv2.COLOR_RGB2BGR))
    writer.release()
    plt.close(fig)
    return to_h264(path)


def montage(paths, out, cols=2, tile=(640, 400), fps=10, labels=None):
    """Tile videos into a grid (letterboxed to `tile`); runs as long as the longest one."""
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    rows = int(np.ceil(len(paths) / cols))
    W, H = tile
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cols * W, rows * H))
    last = [np.zeros((H, W, 3), np.uint8) for _ in caps]
    done = [False] * len(caps)
    while not all(done):
        canvas = np.full((rows * H, cols * W, 3), 255, np.uint8)
        for i, cap in enumerate(caps):
            if not done[i]:
                ok, fr = cap.read()
                if ok:
                    s = min(W / fr.shape[1], H / fr.shape[0])
                    fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)), interpolation=cv2.INTER_AREA)
                    t = np.full((H, W, 3), 255, np.uint8)
                    y0, x0 = (H - fr.shape[0]) // 2, (W - fr.shape[1]) // 2
                    t[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr
                    last[i] = t
                else:
                    done[i] = True
            r, c = divmod(i, cols)
            canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = last[i]
            cv2.rectangle(canvas, (c * W, r * H), ((c + 1) * W - 1, (r + 1) * H - 1), (200, 200, 200), 1)
        if not all(done):
            writer.write(canvas)
    writer.release()
    for c in caps:
        c.release()
    return to_h264(out)
