"""Figures: top-down episodes (world, footprint along the path) and single frames (lidar, local C-space,
label and policy samples)."""
import numpy as np


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def draw_footprint(ax, fp, pose, **kw):
    from matplotlib.patches import Polygon
    for part in fp.world_outline(pose):
        ax.add_patch(Polygon(part, closed=True, **{"fill": False, "lw": 0.8, **kw}))


def draw_world(ax, worldmap, alpha=1.0):
    wm = worldmap
    ext = (wm.x0, wm.x0 + wm.nx * wm.res, wm.y0, wm.y0 + wm.ny * wm.res)
    ax.imshow((wm.sdf.T <= 0), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4, alpha=alpha,
              interpolation="nearest")
    ax.set_aspect("equal")


def episode_figure(ep, executed=None, frames=None, labels=None, title=None, every=1.0, plans=None):
    """ep: setup_episode() dict. executed: (N, 3) world poses (0.05-0.1 s apart); labels: list of
    (F, 3) world poses drawn thin; plans: list of (H, 3) world poses (policy plans)."""
    plt = _mpl()
    wm, fp, lay = ep["worldmap"], ep["footprint"], ep["layout"]
    b = wm.bounds
    w = max(6.0, min(16.0, (b[1] - b[0]) / 3))
    fig, ax = plt.subplots(figsize=(w, max(3.5, w * (b[3] - b[2]) / max(b[1] - b[0], 1e-6))))
    draw_world(ax, wm)
    ax.plot(*lay.start[:2], "go", ms=8)
    ax.plot(*lay.goal[:2], "r*", ms=12)
    if executed is not None and len(executed):
        ex = np.asarray(executed)
        ax.plot(ex[:, 0], ex[:, 1], "b-", lw=1.2)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ex[:, :2], axis=0), axis=1))])
        for s in np.arange(0, d[-1], every):
            k = int(np.searchsorted(d, s))
            draw_footprint(ax, fp, ex[min(k, len(ex) - 1)], color="tab:blue", alpha=0.7)
        draw_footprint(ax, fp, ex[-1], color="tab:blue", lw=1.5)
    for lbl in labels or []:
        ax.plot(lbl[:, 0], lbl[:, 1], "-", color="tab:orange", lw=0.6, alpha=0.7)
    for pl in plans or []:
        ax.plot(pl[:, 0], pl[:, 1], "-", color="tab:purple", lw=0.6, alpha=0.6)
    ax.set_xlim(b[0], b[1])
    ax.set_ylim(b[2], b[3])
    ax.set_title(title or f"seed {ep['seed']}  {ep['world']}  {fp.family}  "
                 f"L {fp.length:.2f} W {fp.width:.2f} m", fontsize=9)
    fig.tight_layout()
    return fig


def frame_figure(cs, visible, fp, map_cfg, ranges=None, mount=None, lidar_cfg=None, label=None, samples=None,
                 title=None, thetas=(0, 4, 8, 12)):
    """Left: robot-frame view (visible area, lidar returns, footprint at the origin and along the label).
    Right: C-space slices at the given heading bins (white = free, black = C-obstacle)."""
    plt = _mpl()
    from .lidar import scan_points
    x0, x1 = map_cfg.x_range
    y0, y1 = map_cfg.y_range
    ext = (x0, x1, y0, y1)
    n = len(thetas)
    fig, axes = plt.subplots(1, n + 1, figsize=(4.2 * (n + 1), 4.4))
    ax = axes[0]
    ax.imshow(visible.T, origin="lower", extent=ext, cmap="Greys_r", vmin=-1, vmax=1.5, interpolation="nearest")
    if ranges is not None:
        hits, _, _ = scan_points(ranges, mount, lidar_cfg)
        ax.plot(hits[:, 0], hits[:, 1], "k.", ms=1.5)
    draw_footprint(ax, fp, (0, 0, 0), color="tab:blue", lw=1.5)
    if samples is not None:
        for s in samples:
            ax.plot(s[:, 0], s[:, 1], "-", color="tab:purple", lw=0.8, alpha=0.7)
    if label is not None:
        ax.plot(label[:, 0], label[:, 1], "-", color="tab:orange", lw=1.5)
        for k in range(7, len(label), 8):
            draw_footprint(ax, fp, label[k], color="tab:orange", alpha=0.8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_title(title or "lidar / visible / label", fontsize=9)
    n_theta = cs.shape[0]
    hits = scan_points(ranges, mount, lidar_cfg)[0] if ranges is not None else None
    for a, k in zip(axes[1:], thetas):
        if hits is not None:
            a.plot(hits[:, 0], hits[:, 1], ".", color="tab:cyan", ms=1.0)
        a.imshow(cs[k].T, origin="lower", extent=ext, cmap="gray", vmin=-0.1, vmax=map_cfg.clip, interpolation="nearest")
        a.contour(np.linspace(x0, x1, cs.shape[1]), np.linspace(y0, y1, cs.shape[2]), cs[k].T, levels=[0.0],
                  colors="red", linewidths=0.6)
        th = 2 * np.pi * k / n_theta
        a.arrow(0, 0, 0.8 * np.cos(th), 0.8 * np.sin(th), color="tab:blue", width=0.05)
        if label is not None:
            a.plot(label[:, 0], label[:, 1], "-", color="tab:orange", lw=1.0)
        a.set_title(f"C-space slice theta = {np.rad2deg(th):.0f} deg", fontsize=9)
        a.set_xlim(x0, x1)
        a.set_ylim(y0, y1)
        a.set_aspect("equal")
    fig.tight_layout()
    return fig
