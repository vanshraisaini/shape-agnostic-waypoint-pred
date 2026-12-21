"""Core tests (CPU, ~1 min):  python tests/test_core.py   (or pytest tests/)"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_agnostic.config import load_world_config                                  # noqa: E402
from shape_agnostic.cspace import (GlobalCSpace, LocalMapConfig, erode_cspace, local_cspace,  # noqa: E402
                                   lookup_numpy, lookup_torch)
from shape_agnostic.data import StepNormalizer                                       # noqa: E402
from shape_agnostic.lidar import LidarConfig, beam_angles, simulate_scan             # noqa: E402
from shape_agnostic.shapes import (FAMILIES, PRESETS, circle, get_footprint, l_shape,  # noqa: E402
                                   rectangle, rotate, sample_footprint)
from shape_agnostic.worlds import import_jns                                         # noqa: E402

import_jns()
from jackal_nav_sim.layout import Placement                                          # noqa: E402

from shape_agnostic.worldmap import WorldMap                                         # noqa: E402


def box_world(obstacles, bounds=(-5, 15, -5, 5), res=0.05):
    x0, x1, y0, y1 = bounds

    def boundary(X, Y):
        return np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
    return WorldMap(obstacles, (x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5), boundary, res)


def wall(name, x, y0, y1, t=0.2):
    return Placement(name, "wall", x, (y0 + y1) / 2, 0.0, dims={"size": (t, y1 - y0, 1.0)})


# ----------------------------------------------------------------------------- shapes
def test_footprint_families():
    rng = np.random.default_rng(0)
    cfg = load_world_config()["shapes"]
    for fam in FAMILIES:
        for _ in range(20):
            fp = sample_footprint(rng, cfg, families={fam: 1.0})
            assert fp.family == fam
            assert fp.radius <= cfg["max_radius"] + 1e-9 and fp.width <= cfg["max_width"] + 1e-9
            assert fp.contains(np.zeros((1, 2)))[0]
    for name in PRESETS:
        assert get_footprint(name).radius > 0
    r = rectangle(1.0, 0.5, 0.2)
    assert r.contains(np.array([[0.65, 0.2]]))[0] and not r.contains(np.array([[0.75, 0.0]]))[0]
    assert abs(r.sdf(np.array([[1.0, 0.0]]))[0] - 0.3) < 1e-9
    lf = l_shape(0.6, 0.4, 0.0, 0.3, 0.1, 0.0, +1)
    assert lf.contains(np.array([[0.0, 0.45]]))[0] and not lf.contains(np.array([[0.2, 0.45]]))[0]
    assert abs(lf.width - 0.7) < 1e-9


def test_kernel_erosion_matches_brute_force():
    """cv2 erosion with the rotated-footprint kernel == min of the field over the footprint at that pose."""
    rng = np.random.default_rng(1)
    res = 0.05
    nx, ny = 80, 70
    xs, ys = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    field = np.full((nx, ny), 5.0, np.float32)
    for _ in range(5):
        cx, cy = rng.uniform(0, nx * res), rng.uniform(0, ny * res)
        field = np.minimum(field, np.hypot(X - cx, Y - cy) - 0.2).astype(np.float32)
    fp = l_shape(0.7, 0.4, 0.1, 0.3, 0.12, 0.2, -1)
    pts = fp.sample_points(0.01, 0.02)
    for k, th in enumerate([0.0, 0.7, 2.0, 4.0]):
        cs = erode_cspace(field, [fp.kernel(th, res)], 9.0)[0]
        for _ in range(30):
            i, j = rng.integers(20, nx - 20), rng.integers(20, ny - 20)
            w = rotate(pts, th) + np.array([xs[i], ys[j]])
            ii = np.clip(np.round(w[:, 0] / res - 0.5).astype(int), 0, nx - 1)
            jj = np.clip(np.round(w[:, 1] / res - 0.5).astype(int), 0, ny - 1)
            brute = field[ii, jj].min()
            assert abs(cs[i, j] - brute) <= 1.5 * res, (th, cs[i, j], brute)


# ----------------------------------------------------------------------------- lidar and local C-space
def test_lidar_ranges():
    wm = box_world([Placement("b", "barrel", 4.0, 0.0)])          # radius 0.30
    cfg = LidarConfig(n_beams=360, max_range=12.0)
    r = simulate_scan(wm, np.array([0.0, 0.0, 0.0]), np.zeros(3), cfg)
    ang = beam_angles(cfg)
    k = np.argmin(np.abs(ang))
    assert abs(r[k] - 3.7) < 0.03, r[k]
    k = np.argmin(np.abs(ang - np.pi / 2))                       # boundary at y = 5
    assert abs(r[k] - 5.0) < 0.03, r[k]
    # mount offset forward by 0.5 m
    r2 = simulate_scan(wm, np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), cfg)
    assert abs(r2[np.argmin(np.abs(ang))] - 3.2) < 0.03


def test_local_cspace_geometry():
    """Wall 2 m ahead: a 1.2 x 0.4 m robot has 2 - 0.6 = 1.4 m clearance facing it, 2 - 0.2 = 1.8 m sideways
    (clip 3 m); 1.2 m ahead of the robot facing the wall it collides."""
    wm = box_world([wall("w", 2.1, -5, 5)], bounds=(-5, 15, -6, 6))
    lc = LidarConfig(n_beams=1440, max_range=12.0)
    mc = LocalMapConfig(x_range=[-3, 5], y_range=[-4, 4], res=0.05, n_theta=8, clip=3.0)
    fp = rectangle(1.2, 0.4)
    r = simulate_scan(wm, np.zeros(3), np.zeros(3), lc)
    cs, vis = local_cspace(r, np.zeros(3), fp.kernels(mc.n_theta, mc.res), lc, mc)
    assert cs.shape == (8, 160, 160) and vis.shape == (160, 160)
    v0 = lookup_numpy(cs, np.array([[0.0, 0.0, 0.0]]), mc)[0]
    v90 = lookup_numpy(cs, np.array([[0.0, 0.0, np.pi / 2]]), mc)[0]
    assert abs(v0 - 1.4) < 0.08 and abs(v90 - 1.8) < 0.08, (v0, v90)
    assert lookup_numpy(cs, np.array([[1.6, 0.0, 0.0]]), mc)[0] <= 0.02
    assert lookup_numpy(cs, np.array([[1.6, 0.0, np.pi / 2]]), mc)[0] > 0.1
    assert vis[mc.shape[0] // 2, mc.shape[1] // 2] == 1 and vis[-1, mc.shape[1] // 2] == 0   # behind the wall: unseen
    # torch lookup agrees with numpy at heading bin centres
    poses = np.array([[0.0, 0.0, 0.0], [0.3, -0.4, np.pi / 2], [1.0, 0.5, np.pi], [-1.0, 1.0, 3 * np.pi / 2]])
    t = lookup_torch(torch.from_numpy(cs)[None], torch.from_numpy(poses)[None], mc)[0].numpy()
    assert np.allclose(t, lookup_numpy(cs, poses, mc), atol=1e-4), (t, lookup_numpy(cs, poses, mc))


# ----------------------------------------------------------------------------- expert
def _expert_crossing(fp, seed=0):
    """Wall at x = 5 with a 0.9 m opening straight ahead and a 1.6 m opening 3 m to the side. Returns the
    y where the plan crosses the wall."""
    from shape_agnostic.expert import SE2Expert, SE2ExpertConfig
    obs = [wall("a", 5.0, -5.5, -0.45), wall("b", 5.0, 0.45, 2.2), wall("c", 5.0, 3.8, 5.5)]
    wm = box_world(obs, bounds=(-1, 11, -5, 5))
    cfg = SE2ExpertConfig(cost_noise=0.0)
    ex = SE2Expert(wm, fp, cfg, np.array([0.5, 0.0, 0.0]), np.array([9.5, 0.0]), np.random.default_rng(seed))
    plan = ex.plan(np.array([0.5, 0.0, 0.0]))
    assert plan is not None
    k = np.argmin(np.abs(plan.xy[:, 0] - 5.0))
    pts = fp.sample_points()
    poses = np.concatenate([plan.xy, np.arctan2(*np.gradient(plan.xy, axis=0).T[::-1])[:, None]], 1)
    assert wm.footprint_clearance(pts, poses).min() > 0.0
    return plan.xy[k, 1]


def test_expert_respects_shape():
    assert abs(_expert_crossing(circle(0.15))) < 0.3                 # small robot: the opening ahead
    assert _expert_crossing(rectangle(0.6, 0.9)) > 2.4                # wide robot: the wide opening
    assert _expert_crossing(l_shape(0.5, 0.35, 0.0, 0.35, 0.12, 0.0, +1)) > 2.4   # narrow body but an arm


def test_datagen_episode():
    from shape_agnostic.datagen import simulate_episode
    cfg = load_world_config()
    cfg["worlds"] = {"gates": cfg["worlds"]["gates"]}
    cfg["datagen"]["recovery_fraction"] = 0.0
    arr, info = simulate_episode(3, cfg)
    assert arr is not None and info["outcome"] == "success", info
    F = len(arr["t"])
    assert arr["scan"].shape == (F, cfg["lidar"]["n_beams"]) and arr["traj"].shape == (F, 64, 3)
    assert arr["valid"].mean() > 0.95 and (arr["label_clearance"][arr["valid"]] >= 0).all()


# ----------------------------------------------------------------------------- learning side
def test_normalizer_roundtrip_with_wrap():
    rng = np.random.default_rng(0)
    yaw = np.cumsum(rng.uniform(-0.3, 0.3, (16, 32)), -1)
    traj = np.stack([np.cumsum(rng.uniform(0, 0.1, (16, 32)), -1), rng.normal(0, 1, (16, 32)),
                     (yaw + np.pi) % (2 * np.pi) - np.pi], -1).astype(np.float32)
    n = StepNormalizer.fit(traj)
    back = n.denormalize(n.normalize(traj))
    assert np.allclose(back[..., :2], traj[..., :2], atol=1e-4)
    d = (back[..., 2] - traj[..., 2] + np.pi) % (2 * np.pi) - np.pi
    assert np.abs(d).max() < 1e-4
    bt = n.denormalize(torch.from_numpy(n.normalize(traj)))
    assert np.allclose(bt.numpy()[..., :2], traj[..., :2], atol=1e-4)


def _tiny_cfg(encoder, conditioning="global"):
    from shape_agnostic.train_config import Config
    cfg = Config.from_dict({"data": {"horizon": 16}, "model": {"encoder": encoder, "channels": [4, 8, 16],
                                                               "conditioning": conditioning, "token_channels": [4, 8, 16],
                                                               "attn_dim": 32, "attn_heads": 4,
                                                               "z_dim": 64, "cond_dim": 64, "unet_dims": [32, 64]}})
    cfg.local_map = {"x_range": [-2, 4], "y_range": [-3, 3], "res": 0.2, "n_theta": 8, "clip": 1.0}
    cfg.lidar = LidarConfig(n_beams=180).to_dict()
    return cfg


def test_model_overfits_and_runner():
    from shape_agnostic.model import FlowPolicy
    torch.manual_seed(0)
    norm = StepNormalizer([0.1, 0.0, 0.0], [0.05, 0.02, 0.03])
    for enc, cond in (("conv3d", "global"), ("conv2d", "global"), ("conv3d", "cross_attention")):
        cfg = _tiny_cfg(enc, cond)
        m = FlowPolicy(cfg)
        m.set_normalizer(norm)
        B = 4
        batch = {"cspace": torch.rand(B, 8, 30, 30), "visible": torch.ones(B, 30, 30, dtype=torch.uint8),
                 "goal": torch.rand(B, 3), "vel": torch.rand(B, 2), "steps": torch.randn(B, 16, 3)}
        opt = torch.optim.Adam(m.parameters(), 2e-3)
        m.mcfg.goal_dropout = 0.0
        first = None
        for i in range(150):
            loss = m.loss(batch)
            first = first or loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert loss.item() < 0.5 * first, (enc, cond, first, loss.item())
        assert m.sample(batch, k=3, steps=4).shape == (B, 3, 16, 3)
    # option B: the k samples of a scene share its tokens; that must equal one run per sample
    m.eval()
    with torch.no_grad():
        c, tok = m.encode(batch)
        x, t = torch.randn(B * 3, 16, 3), torch.rand(B * 3)
        c3 = c.repeat_interleave(3, 0)
        a = m.velocity(x, t, c3, tok)
        assert torch.allclose(a, m.velocity(x, t, c3, tok.repeat_interleave(3, 0)), atol=1e-4)
    # deployment wrapper on a checkpoint
    from shape_agnostic.ema import EMA
    from shape_agnostic.inference import ShapeAgnosticRunner
    ema = EMA(m)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "best.pt"
        torch.save({"ema": ema.state_dict(), "config": cfg.to_dict(),
                    "normalizer": {"mean": [0.1, 0.0, 0.0], "std": [0.05, 0.02, 0.03]}}, p)
        runner = ShapeAgnosticRunner(str(p), device="cpu", k=4, steps=3)
        runner.set_robot(get_footprint("long_cart"), (0.2, 0.0, 0.0))
        wm = box_world([Placement("b", "barrel", 3.0, 0.5)])
        scan = simulate_scan(wm, np.zeros(3), np.array([0.2, 0, 0]), LidarConfig(n_beams=180))
        kp = runner.act(scan, np.array([8.0, 0.0]), (0.5, 0.0), pose=np.zeros(3))
        assert kp.shape == (16, 3) and np.isfinite(kp).all()
        kp2 = runner.act(scan, np.array([8.0, 0.0]), (0.5, 0.0), pose=np.array([0.05, 0, 0]))
        assert kp2.shape == (16, 3)


def test_policy_reads_map():
    """Two scenes that differ only in the map (obstacle left / right) need opposite swerves."""
    from shape_agnostic.model import FlowPolicy
    for cond in ("global", "cross_attention"):
        torch.manual_seed(0)
        m = FlowPolicy(_tiny_cfg("conv3d", cond))
        m.set_normalizer(StepNormalizer([0.1, 0.0, 0.0], [0.05, 0.02, 0.03]))
        m.mcfg.goal_dropout = 0.0
        cs, steps = torch.ones(2, 8, 30, 30), torch.zeros(2, 16, 3)
        cs[0, :, 12:20, 16:24], cs[1, :, 12:20, 6:14] = 0, 0
        steps[0, :, 1], steps[1, :, 1] = -1, 1
        batch = {"cspace": cs, "visible": torch.ones(2, 30, 30, dtype=torch.uint8), "goal": torch.ones(2, 3),
                 "vel": torch.ones(2, 2), "steps": steps}
        batch = {k: v.repeat_interleave(16, 0) for k, v in batch.items()}
        opt = torch.optim.Adam(m.parameters(), 2e-3)
        for _ in range(250):
            opt.zero_grad()
            m.loss(batch).backward()
            opt.step()
        y = m.eval().sample(batch, k=4, steps=10)[..., 1].mean((1, 2))
        assert y[0] < -0.7 and y[-1] > 0.7, (cond, y[0].item(), y[-1].item())


def test_guidance():
    """Signed field, no-op in free space, and a straight plan through a wall gets pushed out of it."""
    from shape_agnostic.cspace import LocalMapConfig
    from shape_agnostic.guidance import CSpaceGuide, GuidanceConfig, signed_cspace
    mc = LocalMapConfig(x_range=[-2, 4], y_range=[-3, 3], res=0.1, n_theta=4, clip=1.0)
    cs = np.ones((4, 60, 60), np.float32)
    assert np.array_equal(signed_cspace(cs, 0.1), cs)
    # a long block beside the path (x 1..2.5, y >= -0.05): a straight plan at y = 0 clips its edge by 5 cm
    i, j = np.meshgrid(np.arange(60), np.arange(60), indexing="ij")
    x, y = -2 + (i + 0.5) * 0.1, -3 + (j + 0.5) * 0.1
    dx, dy = np.maximum(np.maximum(1.0 - x, x - 2.5), 0), np.maximum(-0.05 - y, 0)
    cs[:] = np.minimum(np.hypot(dx, dy), 1.0)
    cs[:, (dx == 0) & (dy == 0)] = 0.0
    sd = signed_cspace(cs, 0.1)
    assert sd.min() < -0.3 and (sd[cs > 0] == cs[cs > 0]).all()
    norm = StepNormalizer([0.1, 0.0, 0.0], [0.05, 0.05, 0.05])
    guide = CSpaceGuide(cs, mc, norm, GuidanceConfig(), "cpu")
    x = torch.zeros(1, 30, 3)                       # 30 steps of 0.1 m straight ahead along y = 0
    assert guide.clearance(x).min() <= 0
    for _ in range(6):
        x = guide(x)
    p = guide.poses(x)
    assert guide.clearance(x).min() > 0.05, guide.clearance(x).min()
    assert p[0, :, 1].min() < -0.1 and torch.diff(p[0, :, 0]).min() > 0     # moved aside, still driving forward
    far = torch.zeros(1, 30, 3)
    far[..., 1] = -3.0 / 0.05 / 30                  # a plan near y = -2.9 x step: clear of everything
    g2 = CSpaceGuide(np.ones((4, 60, 60), np.float32), mc, norm, GuidanceConfig(), "cpu")
    assert torch.equal(g2(far), far)


def test_token_centres():
    """A bump at a token's centre excites that token's cell most: the centres match the conv grid."""
    from shape_agnostic.model import CSpaceTokenEncoder
    enc = CSpaceTokenEncoder(8, (-2, 4), (-3, 3), 0.2, [4, 8], 16)
    for mod in enc.body.modules():                                       # plain averaging, so only geometry counts
        if isinstance(mod, torch.nn.Conv3d):
            torch.nn.init.constant_(mod.weight, 1.0)
            torch.nn.init.zeros_(mod.bias)
    body = torch.nn.Sequential(*[mod for mod in enc.body.modules() if type(mod).__name__ == "CircConv3d"])
    _, X, Y = enc.grid
    for k, i, j in ((0, 2, 3), (5, 4, 4)):
        x, y, th = enc.centres.view(*enc.grid, 3)[k, i, j].tolist()
        vol = torch.zeros(1, 3, 8, 30, 30)
        vol[0, :, round(th / (2 * np.pi / 8)), round((x + 2) / 0.2 - 0.5), round((y + 3) / 0.2 - 0.5)] = 1.0
        h = body(vol)[0].sum(0)
        w = h / h.sum()
        assert np.unravel_index(int(h.argmax()), h.shape) == (k, i, j)
        assert abs((w.sum((0, 2)) * torch.arange(X)).sum() - i) < 1e-3
        assert abs((w.sum((0, 1)) * torch.arange(Y)).sum() - j) < 1e-3


if __name__ == "__main__":
    import time
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t = time.time()
        fn()
        print(f"ok  {name}  ({time.time() - t:.1f}s)")
    print(f"all {len(tests)} tests passed")
