"""Offline metrics: displacement errors, heading error, and how often samples enter the C-obstacles of
the frame's own local C-space (the footprint-aware collision rate)."""
import numpy as np
import torch

from .cspace import lookup_torch


def displacement_metrics(pred, gt, dt=0.1):
    """pred: (B, K, T, 3) samples, gt: (B, T, 3)."""
    pred, gt = torch.as_tensor(pred, dtype=torch.float32), torch.as_tensor(gt, dtype=torch.float32)
    err = torch.linalg.norm(pred[..., :2] - gt[:, None, :, :2], dim=-1)        # (B, K, T)
    ade, fde = err.mean(-1), err[..., -1]
    dyaw = torch.remainder(pred[..., 2] - gt[:, None, :, 2] + np.pi, 2 * np.pi) - np.pi
    T = gt.shape[1]
    end = pred[:, :, -1, :2]
    return {
        "ade": ade.mean().item(), "fde": fde.mean().item(),
        "min_ade": ade.min(1).values.mean().item(), "min_fde": fde.min(1).values.mean().item(),
        f"ade_{T // 2 * dt:.1f}s": err[..., :T // 2].mean().item(),
        "yaw_err_deg": float(np.rad2deg(dyaw.abs().mean().item())),
        "sample_spread": (end - end.mean(1, keepdim=True)).norm(dim=-1).mean().item(),
    }


def collision_metrics(cspace, pred, gt, map_cfg, eps=0.0):
    """Share of samples (and of expert labels) with any keypoint inside a C-obstacle of the frame's local
    C-space, i.e. the footprint would overlap a lidar return. cspace: (B, n_theta, nx, ny) on the same
    device; pred (B, K, T, 3), gt (B, T, 3)."""
    B, K, T, _ = pred.shape
    c_pred = lookup_torch(cspace, pred.to(cspace.device), map_cfg)              # (B, K, T)
    c_gt = lookup_torch(cspace, gt.to(cspace.device)[:, None], map_cfg)[:, 0]   # (B, T)
    return {
        "sample_collision": (c_pred.min(-1).values <= eps).float().mean().item(),
        "expert_collision": (c_gt.min(-1).values <= eps).float().mean().item(),
        "sample_min_clearance": c_pred.min(-1).values.clamp(max=map_cfg.clip).mean().item(),
    }


def constant_velocity(vel, T, dt=0.1):
    """vel: (B, 2) [v, w] -> (B, T, 3) unicycle rollout in the robot frame."""
    vel = np.asarray(vel, np.float64)
    out = np.zeros((len(vel), T, 3))
    x = np.zeros(len(vel))
    y = np.zeros(len(vel))
    th = np.zeros(len(vel))
    for k in range(T):
        th = th + vel[:, 1] * dt
        x = x + vel[:, 0] * np.cos(th) * dt
        y = y + vel[:, 0] * np.sin(th) * dt
        out[:, k] = np.stack([x, y, th], 1)
    return out.astype(np.float32)
