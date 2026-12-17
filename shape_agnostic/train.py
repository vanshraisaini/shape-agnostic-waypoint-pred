"""Train the policy: option A (global C-space latent z) or B (cross-attention to C-space tokens).

  python -m shape_agnostic.train --config configs/option_a.yaml
  python -m shape_agnostic.train --config configs/option_b.yaml
  python -m shape_agnostic.train --config configs/option_a.yaml --set train.epochs=2 --set train.out_dir=runs/try
  python -m shape_agnostic.train --resume runs/option_a/last.pt
  python -m shape_agnostic.train --config configs/option_a.yaml --wandb

Writes <out_dir>/{config.yaml, metrics.jsonl, last.pt, best.pt, snapshots/step_XXXXXXX.pt}. best.pt (chosen by
validation ADE) and the snapshots (every train.snapshot_minutes) hold the EMA weights, config and normalizer:
pass any of them to closed_loop.py / inference.py. last.pt is the full training state for --resume.

Validation metrics (also per robot-shape family): flow loss, ADE/FDE, minADE/minFDE, heading error,
sample spread, and the footprint-aware collision rate: share of samples that put the robot inside a
C-obstacle of the frame's own local C-space (`expert_collision` is the same for the labels; it should be
~0 and checks that the C-space and the data agree).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .config import resolve
from .cspace import LocalMapConfig, lookup_torch
from .data import ShapeNavDataset, dataset_maps, load_index
from .ema import EMA
from .metrics import constant_velocity, displacement_metrics
from .model import FlowPolicy
from .train_config import Config, load_config


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, sample_loader, normalizer, cfg, device, families=None, plot_idx=()):
    model.eval()
    amp = cfg.train.amp and device.type == "cuda"
    map_cfg = LocalMapConfig.from_dict(cfg.local_map)
    losses = []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            losses.append(model.loss(batch, cfg.train.t_sampling).item())
    gen = torch.Generator(device=device).manual_seed(0)
    preds, gts, vels, eps, cols = [], [], [], [], {"sample": [], "expert": []}
    plot = []
    seen = 0
    plot_idx = set(int(i) for i in plot_idx)
    for batch in sample_loader:
        n = len(batch["traj"])
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            s = model.sample(batch, k=cfg.train.eval_k, steps=cfg.train.flow_steps, generator=gen)
        pred = normalizer.denormalize(s.float())
        c_pred = lookup_torch(batch["cspace"], pred, map_cfg).min(-1).values          # (B, K)
        c_gt = lookup_torch(batch["cspace"], batch["traj"][:, None], map_cfg)[:, 0].min(-1).values
        cols["sample"].append((c_pred <= 0).float().mean(1).cpu())
        cols["expert"].append((c_gt <= 0).float().cpu())
        for j in range(n):
            if seen + j in plot_idx:
                plot.append((batch["cspace"][j].float().cpu().numpy(), batch["visible"][j].cpu().numpy(),
                             int(batch["episode"][j]), pred[j].cpu().numpy(), batch["traj"][j].cpu().numpy()))
        preds.append(pred.cpu())
        gts.append(batch["traj"].cpu())
        vels.append(batch["vel_raw"].cpu())
        eps.append(batch["episode"].cpu())
        seen += n
    out = {"val_loss": float(np.mean(losses))}
    pred, gt = torch.cat(preds), torch.cat(gts)
    out.update({f"val_{k}": v for k, v in displacement_metrics(pred, gt).items()})
    sc, ec = torch.cat(cols["sample"]), torch.cat(cols["expert"])
    out["val_sample_collision"] = sc.mean().item()
    out["val_expert_collision"] = ec.mean().item()
    cv = constant_velocity(torch.cat(vels).numpy(), gt.shape[1])
    out["val_ade_constant_velocity"] = displacement_metrics(torch.from_numpy(cv)[:, None], gt)["ade"]
    if families is not None:
        fam = families[torch.cat(eps).numpy()]
        for f in np.unique(fam):
            m = torch.from_numpy(fam == f)
            out[f"val_ade/{f}"] = displacement_metrics(pred[m], gt[m])["ade"]
            out[f"val_sample_collision/{f}"] = sc[m].mean().item()
    return out, plot


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def save_checkpoint(path, model, ema, opt, sched, cfg, normalizer, epoch, step, metrics, full=True, wandb_id=None):
    ck = {"ema": ema.state_dict(), "config": cfg.to_dict(), "normalizer": normalizer.state(),
          "epoch": epoch, "step": step, "metrics": metrics}
    if full:
        ck.update(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), wandb_id=wandb_id)
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


class WandbLogger:
    def __init__(self, cfg, out, resume_id=None, extra_config=None):
        self.run = None
        t = cfg.train
        if not t.wandb:
            return
        import wandb
        self.wandb = wandb
        self.run = wandb.init(project=t.wandb_project, entity=t.wandb_entity or None,
                              name=t.wandb_name or Path(t.out_dir).name, mode=t.wandb_mode,
                              tags=list(t.wandb_tags) or None, dir=str(out),
                              config={**cfg.to_dict(), **(extra_config or {})},
                              id=resume_id, resume="allow" if resume_id else None)
        for k in ("train/*", "val/*", "best/*"):
            wandb.define_metric(k, step_metric="step")
        print(f"[train] wandb run: {self.run.name} ({self.run.url or 'offline'})")

    @property
    def id(self):
        return self.run.id if self.run else None

    def log(self, data, step):
        if self.run:
            self.run.log({**data, "step": step}, step=step)

    def log_figure(self, key, fig, step):
        import matplotlib.pyplot as plt
        if self.run:
            self.run.log({key: self.wandb.Image(fig), "step": step}, step=step)
        plt.close(fig)

    def summary(self, **kw):
        if self.run:
            self.run.summary.update(kw)

    def finish(self):
        if self.run:
            self.run.finish()


def plot_samples(plot, shapes, cfg):
    from .plotting import frame_figure
    from .shapes import Footprint
    map_cfg = LocalMapConfig.from_dict(cfg.local_map)
    figs = []
    for cs, vis, e, pred, gt in plot:
        fp = Footprint.from_dict(shapes[e])
        figs.append(frame_figure(cs, vis, fp, map_cfg, label=gt, samples=pred, title=f"{fp.family}",
                                 thetas=(0, cs.shape[0] // 4)))
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "optimizer" not in ckpt:
            raise SystemExit(f"{args.resume} has no optimizer state; resume from last.pt")
        cfg = Config.from_dict(ckpt["config"])
    else:
        cfg = load_config(args.config, args.set)
    if args.wandb:
        cfg.train.wandb = True
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    root = resolve(cfg.data.root)
    cfg.data.root = str(root)
    out = resolve(cfg.train.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    index = load_index(root)
    if not ckpt:
        dataset_maps(cfg, index["meta"])
    yaml.safe_dump(cfg.to_dict(), open(out / "config.yaml", "w"), sort_keys=False)
    from .data import StepNormalizer
    normalizer = StepNormalizer(**ckpt["normalizer"]) if ckpt else None
    train_ds = ShapeNavDataset(cfg, "train", normalizer, index=index)
    normalizer = train_ds.normalizer
    try:
        val_ds = ShapeNavDataset(cfg, "validation", normalizer, index=index, augment=False)
    except ValueError:
        val_ds = None
        print("[train] WARNING: no validation frames; evaluation and best.pt are skipped")
    n_eps = len(np.unique(train_ds.episode_ids))
    print(f"[train] {len(train_ds)} train frames ({n_eps} episodes), {len(val_ds) if val_ds else 0} validation frames")
    print(f"[train] local map {cfg.local_map}")
    print(f"[train] step normalizer mean {normalizer.mean.round(4).tolist()} std {normalizer.std.round(4).tolist()}")

    kw = dict(num_workers=cfg.data.num_workers, pin_memory=device.type == "cuda",
              persistent_workers=cfg.data.num_workers > 0)
    train_dl = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True, **kw)
    if len(train_dl) == 0:
        raise SystemExit(f"train split has {len(train_ds)} frames, fewer than one batch")
    val_dl = sample_dl = None
    plot_idx = []
    if val_ds is not None:
        val_dl = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, **kw)
        n_sub = min(cfg.train.eval_samples, len(val_ds))
        pick = np.sort(np.random.default_rng(0).choice(len(val_ds), n_sub, replace=False))
        sample_dl = DataLoader(Subset(val_ds, pick.tolist()), batch_size=cfg.train.batch_size, shuffle=False, **kw)
        if cfg.train.wandb and cfg.train.wandb_plot_frames > 0:
            plot_idx = np.linspace(0, n_sub - 1, min(cfg.train.wandb_plot_frames, n_sub)).astype(int).tolist()

    model = FlowPolicy(cfg).to(device)
    model.set_normalizer(normalizer)
    n_params = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.cspace_enc.parameters())
    print(f"[train] parameters: {n_params / 1e6:.1f}M (C-space encoder {n_enc / 1e6:.1f}M)")
    ema = EMA(model, cfg.train.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    total = cfg.train.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, cfg.train.warmup_steps, total))
    start_epoch, step, best = 0, 0, float("inf")
    if ckpt:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        best = ckpt["metrics"].get("best_val_ade", best)
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}")

    logger = WandbLogger(cfg, out, resume_id=ckpt.get("wandb_id") if ckpt else None, extra_config={
        "dataset": index["meta"], "train_frames": len(train_ds), "train_episodes": n_eps,
        "parameters": n_params, "normalizer": normalizer.state()})
    families = index["episode_family"]

    amp = cfg.train.amp and device.type == "cuda"
    log = open(out / "metrics.jsonl", "a")
    snap_dir = out / "snapshots"
    t_snap = time.time()
    try:
        for epoch in range(start_epoch, cfg.train.epochs):
            model.train()
            t0, losses = time.time(), []
            t_log, n_log = time.time(), 0
            for batch in train_dl:
                batch = to_device(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    loss = model.loss(batch, cfg.train.t_sampling)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update(model)
                losses.append(loss.item())
                step += 1
                n_log += len(batch["traj"])
                if step % cfg.train.log_every == 0:
                    rate = n_log / max(time.time() - t_log, 1e-6)
                    avg = float(np.mean(losses[-cfg.train.log_every:]))
                    print(f"[train] epoch {epoch} step {step} loss {avg:.4f} lr {sched.get_last_lr()[0]:.2e} "
                          f"{rate:.0f} samples/s", flush=True)
                    logger.log({"train/loss": avg, "train/lr": sched.get_last_lr()[0], "train/grad_norm": float(grad_norm),
                                "train/samples_per_s": rate, "train/epoch": epoch}, step)
                    t_log, n_log = time.time(), 0
                if cfg.train.snapshot_minutes > 0 and time.time() - t_snap >= 60 * cfg.train.snapshot_minutes:
                    # timed snapshot of the EMA weights (same format as best.pt), kept for testing the policy
                    snap_dir.mkdir(exist_ok=True)
                    p = snap_dir / f"step_{step:07d}.pt"
                    save_checkpoint(p, model, ema, opt, sched, cfg, normalizer, epoch, step,
                                    {"step": step, "epoch": epoch, "train_loss": float(np.mean(losses[-200:]))}, full=False)
                    print(f"[train] snapshot {p}", flush=True)
                    t_snap = time.time()
                if cfg.train.max_steps and step >= cfg.train.max_steps:
                    break
            rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)), "epoch_s": round(time.time() - t0, 1)}
            evaluated = val_ds is not None and ((epoch + 1) % cfg.train.eval_every == 0 or epoch == cfg.train.epochs - 1)
            if evaluated:
                metrics, plot = evaluate(ema.model, val_dl, sample_dl, normalizer, cfg, device, families, plot_idx)
                rec.update(metrics)
                if rec["val_ade"] < best:
                    best = rec["val_ade"]
                    save_checkpoint(out / "best.pt", model, ema, opt, sched, cfg, normalizer, epoch, step,
                                    {**rec, "best_val_ade": best}, full=False)
                for k, fig in enumerate(plot_samples(plot, index["shapes"], cfg) if plot else []):
                    logger.log_figure(f"val/sample_{k}", fig, step)
            rec["best_val_ade"] = best
            save_checkpoint(out / "last.pt", model, ema, opt, sched, cfg, normalizer, epoch, step, rec, wandb_id=logger.id)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("[train] " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()),
                  flush=True)
            ep_log = {"train/epoch_loss": rec["train_loss"], "train/epoch_seconds": rec["epoch_s"], "train/epoch": epoch}
            if evaluated:
                ep_log.update({f"val/{k[4:]}": v for k, v in rec.items() if k.startswith("val_")})
                ep_log["best/val_ade"] = best
            logger.log(ep_log, step)
            logger.summary(best_val_ade=best, last_epoch=epoch)
            if cfg.train.max_steps and step >= cfg.train.max_steps:
                break
    finally:
        log.close()
        logger.finish()


if __name__ == "__main__":
    main()
