"""Training configuration (dataclasses), saved inside every checkpoint so inference rebuilds the same
model and preprocessing. Lidar and local-map settings are read from the dataset unless overridden."""
from dataclasses import asdict, dataclass, field, fields

import yaml


@dataclass
class DataConfig:
    root: str = "datasets/shapes_v1"
    horizon: int = 32                       # keypoints predicted (0.1 s apart); multiple of 4
    local_map: dict = field(default_factory=dict)   # overrides of the dataset's local_map (window, res, n_theta, clip)
    goal_clip: float = 10.0                 # m; farther goals only give a direction
    vel_scale: list = field(default_factory=lambda: [1.5, 1.5])
    augment: bool = True                    # lidar range noise, dropout and occluded sectors
    sector_dropout: float = 0.2             # chance of blanking a random 5-30 deg sector of the scan
    num_workers: int = 10


@dataclass
class ModelConfig:
    conditioning: str = "global"            # "global": option A, one latent z for the whole C-space;
                                            # "cross_attention": option B, waypoints attend to C-space tokens
    # option B only (encoder, channels, head and z_dim are option A only)
    token_channels: list = field(default_factory=lambda: [16, 32, 128])   # each stage halves x and y, keeps theta
    attn_dim: int = 256
    attn_heads: int = 8
    encoder: str = "conv3d"                 # "conv3d": 3D CNN over (theta, x, y), circular in theta;
                                            # "conv2d": theta bins as channels of a 2D CNN
    channels: list = field(default_factory=lambda: [16, 32, 64, 128, 256])
    head: str = "flatten"                   # "flatten": 1x1 conv + flatten + linear (keeps where things are);
                                            # "avgpool": global average
    z_dim: int = 512                        # latent z of the C-space
    cond_dim: int = 512
    unet_dims: list = field(default_factory=lambda: [128, 256, 512])
    time_embed_dim: int = 128
    kernel_size: int = 5
    goal_dropout: float = 0.15              # share of samples with the goal replaced by a learned "no goal"


@dataclass
class TrainConfig:
    out_dir: str = "runs/option_a"
    epochs: int = 40
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    ema_decay: float = 0.999
    t_sampling: str = "uniform"             # "uniform" or "logit_normal"
    amp: bool = True                        # bfloat16 autocast on CUDA
    eval_every: int = 1
    eval_samples: int = 512
    eval_k: int = 8
    flow_steps: int = 10
    seed: int = 0
    max_steps: int = 0
    log_every: int = 50
    snapshot_minutes: float = 15.0          # EMA checkpoint to <out_dir>/snapshots every this many minutes (0 = off)
    wandb: bool = False
    wandb_project: str = "shape_agnostic"
    wandb_entity: str = ""
    wandb_name: str = ""
    wandb_mode: str = "online"
    wandb_tags: list = field(default_factory=list)
    wandb_plot_frames: int = 4


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    lidar: dict = field(default_factory=dict)       # filled from the dataset at training time
    local_map: dict = field(default_factory=dict)   # dataset's local_map + data.local_map overrides

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        out = cls()
        for name, sub in (("data", DataConfig), ("model", ModelConfig), ("train", TrainConfig)):
            vals = d.get(name, {}) or {}
            unknown = set(vals) - {f.name for f in fields(sub)}
            if unknown:
                raise ValueError(f"unknown {name} keys: {sorted(unknown)}")
            setattr(out, name, sub(**{**asdict(getattr(out, name)), **vals}))
        out.lidar = dict(d.get("lidar") or {})
        out.local_map = dict(d.get("local_map") or {})
        return out


def load_config(path=None, overrides=()):
    from .config import apply_overrides
    d = yaml.safe_load(open(path)) if path else {}
    d = apply_overrides(d or {}, overrides)
    cfg = Config.from_dict(d)
    if cfg.data.horizon % 4:
        raise ValueError("data.horizon must be a multiple of 4 (the U-Net downsamples twice)")
    return cfg
