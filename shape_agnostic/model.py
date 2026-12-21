"""Flow-matching policy conditioned on the robot's C-space. model.conditioning picks how the map gets in.

Option A, "global": one latent z for the whole map.

  C-space (n_theta x nx x ny) -> 3D CNN, circular in theta -> flatten head -> z (512) ┐
  Goal -> MLP (or learned "no goal")                                     -> 128        ┼-> MLP -> c
  Vel  -> MLP                                                            ->  64        ┘
  Velocity field v(x_t, t, c): 1D temporal U-Net, FiLM-conditioned on [c, embed(t)]
  Output: H x (dx, dy, dyaw) normalised per-step increments -> keypoints (x, y, yaw) in the robot frame.

Option B, "cross_attention": no z. The map stays a grid of tokens that every waypoint looks up.

  C-space -> 3D CNN, x and y strided, all theta bins kept -> one token per (theta, x, y) cell,
             token = Linear(features) + PoseEncoding(cell centre)
  Goal, Vel -> MLP -> c (FiLM, as in A)
  Velocity field: the same U-Net, with a cross-attention layer after each level. Query = waypoint features
  + PoseEncoding(the waypoint's current noisy pose, from integrating x_t); keys and values = map tokens.

The C-space input has 3 channels per (theta, x, y) cell: clearance / clip, collision (clearance <= 0)
and the lidar's visible mask (the same for every theta).

Flow matching with a linear path: x_t = (1 - t) x0 + t x1, x0 ~ N(0, I), target velocity x1 - x0;
sampling integrates dx/dt = v from t = 0 to 1 with Euler steps.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(min(8, c // 4) or 1, c)


# ----------------------------------------------------------------------------- C-space encoders
class CircConv3d(nn.Module):
    """Conv3d over (theta, x, y): circular padding in theta (headings wrap), zeros in x and y."""

    def __init__(self, i, o, k=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        self.pt = k[0] // 2
        self.conv = nn.Conv3d(i, o, k, stride, padding=(0, k[1] // 2, k[2] // 2))

    def forward(self, x):
        if self.pt:
            x = torch.cat([x[:, :, -self.pt:], x, x[:, :, :self.pt]], dim=2)
        return self.conv(x)


class ResBlock3d(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.n1 = CircConv3d(i, o, (3, 3, 3), stride), _gn(o)
        self.c2, self.n2 = CircConv3d(o, o, (3, 3, 3)), _gn(o)
        self.skip = nn.Sequential(nn.Conv3d(i, o, 1, stride), _gn(o)) if (i != o or stride != (1, 1, 1)) else nn.Identity()

    def forward(self, x):
        h = F.mish(self.n1(self.c1(x)))
        return F.mish(self.n2(self.c2(h)) + self.skip(x))


class ResBlock2d(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(i, o, 3, stride, 1), _gn(o)
        self.c2, self.n2 = nn.Conv2d(o, o, 3, 1, 1), _gn(o)
        self.skip = nn.Sequential(nn.Conv2d(i, o, 1, stride), _gn(o)) if (i != o or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.mish(self.n1(self.c1(x)))
        return F.mish(self.n2(self.c2(h)) + self.skip(x))


def cspace_input(cspace, visible, clip):
    """(B, n_theta, nx, ny) clearance (m) + (B, nx, ny) visible -> (B, 3, n_theta, nx, ny)."""
    c = cspace.float()
    vis = visible.float()[:, None].expand_as(c)
    return torch.stack([c / clip, (c <= 0).float(), vis], dim=1)


class CSpaceEncoder3D(nn.Module):
    def __init__(self, n_theta, nx, ny, channels, z_dim, head="flatten"):
        super().__init__()
        c0 = channels[0]
        layers = [CircConv3d(3, c0, (3, 5, 5), (1, 2, 2)), _gn(c0), nn.Mish()]
        prev, t = c0, n_theta
        for c in channels[1:]:
            st = 2 if t > 1 else 1
            layers.append(ResBlock3d(prev, c, (st, 2, 2)))
            prev, t = c, (t + st - 1) // st
        self.body = nn.Sequential(*layers)
        self.head = _Head(prev, z_dim, head, lambda: self.body(torch.zeros(1, 3, n_theta, nx, ny)))

    def forward(self, x):                        # x: (B, 3, n_theta, nx, ny)
        return self.head(self.body(x))


class CSpaceEncoder2D(nn.Module):
    """Theta bins as channels: (B, 2 n_theta + 1, nx, ny)."""

    def __init__(self, n_theta, nx, ny, channels, z_dim, head="flatten"):
        super().__init__()
        c0 = channels[0] * 2
        layers = [nn.Conv2d(2 * n_theta + 1, c0, 5, 2, 2), _gn(c0), nn.Mish()]
        prev = c0
        for c in channels[1:]:
            layers.append(ResBlock2d(prev, 2 * c, 2))
            prev = 2 * c
        self.body = nn.Sequential(*layers)
        self.head = _Head(prev, z_dim, head, lambda: self.body(torch.zeros(1, 2 * n_theta + 1, nx, ny)))

    def forward(self, x):                        # x: (B, 3, n_theta, nx, ny)
        c, col, vis = x[:, 0], x[:, 1], x[:, 2, :1]
        return self.head(self.body(torch.cat([c, col, vis], dim=1)))


class _Head(nn.Module):
    """flatten: 1x1 conv to 64 channels, flatten, linear (z knows *where* features are);
    avgpool: global average, linear."""

    def __init__(self, c, z_dim, kind, probe):
        super().__init__()
        self.kind = kind
        if kind == "flatten":
            with torch.no_grad():
                shape = probe().shape                 # (1, c, ...)
            conv = nn.Conv3d if len(shape) == 5 else nn.Conv2d
            self.reduce = nn.Sequential(conv(c, 64, 1), _gn(64), nn.Mish())
            n = 64 * math.prod(shape[2:])
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, z_dim), nn.Mish(), nn.Linear(z_dim, z_dim))
        elif kind == "avgpool":
            self.reduce = nn.Identity()
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c, z_dim), nn.Mish(), nn.Linear(z_dim, z_dim))
        else:
            raise ValueError(f"unknown head {kind!r}")

    def forward(self, h):
        h = self.reduce(h)
        if self.kind == "avgpool":
            h = h.mean(dim=tuple(range(2, h.dim())))
        return self.fc(h)


class CSpaceTokenEncoder(nn.Module):
    """Option B: (B, 3, n_theta, nx, ny) -> tokens (B, n_theta * X * Y, d), one per cell of the feature grid.
    Only x and y are downsampled (by 2 per stage), so every heading bin keeps its own tokens."""

    def __init__(self, n_theta, x_range, y_range, res, channels, d):
        super().__init__()
        nx = int(round((x_range[1] - x_range[0]) / res))
        ny = int(round((y_range[1] - y_range[0]) / res))
        c0 = channels[0]
        layers = [CircConv3d(3, c0, (3, 5, 5), (1, 2, 2)), _gn(c0), nn.Mish()]
        prev = c0
        for c in channels[1:]:
            layers.append(ResBlock3d(prev, c, (1, 2, 2)))
            prev = c
        self.body = nn.Sequential(*layers)
        self.proj = nn.Linear(prev, d)
        # Output i of the padded stride-2 stages is centred on input cell i * stride.
        stride = 2 ** len(channels)
        xs = x_range[0] + (torch.arange(0, nx, stride) + 0.5) * res
        ys = y_range[0] + (torch.arange(0, ny, stride) + 0.5) * res
        th = torch.arange(n_theta) * 2 * math.pi / n_theta
        t, x, y = torch.meshgrid(th, xs, ys, indexing="ij")
        self.grid = t.shape
        self.register_buffer("centres", torch.stack([x, y, t], -1).reshape(-1, 3).float(), persistent=False)

    def forward(self, x):
        h = self.body(x)
        assert h.shape[2:] == self.grid, (h.shape, self.grid)
        return self.proj(h.flatten(2).transpose(1, 2))


class PoseEncoding(nn.Module):
    """(x, y, theta) in the robot frame -> d. The same module encodes map cells and waypoints, so a
    waypoint and the cell it lies in get similar codes."""

    def __init__(self, d, wavelengths=(32.0, 16.0, 8.0, 4.0, 2.0, 1.0), heading_harmonics=(1, 2, 4)):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / torch.tensor(wavelengths), persistent=False)
        self.register_buffer("h", torch.tensor(heading_harmonics, dtype=torch.float32), persistent=False)
        self.mlp = mlp(4 * len(wavelengths) + 2 * len(heading_harmonics), d, d)

    def forward(self, pose):
        a = torch.cat([(pose[..., :2, None] * self.w).flatten(-2), pose[..., 2:] * self.h], dim=-1)
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=-1))


class MapCrossAttention(nn.Module):
    """Waypoint features (B * k, C, T) read the map tokens (B, N, d). The k samples of one scene share its
    tokens. The output layers start at zero, so training starts from the plain U-Net."""

    def __init__(self, c, d, heads):
        super().__init__()
        self.heads = heads
        self.nq, self.nf = nn.LayerNorm(c), nn.LayerNorm(c)
        self.q, self.kv = nn.Linear(c, d), nn.Linear(d, 2 * d)
        self.pos = nn.Linear(d, d)
        self.out = nn.Linear(d, c)
        self.ff = mlp(c, 2 * c, c)
        for m in (self.out, self.ff[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, h, pos, tokens):
        """pos: (B * k, T, d) encodings of the waypoint poses."""
        h = h.transpose(1, 2)
        B, (n, T, _) = tokens.shape[0], h.shape
        q = (self.q(self.nq(h)) + self.pos(pos)).reshape(B, n // B * T, -1)
        k, v = self.kv(tokens).chunk(2, dim=-1)
        a = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v))
        h = h + self.out(a.transpose(1, 2).flatten(2).reshape(n, T, -1))
        return (h + self.ff(self.nf(h))).transpose(1, 2)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.Mish(), nn.Linear(h, o))


# ----------------------------------------------------------------------------- 1D conditional U-Net
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        arg = (t * 1000.0)[:, None] * freq[None]
        return torch.cat([arg.sin(), arg.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, i, o, k, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(groups, o), nn.Mish())

    def forward(self, x):
        return self.block(x)


class CondResBlock1D(nn.Module):
    def __init__(self, i, o, cond_dim, k):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(i, o, k), Conv1dBlock(o, o, k)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * o))
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.b2(h * (1 + scale) + bias)
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, in_dim, cond_dim, dims=(128, 256, 512), time_dim=128, k=5, attn_dim=0, heads=8):
        """attn_dim > 0 adds a MapCrossAttention after every level (option B)."""
        super().__init__()
        self.time = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, 4 * time_dim), nn.Mish(),
                                  nn.Linear(4 * time_dim, time_dim))
        cd = cond_dim + time_dim
        chans = [in_dim, *dims]
        self.down = nn.ModuleList()
        for n, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
            last = n == len(dims) - 1
            self.down.append(nn.ModuleList([CondResBlock1D(a, b, cd, k), CondResBlock1D(b, b, cd, k),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        self.mid = nn.ModuleList([CondResBlock1D(dims[-1], dims[-1], cd, k), CondResBlock1D(dims[-1], dims[-1], cd, k)])
        self.up = nn.ModuleList()
        rev = list(dims[::-1])
        for a, b in zip(rev[:-1], rev[1:]):
            self.up.append(nn.ModuleList([CondResBlock1D(2 * a, b, cd, k), CondResBlock1D(b, b, cd, k),
                                          nn.ConvTranspose1d(b, b, 4, 2, 1)]))
        self.final = nn.Sequential(Conv1dBlock(dims[0], dims[0], k), nn.Conv1d(dims[0], in_dim, 1))
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)
        self.attn = None
        if attn_dim:
            levels = [*dims, dims[-1], *rev[1:]]                  # down levels, middle, up levels
            self.attn = nn.ModuleList([MapCrossAttention(c, attn_dim, heads) for c in levels])

    def forward(self, x, t, cond, pos=None, tokens=None):
        """x: (B, T, C), t: (B,), cond: (B, cond_dim) -> (B, T, C).
        Option B also takes pos (B, T, d), the waypoints' pose encodings, and tokens, the map."""
        attn = iter(self.attn or ())

        def look(h):
            """Each level has every s-th waypoint, so it uses their poses."""
            if self.attn is None:
                return h
            return next(attn)(h, pos[:, ::x.shape[1] // h.shape[-1]], tokens)

        g = torch.cat([cond, self.time(t)], dim=-1)
        h = x.transpose(1, 2)
        skips = []
        for r1, r2, down in self.down:
            h = look(r2(r1(h, g), g))
            skips.append(h)
            h = down(h)
        for r in self.mid:
            h = r(h, g)
        h = look(h)
        for r1, r2, up in self.up:
            h = torch.cat([h, skips.pop()], dim=1)
            h = up(look(r2(r1(h, g), g)))
        return self.final(h).transpose(1, 2)


# ----------------------------------------------------------------------------- policy
class FlowPolicy(nn.Module):
    OUT_DIM = 3                                   # dx, dy, dyaw per step

    def __init__(self, cfg):
        """cfg: train_config.Config with cfg.local_map filled in."""
        super().__init__()
        m, lm = cfg.model, cfg.local_map
        self.mcfg, self.dcfg = m, cfg.data
        self.clip = float(lm["clip"])
        nx = int(round((lm["x_range"][1] - lm["x_range"][0]) / lm["res"]))
        ny = int(round((lm["y_range"][1] - lm["y_range"][0]) / lm["res"]))
        self.cross = m.conditioning == "cross_attention"
        if self.cross:
            self.cspace_enc = CSpaceTokenEncoder(int(lm["n_theta"]), lm["x_range"], lm["y_range"], lm["res"],
                                                 list(m.token_channels), m.attn_dim)
            self.pose_enc = PoseEncoding(m.attn_dim)
            self.token_norm = nn.LayerNorm(m.attn_dim)
            # Step normaliser, needed to turn x_t into poses. Saved with the weights; see set_normalizer.
            self.register_buffer("step_mean", torch.full((self.OUT_DIM,), float("nan")))
            self.register_buffer("step_std", torch.full((self.OUT_DIM,), float("nan")))
        elif m.conditioning == "global":
            enc = {"conv3d": CSpaceEncoder3D, "conv2d": CSpaceEncoder2D}.get(m.encoder)
            if enc is None:
                raise ValueError(f"unknown encoder {m.encoder!r}")
            self.cspace_enc = enc(int(lm["n_theta"]), nx, ny, list(m.channels), m.z_dim, m.head)
        else:
            raise ValueError(f"unknown conditioning {m.conditioning!r}")
        self.goal_mlp = mlp(3, 128, 128)
        self.no_goal = nn.Parameter(torch.zeros(128))
        self.vel_mlp = mlp(2, 64, 64)
        self.fuse = mlp((0 if self.cross else m.z_dim) + 128 + 64, m.cond_dim, m.cond_dim)
        self.net = ConditionalUnet1D(self.OUT_DIM, m.cond_dim, tuple(m.unet_dims), m.time_embed_dim, m.kernel_size,
                                     attn_dim=m.attn_dim if self.cross else 0, heads=m.attn_heads)

    def set_normalizer(self, normalizer):
        """Call before training. Does nothing for option A, which never needs poses."""
        if self.cross:
            self.step_mean.copy_(torch.as_tensor(normalizer.mean))
            self.step_std.copy_(torch.as_tensor(normalizer.std))

    def encode(self, batch, goal_mask=None):
        """-> conditioning vector (B, cond_dim), map tokens (B, N, d) or None for option A."""
        z = self.cspace_enc(cspace_input(batch["cspace"], batch["visible"], self.clip))
        g = self.goal_mlp(batch["goal"])
        if goal_mask is not None:
            g = torch.where(goal_mask[:, None], g, self.no_goal.expand_as(g))
        v = self.vel_mlp(batch["vel"])
        if self.cross:
            tokens = self.token_norm(z + self.pose_enc(self.cspace_enc.centres))
            return self.fuse(torch.cat([g, v], dim=-1)), tokens
        return self.fuse(torch.cat([z, g, v], dim=-1)), None

    def velocity(self, x, t, c, tokens):
        """Flow velocity at x (B * k, T, 3)."""
        if not self.cross:
            return self.net(x, t, c)
        poses = torch.cumsum(x.float() * self.step_std + self.step_mean, dim=1)
        return self.net(x, t, c, self.pose_enc(poses), tokens)

    def sample_t(self, n, device, mode):
        if mode == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=device))
        return torch.rand(n, device=device)

    def loss(self, batch, t_sampling="uniform"):
        x1 = batch["steps"]
        B = x1.shape[0]
        mask = None
        if self.training and self.mcfg.goal_dropout > 0:
            mask = torch.rand(B, device=x1.device) >= self.mcfg.goal_dropout
        c, tokens = self.encode(batch, mask)
        x0 = torch.randn_like(x1)
        t = self.sample_t(B, x1.device, t_sampling)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        pred = self.velocity(xt, t, c, tokens)
        return F.mse_loss(pred.float(), (x1 - x0).float())

    @torch.no_grad()
    def sample(self, batch, k=8, steps=10, use_goal=True, generator=None, guide=None, guide_start=0.5):
        """Normalised steps (B, k, T, 3). guide: optional callable on predicted final samples (B * k, T, 3) ->
        corrected ones (guidance.CSpaceGuide), applied at the steps with t >= guide_start and to the result."""
        B = batch["goal"].shape[0]
        mask = None if use_goal else torch.zeros(B, dtype=torch.bool, device=batch["goal"].device)
        c, tokens = self.encode(batch, mask)
        c = c.repeat_interleave(k, dim=0)
        T = self.dcfg.horizon
        x = torch.randn(B * k, T, self.OUT_DIM, device=c.device, generator=generator)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B * k,), i * dt, device=c.device)
            v = self.velocity(x, t, c, tokens).float()
            if guide is not None and i * dt >= guide_start:
                x1 = x + (1 - i * dt) * v                  # where this sample is heading
                x = x + (guide(x1) - x1)
            x = x + dt * v
        if guide is not None:
            x = guide(x)
        return x.view(B, k, T, self.OUT_DIM)
