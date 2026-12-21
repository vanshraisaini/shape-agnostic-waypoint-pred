# shape_agnostic

Flow-matching waypoint policy (like `../flownav`) that works for **any robot footprint**. There is no
camera. A 2D lidar scan becomes a local costmap, and the costmap is combined with the robot's known
shape (Minkowski sum) into a **3D configuration space (x, y, θ)**. The policy is conditioned on a latent
`z` of that C-space and predicts the next keypoints as C-space points (x, y, yaw). In C-space the robot
is a single point, so the robot's shape reaches the policy only through the C-space map.

Two ways of feeding the C-space to the policy (`model.conditioning`), same decoder, data and training otherwise:

- **Option A** (`configs/option_a.yaml`): one global latent `z` from a CNN over the C-space. Drawn below.
- **Option B** (`configs/option_b.yaml`): no `z`. The CNN's feature grid (16 θ x 15 x 15) is kept as 3600 tokens,
  each tagged with its cell's (x, y, θ). After every U-Net level, each waypoint cross-attends to them, with its
  current noisy pose encoded the same way. Goal and velocity still enter through FiLM.

## Pipeline

```
lidar scan (720 beams) ─► local occupancy (robot frame, 12 x 12 m, 0.1 m) ─► distance field
                                                                                │
robot footprint ─► 16 rotated kernels ──── grayscale erosion (one per heading) ┘
                                                    │
                     C-space clearance (16 θ x 120 x 120)  + visible mask
                                                    │
                     3D CNN, circular in θ  ─► z (512) ┐
                     goal  ─► MLP          ─► 128      ┼─► c ─► 1D U-Net velocity field (FiLM) ─► 32 x (dx, dy, dyaw)
                     (v, ω) ─► MLP         ─►  64      ┘
```

- **C-space** (`shape_agnostic/cspace.py`):
  - The value at (θ_k, x, y) is the clearance (m) of the footprint placed at (x, y) with heading θ_k
    relative to the robot's current heading. It is ≤ 0 inside a C-obstacle and clipped at 1 m.
  - It is computed as `cv2.erode(distance_field, rotated_footprint_kernel)`, which equals the
    Minkowski sum of the obstacles with the reflected footprint, expressed as a distance.
  - Unknown space (occluded or out of range) counts as free in the clearance. A separate `visible`
    channel says what the lidar actually saw.
- **Model input** per (θ, x, y) cell: clearance / clip, collision flag, visible. `model.encoder: conv2d`
  stacks the θ bins as channels instead (about 3.5x faster to train).
- **Output:** 32 keypoints (3.2 s), as per-step (dx, dy, dyaw) standardised with train-set statistics,
  integrated back to (x, y, yaw) in the robot frame.
- **Training:** the footprint is never given as a parameter vector. It enters only through the
  C-space, which is built from the scan and the footprint inside the dataloader (about 2 ms per
  sample on the CPU).

## Data: many shapes, privileged SE(2) expert

Everything is 2D and pure numpy; Isaac Sim is not needed.

- **Worlds** (`configs/datagen.yaml: worlds`, one per episode):
  - `gates` (35%), defined here in `worlds.py`: walls across a corridor, each with 1–3 openings.
    One opening is just wide enough for this episode's robot; the others are random and often too
    narrow. A small robot takes the nearest gap and a big one has to find the one it fits through.
  - `street`, `warehouse`, `house`, `park`: the layouts from `../jackal-nav-sim`, imported read-only
    (only their numpy halves). `min_gap` is lowered to 0.6–0.8 m so clutter matters for big robots.
- **Shapes** (`shapes.py`, one per episode), each a union of convex polygons around the rotation
  centre:
  - `circle`
  - `rectangle`, with the rotation centre anywhere along its length
  - `l_shape`, an arm sticking out of one side (asymmetric, non-convex)
  - `t_shape`, a bar wider than the body at the front or back
  - `convex`, a random convex hull

  Length is 0.35–1.3 m, width 0.3–0.95 m, and the farthest point is at most 0.85 m from the rotation
  centre. If a shape has no path in its world (e.g. too wide for every door in the house), another
  shape is drawn, up to 3 times. Presets for evaluation: `jackal`, `small_disc`, `big_disc`,
  `long_cart`, `wide_bot`, `arm_left`, `plough`.
- **Lidar:** 360°, 720 beams, 12 m range, simulated by ray marching the ground-truth signed-distance
  field. The mount point is randomised along the robot's front half.
- **Expert** (`expert.py`):
  1. Builds the footprint's ground-truth C-space (0.1 m, 32 heading bins).
  2. Plans on an (x, y, θ) lattice: 16 forward directions plus turning in place. A state is free if the
     footprint keeps 0.1 m of clearance at that heading and at ±11°.
  3. Computes the cost-to-go once per episode by vectorised value iteration (about 0.5 s). Replans in
     recovery episodes are then a greedy descent.
  4. Smooths the path while keeping the footprint clear, adds a speed profile, and tracks it with
     jackal-nav-sim's pure-pursuit follower.

  Labels are the follower's noise-free rollouts (64 x [x, y, yaw], 0.1 s apart), as in jackal-nav-sim.
  30% of episodes are recovery episodes (command noise, turn kicks, off-course starts).
- **Storage:** only scans are stored (float16), about 0.7 GB for 1000 episodes. The C-space window,
  resolution and number of θ bins can be changed at training time without regenerating data.

## Commands

All commands run from this folder with `~/.venvs/erl/bin/python`.

```bash
# data (~7 min for 1000 episodes on 12 cores)
python -m shape_agnostic.datagen                                         # -> datasets/shapes_v1
python -m shape_agnostic.datagen --set datagen.episodes=20 --set datagen.name=small
python tools/plot_dataset.py datasets/shapes_v1 --episodes 0 1 2 --frames 100 5000   # -> datasets/shapes_v1/plots

# train (option A); ~430 samples/s with conv3d on the RTX 5060 laptop, ~1500 with conv2d
python -m shape_agnostic.train --config configs/option_a.yaml
python -m shape_agnostic.train --config configs/option_a.yaml --set model.encoder=conv2d --set train.out_dir=runs/option_a_2d
python -m shape_agnostic.train --resume runs/option_a/last.pt
python -m shape_agnostic.train --config configs/option_a.yaml --wandb
python -m shape_agnostic.train --config configs/option_b.yaml            # option B; ~170 samples/s, ~5.6 GB GPU memory

# closed loop in the 2D simulator (seeds 0.., never in the data; noisy lidar)
python -m shape_agnostic.closed_loop --checkpoint runs/option_a/best.pt --episodes 50
python -m shape_agnostic.closed_loop --checkpoint runs/option_a/best.pt --shapes jackal long_cart arm_left plough
python -m shape_agnostic.closed_loop --checkpoint runs/option_a/best.pt --worlds gates --plots 10
python -m shape_agnostic.closed_loop --policy expert --episodes 50       # privileged upper bound

# compare two policies, episode by episode (run closed_loop with the same episodes and options for both)
python tools/compare_runs.py outputs/<run_a> outputs/<run_b>

# fixed benchmark: 440 episodes (60 per world + 140 with the 7 preset robots), seeds 5000+
tools/benchmark.sh b_plain  --checkpoint runs/option_b/best_epoch34.pt
tools/benchmark.sh b_guided --checkpoint runs/option_b/best_epoch34.pt --guide
python tools/compare_runs.py outputs/bench_v1/b_plain outputs/bench_v1/b_guided

# tests (CPU, ~15 s)
CUDA_VISIBLE_DEVICES="" python tests/test_core.py
```

### Validation metrics (`runs/<name>/metrics.jsonl`, wandb `val/*`)

- ADE/FDE, minADE/minFDE over 8 samples, heading error, sample spread, and a constant-velocity
  baseline.
- `sample_collision`: the share of samples that put the footprint inside a C-obstacle of the frame's
  own local C-space.
- `expert_collision`: the same check for the labels. It should be 0 and confirms that the C-space and
  the data agree.
- ADE and `sample_collision` per shape family, under `val_ade/<family>` and
  `val_sample_collision/<family>`.

### Closed-loop metrics (`outputs/<name>/summary.json`)

- Success, collision-free success, collision, timeout and stuck rates, SPL against the expert's path,
  minimum footprint clearance, and policy latency.
- Reported overall, per shape family and per world.
- Episodes whose shape has no path in that world are skipped and counted as `infeasible`.

## Testing in jackal-nav-sim (Isaac Sim)

```bash
tools/jns_eval.sh --checkpoint runs/option_a/best_epoch14.pt --env house --episodes 20 --headless
tools/jns_eval.sh --checkpoint runs/option_a/best_epoch14.pt                 # GUI, street, 5 episodes
tools/jns_eval.sh --checkpoint ... --env warehouse --set scene.agent_mode=moving --headless
```

- **What runs:** jackal-nav-sim's own evaluation loop, robot, tracker and metrics, unchanged.
- **Results:** in `outputs/jns/<name>/`: `summary.json`, `episodes.csv`, camera/chase videos, trajectories.
- **Options:**
  - Every jackal-nav-sim option works: `--env street|warehouse|house|park`, `--episodes`, `--seed`,
    `--headless`, `--no-video`, `--name`, `--set`.
  - Our own: `--k`, `--select`, `--filter-collisions`, `--radius`, `--shape`, `--no-lidar-noise`.
- **Lidar:** jackal-nav-sim has none, so `shape_agnostic/jns_policy.py` ray-casts a scan against the 2D
  obstacle footprints. Beams, range and noise match the dataset. These are the same footprints
  jackal-nav-sim scores collisions on.
  - Standing people are part of the layout.
  - Moving people and carts (`scene.agent_mode=moving`) are added at their current positions at every call.
  - The 3D look of the scene (table tops, overhangs) does not affect the scan.
- **Robot:** a disc of jackal-nav-sim's `robot.radius` (0.30 m), the shape collisions are scored with.
  `--shape <preset>` changes only what the policy assumes; scoring stays a disc.
- **Why a launcher:** the evaluation loop does not give a policy the scene. `tools/jns_eval.py` hooks the
  environment's `sample_episode` and passes each layout to the policy. jackal-nav-sim's own
  `run_eval.sh` can't run this policy and says so.

## Layout

| File | What |
|---|---|
| `shapes.py` | footprint families, sampling, SDF, sample points, rotated kernels |
| `worlds.py` | jackal-nav-sim import bridge, world mixture, `GatesEnv` |
| `worldmap.py` | ground-truth SDF grid, footprint collision checks |
| `lidar.py` | 2D lidar simulation (ray marching), noise, scan → points |
| `cspace.py` | local C-space from a scan, global C-space for the expert, numpy/torch lookups |
| `expert.py` | SE(2) lattice expert: value iteration, smoothing, speed profile |
| `datagen.py` | episodes, recovery noise, labels, index (`all_samples.npz`, `shapes.json`, `meta.json`) |
| `data.py` | dataset (scan → C-space on the fly), augmentation, step normaliser |
| `model.py` | C-space encoders (conv3d / conv2d / tokens), 1D U-Net, cross-attention, flow-matching policy |
| `train.py`, `train_config.py`, `metrics.py`, `ema.py` | training |
| `inference.py` | deployment wrapper (any footprint, sample selection) |
| `closed_loop.py` | 2D closed-loop evaluation |
| `jns_policy.py`, `tools/jns_eval.{py,sh}` | jackal-nav-sim (Isaac Sim) evaluation: lidar from obstacle footprints, launcher |
| `guidance.py` | C-space guidance at sampling time (`--guide`) |
| `tools/compare_runs.py`, `tools/benchmark.sh` | paired comparison of two closed-loop runs; the fixed 440-episode benchmark |
| `plotting.py`, `tools/plot_dataset.py` | figures |

## Assumptions and limits (v1)

- **2D lidar sees every obstacle.** Every obstacle is treated as reaching the scan plane, and the
  robot's own body does not block beams.
- **Kinematics are fixed.** Every robot is differential drive with the same speed and acceleration
  limits. Only the shape changes.
- **The world is static.** The scenes contain no moving people.
- **The street's drivable edge acts as a wall.** In `street` the lidar sees the edge of the drivable
  area as a wall (the expert never leaves it either).
