# Scene_Flow_Estimation

CS5330 — Computer Vision project. Scene flow estimation on
[Deform360](https://arxiv.org/pdf/2607.05390): 186 deformable objects recorded in a
36-camera dome while grippers squeeze, fold and drag them. Its processed release gives
*tracked* particle clouds, so consecutive frames provide exact per-point flow.

## Download the data

`download_deform360.py` pulls selected parts of `brownu/deform360_processed` (3.8 TB in
full). Point clouds alone are 79 GB:

```bash
python download_deform360.py --all-classes --kinds pcd_tar --extract --delete-tars
```

`metadata.json` + `split.json` ride along automatically (`--no-sidecars` opts out).
Other useful selections:

```bash
python download_deform360.py --list                     # what classes exist
python download_deform360.py --preset animals --dry-run  # size a subset first
python download_deform360.py --all-classes --kinds sidecar --workers 2
```

Kinds: `pcd_tar` (point clouds), `sidecar` (the two json files), `meta`, `robot`,
`video`, `cameras` (1.5 TB), `splatfacto` (2.2 TB). Use `--workers 2` for small files —
HuggingFace returns 429 on many-small-file pulls at the default 8.

## Run the dataloader

```bash
export DEFORM360_ROOT=/path/to/deform360_processed/processed   # or edit DEFAULT_ROOT
python dataloader.py                   # split table + seeded smoke test
python dataloader.py --write-split-files   # refresh splits/{train,val,test}.json
```

```python
from dataloader import make_dataloader, set_seed

set_seed(0)
train = make_dataloader("train", batch_size=16, num_points=2048, frame_gap=5, seed=0)
for epoch in range(epochs):
    train.dataset.set_epoch(epoch)          # new augmentation, still reproducible
    for b in train:
        b["pc1"], b["pc2"], b["flow"]       # (B, N, 3) float32, metres
```

A batch holds `pc1`, `pc2`, `flow` (all `(B,N,3)`, metres), plus `cls`, `episode`,
`frame`. Flow is exact, not a pseudo-label: particles are tracked, so
`pts[t+1] == pts[t] + vels[t]/30`. The two clouds are subsampled with independent index
sets so the network cannot read correspondence off the row order.

Useful knobs: `frame_gap` (1 → 0.9 mm median motion, 5 → 3.9 mm; 5 is the sane default),
`num_points`, `window` (`"interaction"` or `"full"`), `stride`, `protocol`, `augment`.

## Splits

Frozen in `CLASS_SPLIT` in `dataloader.py` — **class-disjoint**, so test objects are
never seen in training, and stratified so every material family appears in all three
splits. Mirrored as `splits/{train,val,test}.json` (derived; the constant is the source
of truth).

| split | classes | episodes | frames | share |
|-------|--------:|---------:|-------:|------:|
| train | 149 | 1298 | 181,741 | 77.7% |
| val   |   9 |   89 |  16,005 |  6.8% |
| test  |  27 |  240 |  36,123 | 15.4% |

185 classes, not 186: every episode of `146-frog` falls under the 512-point floor.
`protocol="temporal"` switches to the dataset's own per-episode split instead (all
objects seen, last ~20% of each interaction held out).

Regenerating the split changes what "test" means and invalidates earlier numbers, so
`--build-splits` only writes a *proposal* to `splits/deform360_classes.json`; adopting
it means pasting into the constant.

## Run the method

`joint_nsfp.py` is the entry point. It is **test-time optimization, not training**:
for every pair of clouds a fresh `Neural_Prior` (and optionally a `StiffnessMLP`) is
created, fitted for a few thousand Adam steps against Chamfer + cycle consistency, and
thrown away. Nothing is learned across pairs, there is no checkpoint and no epoch loop.
The ground-truth flow is used for scoring only — `solve_batch` reads `pc1`/`pc2` and
never `flow`.

```bash
python joint_nsfp.py --root $DEFORM360_ROOT --batch-size 2     # one batch, both arms
bash run_tto.sh                                                # sbatch wrapper
```

Needs `pytorch3d` (`nsfp/loss.py` imports `knn_points`). `--scale` rescales the clouds
(default 100, metres → centimetres) and `min_delta`, `dist_thd` and the metric
thresholds do **not** follow it — see the `dist_thd` docstring in `nsfp/loss.py`.

## Train the PTv3 model

`train.py` trains the two-model network in `stiffflow_split.py` (a motion model and a
stiffness model on Point Transformer V3 backbones) on the train split, supervised by
the tracked ground-truth flow, and keeps the checkpoint with the best validation error.
Unlike `joint_nsfp.py`, this is real training: compare it against other trained scene
flow methods, not only NSFP.

    python train.py --out ckpt/run                          # full model
    python train.py --no_stiffness --out ckpt/motion_only   # ablation: separate run
    python train.py --no_ptv3 --epochs 1 --steps_per_epoch 20   # dry run, no Pointcept

Needs Pointcept for PTv3 (set `POINTCEPT_DIR`). Score the checkpoints with `eval_flow.py`
below (`--arms zero,nsfp,trained --trained-ckpt ckpt/run`), so every method uses the
same metrics; add `--synthetic-root synthetic_d360` to score its stiffness.

## Evaluate

`eval_flow.py` runs a whole split and reports flow metrics per arm (`zero`, `nsfp`,
`joint`), resumable, with per-pair records written to `results/`.

```bash
python eval_flow.py --split val --max-pairs 32     # -> results/eval_val.json
bash run_eval.sh                                   # sbatch wrapper
```

val, 32 pairs, 2048 points, `frame_gap=5`:

| arm | EPE (m) | Acc1mm | Acc2mm | θ | θ moving |
|-----|--------:|-------:|-------:|---:|---------:|
| zero  | 0.00385 | 0.290 | 0.447 | 1.571 | n/a |
| nsfp  | 0.00130 | 0.617 | 0.799 | 0.474 | 0.292 |
| joint | 0.00132 | 0.622 | 0.796 | 0.487 | 0.297 |

**Quote EPE and the angle error, not AccS/AccR.** KITTI's 0.05 / 0.1 m thresholds exceed
the entire motion in this dataset and are trivially 1.0 for every arm that moves at all;
they are kept only for comparability with the NSFP paper. `Acc1mm`/`Acc2mm` and the
`_rel` columns are the informative ones. Angles are reported twice because a point with
zero ground-truth or zero predicted flow gives a 0/0 angle — `θ` counts those as π/2
(NSFP's convention), `θ moving` excludes them.

## Stiffness

The second goal is per-point stiffness recovered as a by-product of the flow:
`StiffnessMLP` maps `xyz → log k`, coupled to the motion network by

```
penalty = lam_arap * mean(k * E_arap) - lam_logk * mean(log k)
        + lam_smooth * mean_edges((log k_i - log k_j)^2)
```

where `E_arap` is the as-rigid-as-possible residual — what a point's neighbourhood does
beyond a rotation and translation.

**Two things to know before using it.** First, only *relative* stiffness is identifiable:
minimising `k*E - mu*log k` per point gives `k = mu/E_arap` in closed form, so
`mu = lam_logk/lam_arap` is a pure scale factor, and every metric here removes it
(`rmse_log` subtracts a single log-space offset; Spearman and AUC are rank statistics).
Tuning that ratio changes nothing measurable. Second, the real dataset has **no per-point
stiffness label**, so nothing can be scored against ground truth on it.

`stiffness_sanity.py` checks the formula on real data without labels, using the dataset's
exact flow:

```bash
python stiffness_sanity.py --gap 5
```

Results on the 9 val classes, 2 episodes each, on exact ground-truth flow — i.e. the best
case that can exist, with no flow error at all:

| check | result |
|---|---|
| rigid null (rotate + translate a real cloud) | `E_arap ~ 5e-28`, machine precision — the implementation is correct |
| spatial coherence (`k` vs its neighbours' mean) | ρ = **+0.85** — a smooth field, not per-point noise |
| **temporal consistency** (same particles, two disjoint windows of one episode) | ρ = **+0.305** (sd 0.259, n=18), **negative in 3 of 18 episodes** |

A material property has to be constant, so a per-point quantity that correlates at 0.3
with itself on the same particles — and sometimes anti-correlates — is not measuring the
material. The class ordering says the same thing: `010-orange-cloth` comes out stiffest
of the nine and `129-pack-coaster-cloth` softest, with `062-banana` ranking softer than a
plush `090-sloth`.

**The reason is that `E_arap` is strain, and `strain = stress / E`.** The gripper loads
one region and the stress decays through the body, so a region can bend little because
nothing is pulling on it. Coherent in space but inconsistent in time is exactly what
"this measures the deformation event, not the object" looks like. Recovering `E` needs
the stress side as well; `vels` is published on every frame at 30 fps, so exact
accelerations — and hence a force balance, closed for particles away from the gripper —
are available and unused.

## Notes on the data

`colors` and `camera_indices` are all zeros in every published episode — XYZ is the only
usable input. Four episodes are entirely empty and excluded by name. Only ~32% of
particles move meaningfully per frame, which is why the motion-masked variants of every
metric are reported alongside the raw ones.
