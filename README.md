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

## Notes on the data

`colors` and `camera_indices` are all zeros in every published episode — XYZ is the only
usable input. Four episodes are entirely empty and excluded by name. Metrics are not
defined yet; note that KITTI's AccS/AccR thresholds (0.05 m) exceed the entire motion
here, and only ~32% of particles move meaningfully per frame.
