# Synthetic data and go/no-go check (physics side)

`synth_fem.py` and `synthetic_loader.py` are in `data/`, generated episodes go to `data/synthetic_data/` (gitignored), `test_synthetic.py` and `go_nogo.py` in `tests/`.

## 1. Generate synthetic episodes

    python data/synth_fem.py --list                       # the 5 synthetic objects
    python data/synth_fem.py --out data/synthetic_data         # all objects, 10 actions each

Each object is a plush-style dog or a rope with stiff and soft parts planted on purpose.
A virtual gripper lifts or waves a leg, the tail, the head, or a rope end, and the
motion is simulated with the finite element method. Output uses the same folders and
files as `deform360_processed` (`pcd_clean/*.npz`, `metadata.json`, `split.json`),
plus `stiffness.npz` with each particle's true stiffness and `mesh.npz` with the
tetrahedral mesh (useful later for PhysTwin).

The objects:

- `s01-dog-soft-limbs`: stiff body and head, soft legs and tail
- `s02-dog-stiff-limbs`: the reverse
- `s03-dog-uniform`: same stiffness everywhere (control, nothing to find)
- `s04-dog-random`: a fixed random stiffness per part
- `s05-rope-half`: stiff left half, soft right half

Speed: about 40 seconds per dog episode and 13 per rope episode on one CPU core,
so the full set takes roughly 30 minutes. Use `--classes` and `--episodes` for a
quick subset.

## 2. Read them with the team's loader

    python data/synthetic_loader.py data/synthetic_data        # smoke test

Batches look exactly like Deform360 batches (`pc1`, `pc2`, `flow`) plus
`stiffness`, shape (B, N), in pascals. Not yet run against `dataloader.py`
(no PyTorch where it was written), so run the smoke test first.

## 3. Check the data before using it

    python tests/test_synthetic.py --root data/synthetic_data          # every episode
    python tests/test_synthetic.py --root data/synthetic_data --quick  # first episode per object

Checks file layout, metadata, shapes and types, physics sanity (no blow-ups,
nothing through the table, no toppling), the velocity rule, the stiffness answer
key, and that every episode of an object shares the same particles. If PyTorch
and `dataloader.py` are importable, it also checks the loader output. Prints
PASS or FAIL with the reason for each failure.

## 4. Go/no-go check

    python tests/go_nogo.py --root data/synthetic_data --ref pair --gap 5                   # true motion
    python tests/go_nogo.py --root data/synthetic_data --ref pair --gap 5 --noise 0.0014    # 1.4 mm noise

Scores how well "how much each region bends" separates soft from stiff (AUC:
0.5 is chance, 1.0 is perfect), per episode and pooled per object.

Final results, all 5 objects, frame gap 5, comparing each pair of frames
(`--ref pair --gap 5`). Saved in `results/go_nogo_gap5*.txt`.

| motion error added | pooled score | verdict |
|---|---|---|
| 0 mm (perfect motion) | 0.80 | GO |
| 0.1 mm | 0.65 | NO-GO |
| 0.25 mm | 0.52 | NO-GO |
| 0.5 mm | 0.47 | NO-GO |
| 1.0 mm | 0.46 | NO-GO |
| 1.4 mm (NSFP's error on real moving points) | 0.46 | NO-GO |

With perfect motion: soft-limbed dog 0.96, rope 0.98, stiff-limbed dog 0.45
(a soft body that is only carried along does not bend, so it looks stiff).
`figures/noise_sweep.pdf` plots the table; `figures/plot_noise_sweep.py` redraws it.

## 5. Score a motion model's stiffness on synthetic data

    python eval_flow.py --synthetic-root data/synthetic_data --arms zero,trained --trained-ckpt ckpt/run

`eval_flow.py` reads this data through `synthetic_loader.py` and scores each
method's stiffness against the planted values, in addition to its motion.

## Known limits

- Plain NumPy, not NVIDIA Warp or Newton. Same physics, just slower.
- Every particle is marked visible from every camera, so clouds are complete,
  not partial. Same as the current Deform360 loader.
- The spring-mass simulator and PhysTwin steps are not done.
