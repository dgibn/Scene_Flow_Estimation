# CLAUDE.md — working context for `/projects/vig/divs/Scene_Flow_Estimation`

Started 2026-11-13 by reading the repo top to bottom. Everything below was verified
on disk, in `git log`, or by actually executing it — nothing here is inferred from
a filename. Where something is untested I say so.

Repo: `git@github.com:dgibn/Scene_Flow_Estimation.git`, branch `main` at `8858898`.
Three contributors so far: **dgibn/Divyam** (data + loader), **gowdaris146**
(synthetic FEM + go/no-go), **Ayush Mahapatra** (NSFP + stiffness MLP).

---

## 1. The work

CS5330 project. Two coupled goals on **Deform360** (Brown/Columbia/MIT,
arXiv 2607.05390 — 186 deformable objects in a 36-camera dome, grippers squeezing,
folding and dragging them):

1. **Scene flow** between consecutive point clouds. The processed release gives
   *tracked* particle clouds, so flow is exact, not a pseudo-label:
   `pts[t+1] == pts[t] + vels[t]/30` (verified upstream to 1.5e-8).
2. **Per-point stiffness** recovered as a by-product of the flow — the hypothesis
   being that how much a neighbourhood *bends* (rather than rotates) under motion
   identifies how soft it is.

The method is **test-time optimization, not supervised training.** Nothing is
learned across pairs: for every pair of clouds, fresh networks are created,
fitted for a few thousand Adam steps, and thrown away. This is NSFP's own
paradigm (Li/Pontes/Lucey, NeurIPS 2021) with a stiffness network bolted on.
**There is no checkpoint, no epoch loop and no train/val curve anywhere in this
repo yet** — see §3 for what "the training scripts" actually are.

---

## 2. Layout

> **Dec 9 restructure — read first.** Everything below §2's tree that talks about
> `joint_nsfp.py`, `nsfp/`, `StiffnessMLP`, `run_tto.sh` or "test-time optimization" is
> **historical**: that method was removed on Dec 9 (last present at commit `eaf4d3d`).
> * The project's method is now the **trained PTv3 model**: `model/stiffflow_split.py`,
>   trained by `train.py` (training only; per-epoch val uses `eval_flow.FlowAccumulator`,
>   and `<out>_cfg.json` is saved beside the weights). §1's "no checkpoint, no epoch loop"
>   predates `train.py` (PR #2) and is out of date.
> * **All evaluation is `eval_flow.py`**, arms `zero` and `trained` only (reads
>   `<ckpt>_cfg.json`). NSFP is a stored baseline: `results/nsfp_baseline/`, upstream clone
>   in `baselines/Neural_Scene_Flow_Prior/` (upstream files at commit 0e4f403, unmodified, MIT, committed as plain files). PhysTwin's adapter +
>   scorer are in `baselines/PhysTwin/` (tracked). No env needs `pytorch3d` any more.
> * **Dec 9 (late): the motion encoder encodes pc1 and pc2 separately** with one shared PTv3
>   (`SplitCfg.motion_encoder="separate"`, the default; train.py always uses it). It is one
>   backbone call over a 2B batch, input xyz only; `soft_match` is the only cross-cloud step.
>   The old single pass over [pc1;pc2] + 0/1 flag is `"concat"`, kept only for old checkpoints:
>   `eval_flow.load_trained` treats a `_cfg.json` without the field as `"concat"`. That default
>   matters, because the weight shapes are identical (3 or 4 channels, both padded to 8), so a
>   wrong mode would load silently. Verified on CPU with the fallback backbone only; PTv3's
>   per-batch independence is Pointcept's design, untested here (no Pointcept on this machine).
> * `model/arap.py` keeps the ARAP helpers (`knn_graph`, `edge_norm`, `arap_energy`) that
>   `eval_flow.py`'s stiffness-formula check uses.
> * `go_nogo.py`, `test_synthetic.py`, `stiffness_sanity.py` are in `tests/`; `SYNTHETIC.md` is in `notes/`.
> * `synth_fem.py` is in `data/`; it writes to `data/synthetic_data/` by default (was `synthetic_d360/`).
> * Data code is in `data/` (`from data.dataloader import ...`, `python data/<file>.py`),
>   the sbatch wrapper `run_eval.sh` in `bash_scripts/`.

```
/projects/vig/divs/Scene_Flow_Estimation/
├── README.md                 data download + loader usage (accurate; verified §6)
├── CLAUDE.md                 this file
├── data/                     (Dec 9) everything that fetches or serves data; a package
│   ├── download_deform360.py HuggingFace puller for brownu/deform360_processed
│   ├── dataloader.py         677 lines. Deform360Flow + the FROZEN class split
│   ├── synthetic_loader.py   serves synth_fem.py output through dataloader.py, + true stiffness
│   ├── synth_fem.py          FEM generator: synthetic objects with PLANTED stiffness
│   ├── synthetic_data/       default synth_fem.py output (contents gitignored; .gitkeep tracked)
│   └── splits/               moved with dataloader.py (it resolves them next to __file__)
│       ├── deform360_index.json  cached episode scan, 1,627 usable episodes
│       ├── deform360_classes.json  a *proposal* from --build-splits; NOT read by code
│       └── {train,val,test}.json   derived from CLASS_SPLIT; also NOT read by code
├── model/                    (Dec 9) our model code; a package
│   ├── stiffflow_split.py    MotionModel + StiffnessModel on a PTv3 trunk (train.py trains it)
│   └── arap.py               kNN graph + ARAP energy, for eval_flow's stiffness-formula check
├── train.py                  trains model/stiffflow_split.py; writes <out>_{motion,stiffness}.pt + _cfg.json
├── eval_flow.py              THE evaluator: arms zero / trained, point-wise metrics, JSON
├── bash_scripts/run_eval.sh  sbatch wrapper for eval_flow.py
├── tests/
│   ├── go_nogo.py            synthetic: is planted stiffness recoverable from bending? (GO/NO-GO)
│   ├── test_synthetic.py     checks synth_fem.py output + the synthetic loader
│   └── stiffness_sanity.py   is k = mu/E_arap a material property on real data? (temporal rho 0.305: no)
└── baselines/
    ├── Neural_Scene_Flow_Prior/  upstream NSFP code (0e4f403), unmodified; not imported by anything
    └── PhysTwin/             (tracked) d360_to_phystwin.py + eval_phystwin.py + README

/scratch/gupta.divyam/deform360_processed/processed/   the real data root (see §4 — EMPTY)
/scratch/gupta.divyam/deform360_scripts/               a copy of the downloader + its logs
```

---

## 3. The scripts and how they interlink  (Nov 13 state — see the Dec 9 note in §2)

### There are two independent pipelines, and they meet at `dataloader.py`

```
            ┌──────────────── REAL DATA ────────────────┐
            │                                           │
 download_deform360.py ──> /scratch/.../processed/<class>/episode_<k>/
            │                    pcd_clean/NNNNNN.npz, metadata.json, split.json
            │                                           │
            │                                           v
            │                              ┌──────────────────────┐
            │                              │    dataloader.py     │
            │                              │  Deform360Flow       │  <-- THE HUB
            │                              │  make_dataloader()   │
            │                              │  CLASS_SPLIT (frozen)│
            │                              │  scan_episodes()     │
            │                              └──────────┬───────────┘
            │                                         │ subclassed by
            │                                         │
 ┌──────── SYNTHETIC DATA ────────┐                   │
 │                                │                   │
 synth_fem.py ──> <out>/<class>/episode_<k>/          │
   FEM sim,         pcd_clean/NNNNNN.npz  (same keys) │
   planted E        metadata.json, split.json         │
                    stiffness.npz   <-- ground-truth E│
                    mesh.npz                          │
       │                      │                       v
       │                      │          ┌────────────────────────┐
       │                      └────────> │  synthetic_loader.py   │
       │                                 │  SyntheticFlow(        │
       │                                 │    Deform360Flow)      │
       │                                 │  + b["stiffness"]      │
       │                                 └───────────┬────────────┘
       │                                             │
       └──> go_nogo.py  (reads the episode dirs       │
            DIRECTLY with numpy, not through any      │
            loader; needs stiffness.npz)              │
                                                      │
                     ┌────────────────────────────────┴──────────┐
                     │             joint_nsfp.py                 │
                     │  main() --synthetic  -> _two_material_batch│
                     │  main() --root ...   -> make_dataloader    │
                     │  solve_batch() -> solve_pair() per item    │
                     └──────┬──────────────────────┬─────────────-┘
                            │                      │
                  imports from nsfp/        imports from stiffness_mlp.py
                  ├─ model.Neural_Prior     ├─ StiffnessMLP
                  ├─ loss.my_chamfer_fn     ├─ knn_graph / edge_norm
                  └─ utils.EarlyStopping    └─ stiffness_penalty -> arap_energy
                     utils.scene_flow_metrics
```

### Script by script

**`download_deform360.py`** — standalone, imports nothing local. Pulls selected
parts of `brownu/deform360_processed` (3.8 TB in full; `pcd_tar` alone is 79 GB)
and extracts the per-episode tars. `DEFAULT_DEST`/`DEFAULT_CACHE` are literal
`"PATH TO ..."` placeholders — always pass `--dest`/`--cache`. Kinds:
`sidecar` (the two jsons), `meta`, `pcd`, `pcd_tar`, `robot`, `video`,
`cameras` (1.5 GB/ep), `splatfacto` (1.2 GB/ep). Use `--workers 2` for small
files; HF 429s at the default 8.

**`dataloader.py`** — the hub. Everything downstream goes through it.
* `Deform360Flow` yields `pc1 (N,3)`, `pc2 (M,3)`, `flow (N,3)` in metres, plus
  `cls`/`episode`/`frame`. **The two clouds are subsampled with independent index
  sets** (`i1`, `i2`), deliberately, so a network cannot read correspondence off
  the row order. Flow is defined on cloud 1's points and read straight off the
  matching rows of frame `t+gap` — exact, because row `i` is the same particle.
* `CLASS_SPLIT` (`TRAIN/VAL/TEST_CLASSES`) is a **frozen constant and the single
  source of truth.** `splits/*.json` are derived dumps, re-written *from* it by
  `--write-split-files` and never read back. `splits/deform360_classes.json` is a
  *proposal* written by `--build-splits`; adopting it means pasting into the
  constant and invalidating everything measured before.
* Two protocols: `"object"` (class-disjoint, the default and the headline number)
  and `"temporal"` (the dataset's own per-episode `split.json`; every object seen,
  last ~20% of each interaction held out).
* Seeding is careful and worth not breaking: `make_dataloader(seed=)` drives the
  shuffle generator, `worker_init_fn`, and the per-item RNG. `deterministic=True`
  (automatic for val/test) keys each item's subsampling to its *index*, so val
  content does not change with the batch order. Call
  `loader.dataset.set_epoch(e)` each epoch or augmentation replays identically.

**`synth_fem.py`** — the synthetic generator, independent of `dataloader.py`
(it only *writes* a directory layout the loader can read). Builds a tetrahedral
voxel mesh (Kuhn split, 6 tets/voxel), assigns a Young's modulus per body part,
simulates with stable Neo-Hookean FEM + symplectic Euler + sticky table contact,
and drives a virtual gripper through `lift`/`wave`/`drag`. Writes `pcd_clean/*.npz`
with the *same keys* as Deform360 plus `stiffness.npz` (`E (N,)` in Pa, `part`,
`part_names`) and `mesh.npz`. 5 classes × up to 10 actions. STIFF 4.0e4 /
MID 1.4e4 / SOFT 5.0e3 Pa — an 8× ratio. `s03-dog-uniform` is the null control
(nothing to find); `s04-dog-random` is seeded per class.
**Key property the real data does not have:** row `i` is the same particle in
*every episode of an object*, so stiffness can be pooled across episodes.

**`synthetic_loader.py`** — `SyntheticFlow(Deform360Flow)`. Forces
`split="all"`, `augment=False`, scans episodes itself (synthetic classes are not
in `CLASS_SPLIT`), and adds exactly one field: `b["stiffness"] (B,N)` in Pa,
indexed by the same `i1` as `pc1`. **It copies `Deform360Flow.__getitem__`
wholesale with that one extra line** — the file says so, and it is a real
maintenance coupling: change `__getitem__` and this silently diverges.

**`go_nogo.py`** — the Week-4 feasibility check, and also the proposal's
"stiffness straight from how much each region bends" *baseline*. Pure
numpy/scipy; reads episode directories directly, never through a loader, and
needs `stiffness.npz`, so it runs on synthetic data only. Computes the ARAP
residual per particle (the same quantity `stiffness_mlp.arap_energy` uses, but
with `cKDTree` instead of torch), scores `-log(bend)` against planted `log E` by
Spearman ρ and AUC, pools per object, and prints **GO** if pooled mean AUC ≥
`--go` (default 0.75). `--noise` injects positional noise to mimic flow error.
Only particles that actually moved are scored.

**`stiffness_mlp.py`** — the new modelling contribution, no local imports.
* `StiffnessMLP`: coordinate MLP `xyz -> log k`, `tanh`-squashed into
  `[-log_range, log_range]` (default ±4), head zero-initialised so every point
  starts at `k = 1`.
* `knn_graph` (dense `torch.cdist`, so O(N²) — fine at N=2048), `edge_norm`,
  `arap_energy` (Kabsch via SVD, **R detached** — the standard ARAP local/global
  split, so gradients reach the flow through `q` only).
* `stiffness_penalty = lam_arap·mean(k·E) − lam_logk·mean(log k) + lam_smooth·mean_edges((Δlog k)²)`.
  Per point, minimising `k·E − μ log k` gives `k = μ/E`. **Only relative
  stiffness is identifiable**, and the `lam_*` values are the author's own
  stated untuned placeholders (1.0 / 1e-2 / 0.1).

**`joint_nsfp.py`** — the entry point, and the only script that ties the two
halves together.
* `solve_pair(pc1, pc2, ...)`: fresh `Neural_Prior` (+ a deep-copied `net_inv`
  for the cycle term) + optional `StiffnessMLP`, one Adam over all of them.
  Loss = `Chamfer(pc2, pc1+f)` + `Chamfer(pc1+f−f_inv(pc1+f), pc1)`, plus the
  stiffness penalty after `--warmup` steps (default 200).
  **Because the loss changes definition at the end of warmup, best-tracking and
  early stopping only start there** (`start = warmup if stiffness else 0`).
  Returns the best-step flow and `k = exp(log k)`.
* `solve_batch`: loops `solve_pair` over the batch; **reads only `pc1`/`pc2`,
  never `batch["flow"]`** — the ground truth is used for scoring only.
* `main()`: runs the *same* batch twice — `stiffness=False` (plain NSFP, the
  baseline) then `stiffness=True` — and reports EPE and angle error for zero
  flow / NSFP / NSFP+stiffness. With `--synthetic` it uses a built-in two-material
  sphere (`_two_material_batch`: left half translates rigidly, right half also
  bends) and asserts the expected ordering `k(rigid) > k(bending)`; otherwise it
  pulls one batch from `make_dataloader`.

### What depends on what (import graph, exhaustive)

| file | imports from this repo |
|---|---|
| `download_deform360.py` | — |
| `dataloader.py` | — |
| `stiffness_mlp.py` | — |
| `synth_fem.py` | — |
| `go_nogo.py` | — (reads `synth_fem.py`'s *output* layout) |
| `synthetic_loader.py` | `dataloader` (`Deform360Flow`, `scan_episodes`) |
| `joint_nsfp.py` | `nsfp.loss`, `nsfp.model`, `nsfp.utils`, `stiffness_mlp`, and `dataloader` (lazily, only when not `--synthetic`) |

`nsfp/optimization.py`, `nsfp/config.py` and `nsfp/visualize.py` import **nothing
from this project and are imported by nothing in it.** They are vendored KITTI
code kept for reference — `optimization.py` does `from data import ...` and there
is no `nsfp/data.py`, and `visualize.py` needs `mayavi`. Don't try to run them.

**`synthetic_loader.py` is never imported by `joint_nsfp.py`.** Nothing currently
feeds synthetic clouds *with their true stiffness* into the joint fit — that is
the obvious missing link and the next thing to write (§8).

---

## 4. Data state — **BLOCKER: the real point clouds are gone**

> **2026-12-07:** `/scratch` purged the clouds AGAIN on 2026-12-02 (after the Nov 15
> re-pull). Only the **val + test** classes were re-pulled (16.2 GB, 36 classes,
> 109,122 frames; `--classes <VAL+TEST> --exact --kinds pcd_tar`). Train classes are
> not on disk. The purge looks periodic (~2-4 weeks): check for `.npz` before any run.
> NSFP baseline numbers on test/val: `results/nsfp_baseline/README.md`.

`/scratch/gupta.divyam/deform360_processed/processed/` holds all **186 classes /
1,649 episodes**, each with `metadata.json` and `split.json` (dated Oct 25
21:17) — but **every one of the 1,649 `pcd_clean/` directories is empty. Zero
`.npz` files anywhere under the root** (checked 2026-11-13; total size 9.1 MB
against the ~79 GB the download log reports). The `pcd_clean/` dirs were last
modified **2026-11-04 08:37**.

`/scratch/gupta.divyam/deform360_scripts/download_pcd_all.log` ends
`1649 extracted, 0 already done, 0 failed`, so the download *did* succeed on
Oct 24. The files were removed afterwards — almost certainly the same Nov 4
`/scratch` event that deleted SemanticKITTI sequence 00 in the SNAP project
(see that repo's CLAUDE.md §7). `/scratch` is at 89% with 179 T free, so space
is not the constraint.

**Consequence: nothing can run on real Deform360 until it is re-pulled.**
`splits/deform360_index.json` survives, so `cache_index()` will happily return
1,627 episodes and the loader will construct — it fails later, at the first
`np.load` of a frame. To restore:

```bash
python download_deform360.py --all-classes --kinds pcd_tar --extract --delete-tars \
    --dest /scratch/gupta.divyam/deform360_processed \
    --cache /scratch/gupta.divyam/deform360_processed/.cache
```

(~79 GB, took ~2 h on Oct 24. The sidecars are still present, so `--no-sidecars`
is safe but unnecessary.) **Do not re-run `--build-splits` afterwards** — the
index is frozen and the class split with it.

Verified against `splits/` on 2026-11-13, consistent with the README:

| split | classes | episodes | window frames | share |
|---|--:|--:|--:|--:|
| train | 149 | 1,298 | 181,741 | 77.7% |
| val | 9 | 89 | 16,005 | 6.8% |
| test | 27 | 240 | 36,123 | 15.4% |

1,627 episodes in the index (1,649 − 4 `BROKEN` − 18 under the 512-point floor),
**185 classes not 186** (every episode of `146-frog` is under the floor), 505,733
frames in total, fps 30 everywhere, `n_points` min/median/max **536 / 6,358 / 9,985**.

---

## 5. (HISTORICAL — code removed Dec 9) Two blockers on `joint_nsfp.py`

Both are in the import/call path, so they bite immediately. Neither has anything
to do with the missing data; `--synthetic` hits them too.

**(a) `pytorch3d` is not installed in any env here, and the import path is wrong
anyway.** `nsfp/loss.py:6-7` does

```python
from pytorch3d.pytorch3d.ops.knn import knn_gather, knn_points
from pytorch3d.pytorch3d.structures.pointclouds import Pointclouds
```

— a **doubled** path, which is what you get when the NSFP repo expects a *cloned
pytorch3d source tree* sitting in the working directory, not the installed
package. Checked `Lidar_Seg`, `/projects/vig/divs/envs/UFM`, `ufm` and `exact`:
`pytorch3d` is missing from all four. So even `pip install pytorch3d` would not
satisfy this line as written — either fix the import to `pytorch3d.ops.knn` or
clone the repo alongside. (Don't install into the user's envs without asking.)

**(b) `my_chamfer_fn` has no `dist_thd` parameter, but `joint_nsfp.py` passes
one.** `joint_nsfp.py:100` and `:104` call
`my_chamfer_fn(p2, p1_def, dist_thd=dist_thd)`, while `nsfp/loss.py:65-75`
accepts only `(x, y, x_lengths, y_lengths, x_normals, y_normals, weights,
batch_reduction, point_reduction)` and **hardcodes `dist_thd = 2` at line 154**.
This is a straight `TypeError: my_chamfer_fn() got an unexpected keyword
argument 'dist_thd'` on the first iteration of the first pair. The fix is to
thread `dist_thd: Optional[float] = 2` through `my_chamfer_fn` and skip the
masking when it is `None` — which is clearly what `joint_nsfp.py` was written
against. Two commits were merged independently (`nsfp/` and `joint_nsfp.py` in
the same commit, so this was never exercised).

**Why it matters beyond the crash:** the hardcoded `2` is a threshold on
**squared** distance. `joint_nsfp.py --scale` defaults to **100** (metres →
centimetres), so the truncation would sit at 1.41 cm of nearest-neighbour
distance. The author's docstring warns this "silently zeroes real matches" at
that scale. I have not measured how many pairs it actually truncates — the
script has never run — so treat the size of the effect as unknown, but the
parameter plainly needs to exist.

Other things in `joint_nsfp.py` worth knowing before the first real run (all
flagged by its own docstring, none verified):
* `EarlyStopping(min_delta=1e-4)` is an **absolute** threshold, so its meaning
  changes with `--scale`.
* `scene_flow_metrics`'s Acc5/Acc10/outlier thresholds are 0.05/0.1/0.3 **metres**
  — larger than the entire motion in this dataset, so they are trivially 1.0.
  Report **EPE and angle error only**. The README notes only ~32% of particles
  move meaningfully per frame, and median motion is 0.9 mm at `frame_gap=1`,
  3.9 mm at `frame_gap=5`.
* `solve_pair` is a per-pair optimization of up to `--iters` steps (default 1000
  in `main`, 5000 in the function). `main` runs it **twice per item** (baseline +
  joint). Cost scales with batch size linearly — `--batch-size 2` is the default
  for a reason.

---

## 6. What has actually been executed (2026-11-13)

The **synthetic chain runs end to end**, on CPU, in `/projects/vig/divs/envs/UFM`
(python 3.11.6, torch 2.8.0+cu128, numpy 1.26.4, scipy 1.17.0). No GPU needed.

```bash
P=/projects/vig/divs/envs/UFM/bin/python
$P data/synth_fem.py --out <dir> --classes s05-rope-half --episodes 1 --points 512
$P synthetic_loader.py <dir>
$P go_nogo.py --root <dir>
```

* `synth_fem.py` — wrote `s05-rope-half/episode_0`, 98 frames, max move 6.0 mm,
  **11.1 s** for one rope episode at 512 particles. Scales with mesh size; the
  quadruped is bigger.
* `synthetic_loader.py` — 73 pairs from 1 episode; batch shapes
  `pc1/pc2/flow (4,2048,3)`, `stiffness (4,2048)`, stiffness range
  5,000–40,000 Pa (= SOFT–STIFF, as planted). Note it returned **2048** points
  from a 512-particle cloud: `rng.choice(..., replace=n < num_points)`
  **upsamples with replacement** rather than erroring. Watch for that.
* `go_nogo.py` — ran, printed ρ=0.32, AUC 0.68, "NO-GO". **This is not a
  result**: one episode, one action, 512 particles instead of the 2048 default.
  It only proves the code path works. A real go/no-go needs the full generation
  (all 5 classes × 10 actions at `--points 2048`).

**Never executed, by anyone:** `joint_nsfp.py` (blocked, §5), `dataloader.py`
against real data (blocked, §4), anything in `nsfp/` other than as an import
target. The committed `nsfp/__pycache__/loss.cpython-39.pyc` is python **3.9**
and no env here is 3.9 — it came from a contributor's machine and is not
evidence of a local run. It should not be in git.

---

## 7. Things to not re-learn the hard way

* **`CLASS_SPLIT` in `dataloader.py` is the source of truth.** `splits/*.json`
  are derived dumps; `splits/deform360_classes.json` is only a proposal.
  `--build-splits` does **not** change what the loader uses, and adopting a new
  split invalidates every number measured before it.
* **`DEFAULT_ROOT` and the downloader's `DEFAULT_DEST`/`DEFAULT_CACHE` are
  literal `"PATH TO ..."` placeholder strings**, left that way on purpose so no
  one's scratch path is committed. Export `DEFORM360_ROOT` or pass `--root`.
  `check_root()` gives a readable failure if you forget.
* **`colors` and `camera_indices` are all zeros in every published episode.**
  XYZ is the only usable input. Four episodes are entirely empty and are listed
  by name in `BROKEN`.
* **The independent `i1`/`i2` subsampling is a design decision, not a bug.** It
  exists so the network cannot read correspondence off row order. Anything that
  "fixes" it by sampling both clouds with the same indices is leaking the answer.
* **`synthetic_loader.SyntheticFlow.__getitem__` duplicates
  `Deform360Flow.__getitem__`.** One extra line (stiffness). Edit one, edit both.
* **KITTI-scale metrics are meaningless here.** Acc5/Acc10 thresholds (0.05 m)
  exceed the entire motion; EPE and angle error are the only honest numbers.
* **`arap_energy` detaches `R`** (the ARAP local/global split). That is
  deliberate — it avoids unstable SVD gradients. Gradients reach the flow
  through `q` alone. `go_nogo.py` computes the same quantity in numpy with
  `cKDTree`; the two are independent implementations of one formula, so if they
  ever disagree, that is informative.
* **Only relative stiffness is identifiable.** The scale is set by
  `lam_logk / lam_arap`, and those are untuned placeholders.
* **`knn_graph` is a dense `torch.cdist`**, O(N²) memory. Fine at N=2048
  (4M floats); it will not survive a large `--num-points`.

---

## 8. Where things stand / open threads

**Blocking, in order:**
1. **Re-download the Deform360 point clouds** (§4). Everything on real data waits
   on this. ~79 GB, ~2 h.
2. **Fix `my_chamfer_fn`'s missing `dist_thd`** (§5b) — a few lines, and
   `joint_nsfp.py` has never run without it.
3. **Get `pytorch3d` importable** (§5a) — decide between fixing the doubled
   import path and installing/cloning. Needs the user's call; don't touch their
   conda envs unasked.

**Then, in rough dependency order:**
4. Generate the **full synthetic set** (`python data/synth_fem.py --out data/synthetic_data`,
   5 classes × 10 actions at 2048 points) and run a real `go_nogo.py` sweep over
   `--noise` / `--gap` / `--ref`. The Nov 13 run was a 1-episode smoke test and
   its NO-GO means nothing. The noise sweep is the useful part: it says how much
   flow error the stiffness signal survives, which bounds what the joint fit can
   possibly do.
5. **Wire `synthetic_loader.py` into `joint_nsfp.py`.** This is the missing link
   in §3's graph — it is the only configuration where predicted `k` can be scored
   against *known* `E`, on data with *known* exact flow. Right now
   `joint_nsfp.main()` can only eyeball `k` percentiles on real data, or check an
   ordering on its own toy sphere.
6. **Tune `lam_arap` / `lam_logk` / `lam_smooth`.** Currently 1.0 / 1e-2 / 0.1,
   declared placeholders by their author. §5's synthetic ground truth is the
   right place to do it.
7. **Define the metrics.** The README says outright "metrics are not defined yet".
   Needed: a flow metric (EPE + angle error, and a motion-masked variant — only
   ~32% of particles move meaningfully), and a stiffness metric (Spearman ρ and
   AUC, as `go_nogo.py` already does, so the learned `k` and the hand-computed
   bending baseline are directly comparable).
8. **Decide the `--scale` story** once `dist_thd` is a real parameter: metres
   (scale 1) with retuned `min_delta`, or centimetres (scale 100) with an
   explicit threshold. Pick one and write it down, because `min_delta`,
   `dist_thd` and the metric thresholds all move with it.

**Housekeeping, cheap:**
* `nsfp/__pycache__/loss.cpython-39.pyc` is committed. Remove it and add a
  `.gitignore` — there is none.
* `nsfp/` carries no LICENSE. `joint_nsfp.py`'s header says to keep the NSFP
  repo's LICENSE and copyright with the reused files and to confirm the MIT
  badge against the actual LICENSE file. Not done.
* `nsfp/{config,optimization,visualize}.py` are dead weight (§3). Either delete
  them or move them to a `reference/` dir so nobody tries to run them.
* The branch `origin/motion_stiffness_mlps` is merged into `main` (PR #1,
  Nov 11) and can be deleted.

---

## 9. Environment

> **2026-12-09: the repo env `env/` now runs PTv3.** Added (only additions, nothing upgraded):
> `spconv-cu126 2.3.8`, `torch_scatter 2.1.2+pt28cu128`, `flash-attn 2.8.3` (prebuilt
> cu12/torch2.8/cxx11abiTRUE wheel), `timm 1.0.32`, `torchvision 0.23.0+cu128`, `addict`, plus deps.
> Pointcept is a source clone at **`/scratch/gupta.divyam/Pointcept`** (commit `77f87ab`), used via
> `POINTCEPT_DIR` (`bash_scripts/train.sh` sets it). `/scratch` purges: re-clone if it vanishes.
> **Trap:** a plain `pip install timm` pulls the newest torchvision, which wants a newer torch and
> started installing CUDA 13 + triton 3.9 into `env/`. That was stopped and rolled back, but
> `nvidia-nccl-cu13` / `nvidia-cusparselt-cu13` overwrite the cu12 `libnccl.so.2` /
> `libcusparseLt.so.0` files, so uninstalling them also needs a force-reinstall of the cu12 pair
> at the old versions. Always `pip install --dry-run` first in this env.
> Verified on an a5000 (job 12548464): separate encoder, pc1 features unchanged when pc2 is
> perturbed (2.1e-3, against a 1.4e-3 run-to-run floor; concat: 3.3); train step 0.29 s, 2.7 GiB.

* Login node `explorer-02` has **no GPU** and kills heavy Python (exit 137). GPU
  work goes through `srun`, e.g.
  `srun --partition=jiang --gres=gpu:a6000:1 --cpus-per-task=8 --mem=64G --time=01:00:00 ...`
* **`/projects/vig/divs/envs/UFM/bin/python`** (3.11.6, torch 2.8.0+cu128, scipy
  1.17.0) runs the whole synthetic chain today. **No env has `pytorch3d`**, so
  none of them runs `joint_nsfp.py` yet.
* `/projects/vig` is at its 66 TiB quota. Data goes to `/scratch/gupta.divyam`
  (179 T free) — but note §4: **`/scratch` has eaten this project's data once
  already**, on Nov 4. Anything expensive to regenerate should not live there
  alone.
* `nsfp/requirements.txt` is the *upstream NSFP repo's* install notes (python
  3.7, torch 1.7.1, cuda 10.2, argoverse). It is not this project's environment
  and should not be followed literally.
