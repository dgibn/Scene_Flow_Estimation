# NSFP baseline on Deform360 — 2026-12-07

> **2026-12-09:** the NSFP code (`nsfp/`, `joint_nsfp.py`, the `nsfp`/`joint` arms of
> `eval_flow.py`) was removed from the repo. These numbers are the stored record; to
> re-run them, check out commit `eaf4d3d`, where the commands below still work.

Real Deform360 only (no synthetic data). Scored by `eval_flow.py`, the project's
evaluation pipeline: point-wise accumulation, metres, object protocol
(class-disjoint), 2048 points, frame gap 5, seed 0, `--scale 100`, `dist_thd None`.

NSFP = `joint_nsfp.solve_pair(stiffness=False)`: fresh Neural_Prior (8x128 ReLU) +
inverse net per pair, forward + cycle Chamfer, Adam lr 8e-3, EarlyStopping
patience 30 / min_delta 1e-4, best-loss step returned. GT flow is never used to fit.
Upstream `baselines/Neural_Scene_Flow_Prior/optimization.py` was NOT run: it reuses one
network across all samples (warm-starts each pair from the previous one), needs mayavi,
and its end-of-run `df.mean()` crashes under pandas 3.

Two configurations:

| | iters | weight decay | note |
|---|---|---|---|
| **A** pipeline | 1000 | 0 | the `nsfp` arm as used in `results/eval_val.json` (Nov 16) |
| **B** paper | 5000 | 1e-4 | upstream's effective setting (its param groups override `Adam(weight_decay=0)`) |

Early stopping ends **every** fit in both (0 of 1,280 fits hit the iteration cap;
median stop 333-373 steps for A, 203-214 for B), so iters is not a live difference —
B differs from A by weight decay only.

## Test (27 classes, 512 pairs, 1,048,576 points, 75.5% moving > 1 mm)

| arm | EPE (m) | EPE moving | Acc1mm | Acc2mm | θ moving (rad) | Acc5rel | Acc10rel |
|---|---|---|---|---|---|---|---|
| zero flow | 0.00426 | 0.00549 | 0.245 | 0.400 | n/a | 0.002 | 0.002 |
| NSFP A | 0.00177 | 0.00192 | **0.560** | 0.732 | **0.369** | **0.081** | **0.195** |
| NSFP B | **0.00166** | **0.00187** | 0.542 | **0.750** | 0.387 | 0.060 | 0.157 |

Paired B−A EPE: −0.108 mm (SE 0.030), but B better on only 212/512 pairs (median
+0.03 mm). Weight decay rescues the hard large-motion classes (cutting-mat-cloth
4.58→3.64 mm, dog 3.99→2.84, net-cloth 4.39→3.76) and is slightly worse on a
typical pair, and worse on the relative/angle metrics.

## Val (9 classes, 128 pairs, two repeats each)

| arm | EPE rep1 | EPE rep2 | Acc2mm | θ moving | Acc5rel |
|---|---|---|---|---|---|
| zero | 0.00377 | — | 0.457 | n/a | 0.000 |
| NSFP A | 0.00140 | 0.00140 | 0.764 / 0.761 | 0.289 / 0.292 | 0.084 / 0.083 |
| NSFP B | 0.00127 | 0.00129 | 0.808 / 0.799 | 0.304 / 0.308 | 0.053 / 0.054 |

Fits are **not deterministic** at a fixed seed: per-pair repeat sd 0.36 mm (A) /
0.23 mm (B). Split means repeat to ~0.02 mm; single pairs do not.
The first 32 val pairs are the Nov 16 pairs (same order); A reproduces their
NSFP mean to 0.017 mm (1.312 vs 1.295 mm).

## Quote

Acc5/Acc10 (0.05/0.1 m) are saturated at 1.000 — do not quote. θ (NSFP
convention) counts static points as π/2 — quote θ moving. Test EPE / Acc2mm /
θ moving / Acc5rel are the headline numbers.

## Reproduce

```
DEFORM360_ROOT=/scratch/gupta.divyam/deform360_processed/processed
bash bash_scripts/run_eval.sh test --arms zero,nsfp --max-pairs 512 --out results/nsfp_baseline/test_A_pipeline.json
bash bash_scripts/run_eval.sh test --arms zero,nsfp --max-pairs 512 --iters 5000 --weight-decay 1e-4 \
     --out results/nsfp_baseline/test_B_paper.json
```
`--weight-decay` was added to `eval_flow.py` / `joint_nsfp.solve_pair` for this
(default 0, so earlier runs are unchanged). Each JSON now also stores per-pair
`fit.{iters,best_iter}`. ~25 min per 512 pairs per config on one a6000 (two concurrent).

Data: only val+test classes were re-pulled (16.2 GB, 36 classes) on 2026-12-07 —
`/scratch` purged every `pcd_clean/` on 2026-12-02, as it did on 2026-11-04.
Train classes are NOT on disk.

## Stiffness from the formula — joint arm, 2026-12-07 (late)

`k = mu/E_arap`, `mu = lam_logk/lam_arap = 0.01` (the per-point minimiser of the
penalty). Real data has no stiffness label, so `eval_flow.py` now (new
`stiffness_formula` block) scores each estimate against **the same formula
evaluated on the exact GT flow** — the best the formula can do — per pair, on moving
points, Spearman then averaged. Config A (1000 iters, wd 0, seed 0), arms
zero/nsfp/joint in one job. Files: `{test,val}_A_joint_formula.json`.

| split | arm | EPE (m) | Acc2mm | θ moving | Acc5rel |
|---|---|---|---|---|---|
| test (512) | NSFP | 0.00175 | 0.736 | 0.362 | 0.081 |
| test (512) | joint | 0.00174 | 0.741 | 0.369 | 0.061 |
| val (128) | NSFP | 0.00140 | 0.763 | 0.294 | 0.083 |
| val (128) | joint | 0.00133 | 0.787 | 0.287 | 0.053 |

| split | estimate | Spearman vs GT-flow formula (±SE) | class-level rho | k at ±4 bound |
|---|---|---|---|---|
| test (505 pairs) | joint StiffnessMLP | 0.242 ± 0.013 | −0.117 | 60.9% |
| test | formula on NSFP flow | **0.377 ± 0.011** | −0.330 | — |
| val (124 pairs) | joint StiffnessMLP | 0.217 ± 0.025 | −0.383 | 60.5% |
| val | formula on NSFP flow | **0.356 ± 0.025** | −0.367 | — |

Read: the learned k recovers the formula *worse* than plugging NSFP's flow straight
into the formula, and ~61% of its moving points saturate at log k = +4 (tanh bound),
so it carries no ordering there. `slope` is meaningless for the same reason (k nearly
constant). Class orderings disagree with the reference, and the reference itself puts
`104-alloy` softest of 27 test classes — consistent with notes/README (E_arap is
strain, not stiffness). The first test job (12484063) landed on d3169, silently fell
back to CPU and was cancelled; 12484672 is the GPU rerun.
