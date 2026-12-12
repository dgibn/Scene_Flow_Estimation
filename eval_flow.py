#!/usr/bin/env python
"""Scene-flow (and stiffness) evaluation over a whole split.

The one evaluator for the project. Walks a split, runs each arm on every pair,
accumulates metrics POINT-WISE over every pair scored, and writes a JSON.
Arms: `zero` (predict no motion -- the floor) and `trained` (the PTv3 model
from train.py, rebuilt from <ckpt>_cfg.json).  The NSFP baseline is no longer
run from this repo; its numbers are in results/nsfp_baseline/.

    python eval_flow.py --split val   --trained-ckpt ckpt/run
    python eval_flow.py --split test  --trained-ckpt ckpt/run --max-pairs 512
    python eval_flow.py --synthetic-root data/synthetic_data --trained-ckpt ckpt/run
                                     # + stiffness RMSE against planted E
    python eval_flow.py --episodes 043-dog/episode_0,123-pipe-cleaner/episode_0 \
        --phystwin-cases ../PhysTwin/data/different_types --trained-ckpt ckpt/run
                                     # the same recordings PhysTwin was fitted to,
                                     # every pair, split into fit / held-out frames


FLOW METRICS  (the definitions as given; computed in METRES, per point)

    E      EPE, the mean absolute distance between predicted and GT flow.
    Acc5   fraction of points with  E < 0.05 m  OR  E' < 5%,
           where E' = E / ||flow_gt|| is the relative error.
    Acc10  fraction with  E < 0.1 m  OR  E' < 10%.
    theta  mean angle between predicted and GT flow vectors, radians.

    outlier (E > 0.3 m OR E' > 10%) is reported too -- it is the fourth member
    of this standard quadruple and costs nothing.

  >> READ THIS BEFORE QUOTING Acc5/Acc10 ON DEFORM360. <<
  The absolute branch of each OR is 0.05 m / 0.1 m, while median motion in this
  dataset is 0.9 mm at frame_gap=1 and 3.9 mm at gap 5.  EVERY point satisfies
  E < 0.05 m for any non-absurd prediction, so the OR saturates and Acc5 =
  Acc10 = 1.000 by construction, telling you nothing.  This script therefore
  reports, next to each headline number, its two branches separately:

      acc5        the definition above (OR)            <- saturates here
      acc5_abs    E < 0.05 m alone                     <- saturates here
      acc5_rel    E' < 5% alone                        <- the informative one

  Quote `acc5_rel`/`acc10_rel` for this dataset, or quote `acc5` and say in the
  same breath that it is saturated.  Both are in the JSON either way.

  >> AND THIS BEFORE QUOTING theta. <<
  NSFP's scene_flow_metrics normalises by ||gt||, which is 0/0 = NaN wherever a
  particle did not move, and maps those NaNs to dot=0, i.e. acos(0) = pi/2
  exactly.  Only ~32% of particles move meaningfully per frame, so the stock
  theta is a blend of real angles and a pi/2 filler -- which is why zero-flow
  scores exactly 1.571 rad.  Reported here as:

      angle        NSFP convention, degenerate points counted as pi/2
      angle_valid  degenerate points EXCLUDED
      angle_moving angle_valid restricted to ||gt|| > --motion-thresh

  `angle` is kept only so numbers stay comparable with results/nsfp_baseline/
  and the NSFP paper.  `angle_moving` is the one that measures the method.

  A `moving` block repeats E/Acc5/Acc10 over points with ||gt|| > motion-thresh
  (default 1 mm) for the same reason.


STIFFNESS METRIC  (synthetic data only)

    RMSE between predicted k and the planted Young's modulus E (Pa).

    Only RELATIVE stiffness is identifiable: minimising k*E_arap - mu*log k
    gives k = mu/E_arap, so the absolute scale is not set by the data (the
    trained model divides each pair's ARAP residual by its median, so its k is
    relative within a pair by construction).  A raw RMSE between k and E in Pa
    is therefore meaningless.  What is reported:

      rmse_log        RMSE of (log k + c) against log E, c = the single best
                      offset.  Removes the unidentifiable global scale and
                      NOTHING else.  THIS IS THE HEADLINE NUMBER.  In log-Pa.
      rmse_log_raw    no alignment at all, for reference.  Expect it to be large
                      and to mean nothing.
      rmse_log_affine RMSE after least-squares a*log k + b, with `slope` a
                      reported alongside: a = 1 means the dynamic range is
                      right, a < 1 means k is compressed against truth.
      rmse_rel        RMSE of k/mean(k) against E/mean(E), linear, unitless.
      r2              coefficient of determination of the affine fit.
      spearman, auc   ordering quality, computed exactly as go_nogo.py does, so
                      the learned k is directly comparable to that hand-computed
                      bending baseline.

    --stiff-align pair (default) fits the alignment per pair, which is the
    honest choice given the scale is per-pair; `global` fits one over the pool;
    `none` reports rmse_log_raw only.

    Real Deform360 has no stiffness ground truth, so on --split val/test the
    RMSE block above is skipped.  Instead (the `stiffness_formula` block):


STIFFNESS FROM THE FORMULA  (real data, trained arm)

    Per point, minimising k*E_arap - mu*log k gives  k = mu / E_arap,
    mu = 0.01, a constant: spearman, rmse_log and slope do not depend on it,
    only the reported log10 k medians shift.  On real data the dataset's flow
    is EXACT, so the formula evaluated on the GT flow is the best stiffness that formula can ever
    produce.  That is the reference.  Per pair, on moving points (||gt|| >
    --motion-thresh), with E_arap = model.arap.arap_energy on pc1's kNN graph
    (--knn):

      k_gt        mu / E_arap(pc1, pc1 + flow_gt)      reference (oracle flow)
      k_trained   the trained model's exp(log k)       the method

    and each estimate is scored against k_gt with stiffness_metrics() (k_gt in
    the role of E): spearman, rmse_log after the one-offset alignment, and
    slope.  NOTE k_gt is itself only "strain-inverse", not a material property
    -- tests/stiffness_sanity.py measured its temporal self-consistency at rho 0.305.
    This block measures how well each estimate recovers the formula, not the
    material.  Per-class median log10 k_* is reported for the class ordering.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

import data.dataloader as _d360

EPS = 1e-20
MU = 0.01            # formula k = MU / E_arap; scores are invariant to it


# --------------------------------------------------------------------------- #
# flow metrics
# --------------------------------------------------------------------------- #

def flow_terms(pred: torch.Tensor, gt: torch.Tensor):
    """Per-point error terms. pred/gt (B,N,3) in METRES. Returns flat tensors."""
    pred = pred.detach().double().reshape(-1, 3).cpu()
    gt = gt.detach().double().reshape(-1, 3).cpu()
    err = (pred - gt).norm(dim=-1)                       # E
    mag = gt.norm(dim=-1)                                # ||gt||
    pmag = pred.norm(dim=-1)
    rel = err / (mag + EPS)                              # E'
    dot = (pred * gt).sum(-1) / (pmag * mag).clamp_min(EPS)
    ang = dot.clamp(-1 + 1e-7, 1 - 1e-7).acos()
    degenerate = (mag <= 0) | (pmag <= 0)                # 0/0 in the normalisation
    return err, mag, rel, ang, degenerate


class FlowAccumulator:
    """Point-wise accumulation. Means are over POINTS, not over per-batch means."""

    def __init__(self, motion_thresh: float = 1e-3,
                 acc_thresh=(1e-3, 2e-3)):
        self.t = motion_thresh
        self.a1, self.a2 = float(acc_thresh[0]), float(acc_thresh[1])
        self.s: Dict[str, float] = {}

    def _add(self, key: str, val: float) -> None:
        self.s[key] = self.s.get(key, 0.0) + float(val)

    def add(self, pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
        err, mag, rel, ang, degen = flow_terms(pred, gt)
        n = err.numel()
        moving = mag > self.t
        valid = ~degen

        self._add("n", n)
        self._add("sum_err", err.sum())
        self._add("n_acc5_abs", (err < 0.05).sum())
        self._add("n_acc5_rel", (rel < 0.05).sum())
        self._add("n_acc5", ((err < 0.05) | (rel < 0.05)).sum())
        self._add("n_acc10_abs", (err < 0.10).sum())
        self._add("n_acc10_rel", (rel < 0.10).sum())
        self._add("n_acc10", ((err < 0.10) | (rel < 0.10)).sum())
        self._add("n_outlier", ((err > 0.3) | (rel > 0.10)).sum())
        # data-matched, ABSOLUTE-ONLY accuracy: no OR with a relative term, so
        # it stays interpretable on near-stationary points.
        self._add("n_acc_t1", (err < self.a1).sum())
        self._add("n_acc_t2", (err < self.a2).sum())
        self._add("n_acc_t1_moving", ((err < self.a1) & moving).sum())
        self._add("n_acc_t2_moving", ((err < self.a2) & moving).sum())

        # angle, NSFP convention: degenerate -> dot 0 -> acos(0) = pi/2
        ang_nsfp = torch.where(degen, torch.full_like(ang, math.pi / 2), ang)
        self._add("sum_ang", ang_nsfp.sum())
        self._add("n_valid", valid.sum())
        self._add("sum_ang_valid", ang[valid].sum() if valid.any() else 0.0)

        mv = moving & valid
        self._add("n_moving", moving.sum())
        self._add("sum_err_moving", err[moving].sum() if moving.any() else 0.0)
        self._add("n_acc5_moving", (((err < 0.05) | (rel < 0.05)) & moving).sum())
        self._add("n_acc5_rel_moving", ((rel < 0.05) & moving).sum())
        self._add("n_acc10_moving", (((err < 0.10) | (rel < 0.10)) & moving).sum())
        self._add("n_acc10_rel_moving", ((rel < 0.10) & moving).sum())
        self._add("n_moving_valid", mv.sum())
        self._add("sum_ang_moving", ang[mv].sum() if mv.any() else 0.0)
        return self._reduce(self.s)

    @staticmethod
    def _reduce(s: Dict[str, float]) -> Dict[str, float]:
        def div(a: float, b: float) -> float:
            # NaN, not 0, when the set is empty: the zero-flow arm has NO
            # defined angle anywhere (pred/||pred|| is 0/0), and printing 0.000
            # there reads as a perfect score.
            return a / b if b else float("nan")

        n = s.get("n", 0)
        nv = s.get("n_valid", 0)
        nm = s.get("n_moving", 0)
        nmv = s.get("n_moving_valid", 0)
        return {
            "n_points": int(n),
            "epe": div(s.get("sum_err", 0.0), n),
            "acc5": div(s.get("n_acc5", 0.0), n),
            "acc5_abs": div(s.get("n_acc5_abs", 0.0), n),
            "acc5_rel": div(s.get("n_acc5_rel", 0.0), n),
            "acc10": div(s.get("n_acc10", 0.0), n),
            "acc10_abs": div(s.get("n_acc10_abs", 0.0), n),
            "acc10_rel": div(s.get("n_acc10_rel", 0.0), n),
            "outlier": div(s.get("n_outlier", 0.0), n),
            "acc_t1": div(s.get("n_acc_t1", 0.0), n),
            "acc_t2": div(s.get("n_acc_t2", 0.0), n),
            "angle": div(s.get("sum_ang", 0.0), n),
            "angle_valid": div(s.get("sum_ang_valid", 0.0), nv),
            "n_degenerate": int(n - nv),
            "frac_degenerate": div(n - nv, n),
            "moving": {
                "frac": div(nm, n),
                "n_points": int(nm),
                "epe": div(s.get("sum_err_moving", 0.0), nm),
                "acc5": div(s.get("n_acc5_moving", 0.0), nm),
                "acc5_rel": div(s.get("n_acc5_rel_moving", 0.0), nm),
                "acc10": div(s.get("n_acc10_moving", 0.0), nm),
                "acc10_rel": div(s.get("n_acc10_rel_moving", 0.0), nm),
                "acc_t1": div(s.get("n_acc_t1_moving", 0.0), nm),
                "acc_t2": div(s.get("n_acc_t2_moving", 0.0), nm),
                "angle_moving": div(s.get("sum_ang_moving", 0.0), nmv),
                "n_valid": int(nmv),
            },
        }

    def add_reduced(self, r: Dict) -> None:
        """Re-accumulate a per-pair record read back from JSON (--resume).

        Every quantity this class tracks is a SUM over points, so multiplying a
        stored per-pair mean by its own point count recovers the sum exactly --
        no re-running the fit, and no mean-of-means.
        """
        n = r["n_points"]
        nv = n - r["n_degenerate"]
        m = r["moving"]
        nm, nmv = m["n_points"], m["n_valid"]
        z = lambda v: 0.0 if v != v else v          # stored NaN -> contributes 0
        self._add("n", n)
        self._add("sum_err", z(r["epe"]) * n)
        self._add("n_acc5", z(r["acc5"]) * n)
        self._add("n_acc5_abs", z(r["acc5_abs"]) * n)
        self._add("n_acc5_rel", z(r["acc5_rel"]) * n)
        self._add("n_acc10", z(r["acc10"]) * n)
        self._add("n_acc10_abs", z(r["acc10_abs"]) * n)
        self._add("n_acc10_rel", z(r["acc10_rel"]) * n)
        self._add("n_outlier", z(r["outlier"]) * n)
        self._add("n_acc_t1", z(r.get("acc_t1", float("nan"))) * n)
        self._add("n_acc_t2", z(r.get("acc_t2", float("nan"))) * n)
        self._add("n_acc_t1_moving", z(m.get("acc_t1", float("nan"))) * nm)
        self._add("n_acc_t2_moving", z(m.get("acc_t2", float("nan"))) * nm)
        self._add("sum_ang", z(r["angle"]) * n)
        self._add("n_valid", nv)
        self._add("sum_ang_valid", z(r["angle_valid"]) * nv)
        self._add("n_moving", nm)
        self._add("sum_err_moving", z(m["epe"]) * nm)
        self._add("n_acc5_moving", z(m["acc5"]) * nm)
        self._add("n_acc5_rel_moving", z(m["acc5_rel"]) * nm)
        self._add("n_acc10_moving", z(m["acc10"]) * nm)
        self._add("n_acc10_rel_moving", z(m["acc10_rel"]) * nm)
        self._add("n_moving_valid", nmv)
        self._add("sum_ang_moving", z(m["angle_moving"]) * nmv)

    def result(self) -> Dict[str, float]:
        return self._reduce(self.s)


def flow_metrics_once(pred: torch.Tensor, gt: torch.Tensor,
                      motion_thresh: float = 1e-3,
                      acc_thresh=(1e-3, 2e-3)) -> Dict[str, float]:
    """Metrics for a single pair (or batch), independent of any accumulator."""
    acc = FlowAccumulator(motion_thresh, acc_thresh)
    return acc.add(pred, gt)


# --------------------------------------------------------------------------- #
# stiffness metrics
# --------------------------------------------------------------------------- #

def _auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability a random positive outscores a random negative; ties half.

    Same estimator as go_nogo.auc, reimplemented so this file does not import
    a script with a __main__ side.
    """
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def stiffness_metrics(k: np.ndarray, E: np.ndarray, align: str = "pair") -> Dict:
    """RMSE of predicted stiffness k against planted Young's modulus E (Pa).

    Only relative stiffness is identifiable, so the headline rmse_log removes a
    single multiplicative scale (an additive offset in log space) and nothing
    else.  See this module's docstring.
    """
    k = np.asarray(k, np.float64).ravel()
    E = np.asarray(E, np.float64).ravel()
    good = np.isfinite(k) & np.isfinite(E) & (k > 0) & (E > 0)
    k, E = k[good], E[good]
    if k.size < 2:
        return {"n_points": int(k.size), "error": "too few valid points"}

    lk, lE = np.log(k), np.log(E)
    out: Dict[str, float] = {"n_points": int(k.size)}

    out["rmse_log_raw"] = float(np.sqrt(np.mean((lk - lE) ** 2)))
    if align == "none":
        out["rmse_log"] = out["rmse_log_raw"]
        out["offset"] = 0.0
    else:
        c = float(np.mean(lE - lk))                 # least-squares single offset
        out["offset"] = c
        out["rmse_log"] = float(np.sqrt(np.mean((lk + c - lE) ** 2)))

    # affine fit: slope says whether the dynamic range is right
    A = np.stack([lk, np.ones_like(lk)], 1)
    coef, *_ = np.linalg.lstsq(A, lE, rcond=None)
    resid = lE - A @ coef
    ss_tot = float(((lE - lE.mean()) ** 2).sum())
    out["rmse_log_affine"] = float(np.sqrt(np.mean(resid ** 2)))
    out["slope"] = float(coef[0])
    out["intercept"] = float(coef[1])
    out["r2"] = float(1.0 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")

    kn, En = k / k.mean(), E / E.mean()
    out["rmse_rel"] = float(np.sqrt(np.mean((kn - En) ** 2)))

    out["spearman"] = _spearman(k, E)
    lv = np.unique(np.round(np.log10(E), 6))
    out["auc"] = _auc(k, np.log10(E) > lv.mean()) if lv.size >= 2 else float("nan")
    out["k_mean"] = float(k.mean())
    out["E_mean"] = float(E.mean())
    return out


def stiffness_pooled(records: List[Dict], align: str) -> Dict:
    """Aggregate per-pair stiffness. `pair` averages per-pair RMSEs (each with
    its own alignment); `global`/`none` refit over the pooled points."""
    rows = [r for r in records if r.get("stiffness")]
    if not rows:
        return {}
    if align == "pair":
        keys = ("rmse_log", "rmse_log_raw", "rmse_log_affine", "rmse_rel",
                "slope", "r2", "spearman", "auc")
        out = {"align": "pair", "n_pairs": len(rows)}
        for key in keys:
            v = np.array([r["stiffness"].get(key, np.nan) for r in rows], float)
            v = v[np.isfinite(v)]
            out[key] = float(v.mean()) if v.size else float("nan")
            out[key + "_std"] = float(v.std()) if v.size else float("nan")
        out["n_points"] = int(sum(r["stiffness"]["n_points"] for r in rows))
        return out
    k = np.concatenate([np.asarray(r["_k"], float) for r in rows])
    E = np.concatenate([np.asarray(r["_E"], float) for r in rows])
    out = stiffness_metrics(k, E, align=align)
    out.update({"align": align, "n_pairs": len(rows)})
    return out


def formula_k(pc1_m: torch.Tensor, flow_m: torch.Tensor, nbr: torch.Tensor,
              norm: torch.Tensor, mu: float) -> np.ndarray:
    """k = mu / E_arap for the deformation pc1 -> pc1 + flow. (N,) numpy.
    E_arap is normalised by the mean squared edge length, so units cancel."""
    from model.arap import arap_energy
    E = arap_energy(pc1_m, pc1_m + flow_m, nbr, norm)
    return (mu / E.clamp_min(EPS)).double().numpy()


def stiffness_formula_record(pc1_m: torch.Tensor, gt_m: torch.Tensor,
                             k_trained: np.ndarray,
                             sel: np.ndarray, knn: int, mu: float = MU) -> Dict:
    """Score the trained model's k against the formula on the exact GT flow.
    See the module docstring."""
    from model.arap import edge_norm, knn_graph
    nbr = knn_graph(pc1_m, knn)
    norm = edge_norm(pc1_m, nbr)
    k_gt = formula_k(pc1_m, gt_m, nbr, norm, mu)[sel]
    out: Dict = {"n_points": int(sel.sum()), "mu": mu,
                 "log10k_median": {"gt": float(np.median(np.log10(k_gt)))}}
    k = np.asarray(k_trained, np.float64)[sel]
    m = stiffness_metrics(k, k_gt, align="pair")
    out["trained"] = {key: m.get(key, float("nan"))
                      for key in ("spearman", "rmse_log", "slope", "r2")}
    out["trained"]["k_p05_p50_p95"] = [float(x) for x in np.percentile(k, [5, 50, 95])]
    out["log10k_median"]["trained"] = float(np.median(np.log10(k)))
    return out


def stiffness_formula_pooled(records: List[Dict]) -> Dict:
    rows = [r["stiffness_formula"] for r in records if r.get("stiffness_formula")]
    if not rows:
        return {}
    out: Dict = {"n_pairs": len(rows), "mu": rows[0]["mu"]}
    for est in ("trained",):
        if not any(est in r for r in rows):
            continue
        out[est] = {}
        for key in ("spearman", "rmse_log", "slope", "r2"):
            if not all(key in r[est] for r in rows if est in r):
                continue
            v = np.array([r[est][key] for r in rows if est in r], float)
            v = v[np.isfinite(v)]
            out[est][key] = float(v.mean()) if v.size else float("nan")
            out[est][key + "_se"] = (float(v.std(ddof=1) / math.sqrt(v.size))
                                     if v.size > 1 else float("nan"))
    by_cls: Dict[str, Dict[str, List[float]]] = {}
    for r in records:
        sf = r.get("stiffness_formula")
        if not sf:
            continue
        d = by_cls.setdefault(r["cls"], {})
        for est, v in sf["log10k_median"].items():
            d.setdefault(est, []).append(v)
    out["per_class_log10k"] = {
        c: {est: float(np.median(v)) for est, v in d.items()} | {"n_pairs": len(d["gt"])}
        for c, d in sorted(by_cls.items())}
    # class-level ordering agreement with the GT-flow formula
    cls = list(out["per_class_log10k"])
    if len(cls) >= 3:
        g = np.array([out["per_class_log10k"][c]["gt"] for c in cls])
        for est in ("trained",):
            if all(est in out["per_class_log10k"][c] for c in cls):
                e = np.array([out["per_class_log10k"][c][est] for c in cls])
                out.setdefault(est, {})["class_spearman"] = _spearman(e, g)
    return out


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def acc_label(t: float) -> str:
    """Column name that states the threshold, e.g. Acc1mm / Acc5cm."""
    return f"Acc{t * 1000:g}mm" if t < 0.01 else f"Acc{t * 100:g}cm"


ARMS = ("zero", "trained")


def _progress_header(arms: List[str], has_stiff: bool, focus: str) -> str:
    """Two-line header for the per-pair table. `focus` is the arm whose running
    acc5_rel / angle_moving are tracked (the trained arm when it is being run)."""
    W = 9
    span_pair = span_run = W * len(arms)
    lead = f"{'#':>5}  {'pair':<30}"
    blank = f"{'':>5}  {'':<30}"

    l1 = blank + "this-pair EPE (m)".center(span_pair) + "  "
    l1 += "running EPE (m)".center(span_run) + f"running {focus}".center(16)
    l2 = lead + "".join(f"{a:>{W}.{W}}" for a in arms) + " |"
    l2 += "".join(f"{a:>{W}.{W}}" for a in arms)
    l2 += f"{'acc5r':>8}{'th_mv':>8}"
    if has_stiff:
        l1 += "stiffness".center(9)
        l2 += f"{'rmseLog':>9}"
    return l1 + "\n" + l2


def _progress_row(i: int, total: int, rec: Dict, accs: Dict, arms: List[str],
                  focus: str) -> str:
    name = f"{rec['cls']}/{rec['episode']}/f{rec['frame']:04d}"
    row = f"{i:>5}  {name:<30.30}"
    row += "".join(f"{rec['flow'][a]['epe']:>9.5f}" for a in arms)
    run = {a: accs[a].result() for a in arms}
    row += " |" + "".join(f"{run[a]['epe']:>9.5f}" for a in arms)
    f = run[focus]
    row += f"{f['acc5_rel']:>8.3f}"
    am = f["moving"]["angle_moving"]
    row += f"{'n/a':>8}" if am != am else f"{am:>8.3f}"
    if rec.get("stiffness"):
        row += f"{rec['stiffness']['rmse_log']:>9.3f}"
    return row


# --------------------------------------------------------------------------- #
# --episodes: score chosen recordings, to line up with the PhysTwin baseline
# --------------------------------------------------------------------------- #

class MaskedDeform360Flow(_d360.Deform360Flow):
    """Deform360Flow that only uses some particles of some recordings.

    PhysTwin models the object only (for the rope recording that drops the
    robot's own points), so the methods compared with it get the same points.
    The mask is per particle row, and rows are the same particle in every frame.
    """

    def __init__(self, *a, point_masks: Optional[Dict] = None, **kw):
        super().__init__(*a, **kw)
        self.point_masks = point_masks or {}

    def _frame(self, e, t):
        d = super()._frame(e, t)
        m = self.point_masks.get(e["key"])
        return d if m is None else {"pts": d["pts"][m]}


def phystwin_masks(case_root: str, wanted: Dict[str, Dict], root: str,
                   near: float) -> Dict[str, np.ndarray]:
    """Per recording, the particles within `near` m of what PhysTwin was fitted to.

    Reads every <case>/d360_source.json under case_root (written by
    baselines/PhysTwin/d360_to_phystwin.py), maps the case's first frame back to
    Deform360's frame and keeps the tracked particles close to it.
    """
    import glob
    import pickle
    masks = {}
    for sp in sorted(glob.glob(os.path.join(case_root, "*", "d360_source.json"))):
        with open(sp) as f:
            src = json.load(f)
        key = "/".join(os.path.normpath(str(src["episode"])).split(os.sep)[-2:])
        if key not in wanted:
            continue
        with open(os.path.join(os.path.dirname(sp), "final_data.pkl"), "rb") as f:
            obj = np.asarray(pickle.load(f)["object_points"][0], np.float64)
        Minv = np.linalg.inv(np.asarray(src["to_phystwin"], float))
        obj = obj @ Minv[:3, :3].T + Minv[:3, 3]           # PhysTwin frame -> Deform360
        e = wanted[key]
        pts = np.load(os.path.join(root, e["cls"], e["ep"], "pcd_clean",
                                   f"{int(src['start_frame']):06d}.npz"))["pts"]
        q, o = torch.from_numpy(pts).double(), torch.from_numpy(obj)
        d = torch.cat([torch.cdist(c, o).min(1).values for c in q.split(4096)])
        masks[key] = (d < near).numpy()
        print(f"  {key}: using {int(masks[key].sum())} of {len(pts)} particles "
              f"(within {near * 1000:g} mm of PhysTwin case "
              f"{os.path.basename(os.path.dirname(sp))})")
    missing = sorted(set(wanted) - set(masks))
    if missing:
        raise SystemExit(f"no PhysTwin case under {case_root} for: {', '.join(missing)}")
    return masks


def episode_part(rec: Dict, cuts: Dict[str, int], gap: int) -> Optional[str]:
    """'fit' if both frames are before Deform360's own test cut, else 'predict'.
    Same rule baselines/PhysTwin/eval_phystwin.py uses, so the two tables line up."""
    cut = cuts.get(f"{rec['cls']}/{rec['episode']}")
    if cut is None:
        return None
    return "fit" if rec["frame"] + gap < cut else "predict"


def by_episode(records: List[Dict], arms: List[str], cuts: Dict[str, int], gap: int,
               motion_thresh: float, at: tuple) -> Dict:
    """Point-wise totals per recording and per part (all / fit / predict)."""
    groups: Dict[str, Dict[str, Dict[str, FlowAccumulator]]] = {}
    for r in records:
        key = f"{r['cls']}/{r['episode']}"
        if key not in cuts:
            continue
        g = groups.setdefault(key, {})
        for part in ("all", episode_part(r, cuts, gap)):
            acc = g.setdefault(part, {a: FlowAccumulator(motion_thresh, at) for a in arms})
            for a in arms:
                if a in r["flow"]:
                    acc[a].add_reduced(r["flow"][a])
    return {k: {p: {a: acc.result() for a, acc in g[p].items()} for p in g}
            for k, g in groups.items()}


def evaluate(args) -> Dict:
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    synthetic = args.synthetic_root is not None

    if synthetic:
        from data.synthetic_loader import make_synthetic_dataloader
        dl = make_synthetic_dataloader(
            args.synthetic_root, batch_size=args.batch_size,
            num_workers=args.num_workers, seed=args.seed, shuffle=not args.no_shuffle,
            num_points=args.num_points, frame_gap=args.frame_gap, scale=args.scale)
        split_name = f"synthetic:{os.path.basename(args.synthetic_root.rstrip('/'))}"
    elif args.episodes:
        import functools
        from torch.utils.data import DataLoader
        root = args.root or _d360.DEFAULT_ROOT
        _d360.set_seed(args.seed)
        index = {e["key"]: e for e in _d360.cache_index(root)}
        keys = [k.strip().strip("/") for k in args.episodes.split(",") if k.strip()]
        bad = [k for k in keys if k not in index]
        if bad:
            raise SystemExit(f"not in the Deform360 index: {', '.join(bad)} "
                             f"(write them as class/episode_N, e.g. 043-dog/episode_0)")
        wanted = {k: index[k] for k in keys}
        cuts = {k: int(e["test_range"][0]) for k, e in wanted.items()}
        masks = (phystwin_masks(args.phystwin_cases, wanted, root, args.phystwin_near)
                 if args.phystwin_cases else None)
        # split="all": take these recordings whatever split their class sits in;
        # evaluation mode (no augmentation, fixed sampling) is still on.
        ds = MaskedDeform360Flow(
            split="all", root=root, seed=args.seed, protocol="object",
            num_points=args.num_points, frame_gap=args.frame_gap, scale=args.scale,
            stride=args.stride, augment=False, deterministic=True,
            episodes=list(wanted.values()), point_masks=masks)
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=not args.no_shuffle,
                        num_workers=args.num_workers, generator=gen,
                        worker_init_fn=functools.partial(_d360._worker_init,
                                                         base_seed=args.seed),
                        persistent_workers=args.num_workers > 0)
        split_name = "episodes:" + ",".join(keys)
        print(f"{len(ds)} pairs from {len(keys)} recordings "
              f"(frame gap {args.frame_gap}, stride {args.stride})")
    else:
        from data.dataloader import DEFAULT_ROOT, make_dataloader, set_seed
        set_seed(args.seed)
        dl = make_dataloader(
            args.split, batch_size=args.batch_size, num_workers=args.num_workers,
            root=args.root or DEFAULT_ROOT, seed=args.seed,
            shuffle=not args.no_shuffle, num_points=args.num_points,
            frame_gap=args.frame_gap, scale=args.scale, protocol=args.protocol)
        split_name = args.split
    if not args.episodes:
        cuts = {}
    if args.max_pairs is None:            # --episodes: every pair; otherwise 32
        args.max_pairs = len(dl.dataset) if args.episodes else 32

    arms = [a for a in ARMS if a in args.arms.split(",")]
    trained = load_trained(args, dev) if "trained" in arms else None
    at = tuple(args.acc_thresh)
    accs = {a: FlowAccumulator(args.motion_thresh, at) for a in arms}
    records: List[Dict] = []
    done = set()

    if args.resume and args.stiff_align != "pair" and synthetic:
        raise SystemExit("--resume needs --stiff-align pair: the per-point k and E "
                         "of earlier pairs are not written to the JSON, so a "
                         "pooled (global/none) alignment cannot be refitted.")
    if args.resume and os.path.exists(args.out):
        with open(args.out) as fh:
            prev = json.load(fh)
        records = prev.get("pairs", [])
        for r in records:
            done.add((r["cls"], r["episode"], r["frame"]))
            for a in arms:
                if a in r.get("flow", {}):
                    accs[a].add_reduced(r["flow"][a])
        print(f"resumed {len(done)} pairs from {args.out}")

    # --max-pairs is a TOTAL target, not a count of new work: resuming a 32-pair
    # JSON with --max-pairs 48 adds 16, and re-running it with 32 adds nothing.
    n_pairs, n_resumed, t_start = len(done), len(done), time.time()

    def snapshot() -> Dict:
        return {
            "config": {
                "split": split_name, "protocol": args.protocol,
                "root": args.synthetic_root or args.root, "device": dev,
                "num_points": args.num_points, "frame_gap": args.frame_gap,
                "scale": args.scale, "batch_size": args.batch_size,
                "trained_ckpt": args.trained_ckpt, "knn": args.knn,
                "motion_thresh": args.motion_thresh, "seed": args.seed,
                "acc_thresh": list(at),
                "shuffle": not args.no_shuffle, "arms": arms,
                "stiff_align": args.stiff_align,
                "stiff_moving_only": bool(args.stiff_moving_only),
                "n_pairs": len(records), "n_pairs_new": n_pairs - n_resumed,
                "n_pairs_resumed": n_resumed, "max_pairs": args.max_pairs,
                "complete": len(records) >= args.max_pairs,
                "wall_seconds": time.time() - t_start,
                "note": ("Acc5/Acc10 saturate on this dataset -- quote acc5_rel/"
                         "acc10_rel, and angle_moving rather than angle."),
            },
            "flow": {a: accs[a].result() for a in arms},
            "stiffness": stiffness_pooled(records, args.stiff_align),
            "stiffness_formula": stiffness_formula_pooled(records),
            "by_episode": by_episode(records, arms, cuts, args.frame_gap,
                                     args.motion_thresh, at),
            "pairs": [{k: v for k, v in r.items() if not k.startswith("_")}
                      for r in records],
        }

    def save() -> None:
        """Write after EVERY pair, via a temp file + rename, so a job killed
        mid-run leaves a complete JSON that --resume can pick up."""
        d = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(d, exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(snapshot(), fh, indent=2)
        os.replace(tmp, args.out)

    focus = "trained" if "trained" in arms else arms[0]
    printed_header = False
    for batch in dl:
        if n_pairs >= args.max_pairs:
            break

        # Which items of this batch still need fitting?  Decide BEFORE solving:
        # on --resume the fit is the whole cost, so re-running it for pairs
        # already in the JSON would defeat the point.
        keys = [(batch["cls"][i], batch["episode"][i], int(batch["frame"][i]))
                for i in range(batch["pc1"].shape[0])]
        need = [i for i, k in enumerate(keys) if k not in done]
        need = need[:max(0, args.max_pairs - n_pairs)]
        if not need:
            continue
        sub = {k: (v[need] if torch.is_tensor(v) else [v[i] for i in need])
               for k, v in batch.items()}

        gt = sub["flow"] / args.scale                      # metres
        preds: Dict[str, torch.Tensor] = {}
        ks = None

        if "zero" in arms:
            preds["zero"] = torch.zeros_like(gt)
        if trained is not None:
            with torch.no_grad():
                o = trained(sub["pc1"].to(dev).float(), sub["pc2"].to(dev).float())
            preds["trained"] = o["flow"].cpu() / args.scale     # same units as the input
            if o["stiff_on"]:
                ks = o["logk"].exp().cpu()

        for j, i in enumerate(need):
            rec = {"cls": keys[i][0], "episode": keys[i][1], "frame": keys[i][2],
                   "flow": {}}
            part = episode_part(rec, cuts, args.frame_gap)
            if part:
                rec["part"] = part
            for a in arms:
                rec["flow"][a] = flow_metrics_once(preds[a][j:j + 1], gt[j:j + 1],
                                                   args.motion_thresh, at)
                accs[a].add(preds[a][j:j + 1], gt[j:j + 1])
            if ks is not None and "stiffness" in sub:
                k = ks[j].numpy()
                E = sub["stiffness"][j].numpy()
                sel = np.ones(len(k), bool)
                if args.stiff_moving_only:
                    sel = gt[j].norm(dim=-1).numpy() > args.motion_thresh
                    if sel.sum() < 2:          # nothing moved: score everything
                        sel = np.ones(len(k), bool)
                rec["stiffness"] = stiffness_metrics(k[sel], E[sel], args.stiff_align)
                rec["stiffness"]["moving_only"] = bool(args.stiff_moving_only)
                if args.stiff_align != "pair":
                    rec["_k"], rec["_E"] = k[sel].tolist(), E[sel].tolist()
            if ks is not None and "stiffness" not in sub:
                sel = gt[j].norm(dim=-1).numpy() > args.motion_thresh
                if sel.sum() >= 20:
                    pc1_m = sub["pc1"][j].float() / args.scale
                    rec["stiffness_formula"] = stiffness_formula_record(
                        pc1_m, gt[j].float(), ks[j].numpy(), sel, args.knn)
            records.append(rec)
            done.add(keys[i])
            n_pairs += 1

            if not printed_header:
                print(_progress_header(arms, bool(rec.get("stiffness")), focus),
                      flush=True)
                printed_header = True
            print(_progress_row(n_pairs, args.max_pairs, rec, accs, arms, focus),
                  flush=True)
            save()

    return snapshot()



def load_trained(args, dev):
    """The trained two-model network from train.py / stiffflow_split.py, in eval mode.
    It normalises each pair internally, so --scale does not affect it."""
    if not args.trained_ckpt:
        raise SystemExit("--arms includes 'trained' but --trained-ckpt is not set "
                         "(the prefix train.py saved, e.g. ckpt/run)")
    from model.stiffflow_split import JointModel, SplitCfg, load_models
    cfg_path = f"{args.trained_ckpt}_cfg.json"
    if os.path.exists(cfg_path):               # written by train.py: the exact training config
        with open(cfg_path) as fh:
            saved = json.load(fh)
        # cfg.json files written before 2026-12-09 have no motion_encoder: those models encoded
        # [pc1;pc2] in one pass. The weight shapes match either way, so this must not default.
        saved.setdefault("motion_encoder", "concat")
        cfg = SplitCfg(**saved)
        print(f"trained model config from {cfg_path} (--trained-grid-size/-num-iters/-no-ptv3 ignored)")
    else:
        cfg = SplitCfg(use_ptv3=not args.trained_no_ptv3, grid_size=args.trained_grid_size,
                       num_iters=args.trained_num_iters,
                       motion_encoder="concat")    # no cfg.json = older than train.py's cfg dump
    model = JointModel(cfg).to(dev)
    load_models(model, args.trained_ckpt, dev)
    model.use_stiffness = not args.trained_no_stiffness and cfg.stiff_start_step < 10 ** 9
    model.eval()
    return model


def report(out: Dict) -> None:
    c = out["config"]
    print(f"\n=== {c['split']}  ({c['n_pairs']} pairs, {c['num_points']} pts, "
          f"gap {c['frame_gap']}, {c['wall_seconds']:.0f}s) ===")
    at = c.get("acc_thresh", [1e-3, 2e-3])
    l1, l2 = acc_label(at[0]), acc_label(at[1])
    hdr = (f"{'arm':<16}{'EPE (m)':>10}{l1:>9}{l2:>9}{'theta':>8}{'th_mov':>8}"
           f"{'Acc5rel':>9}{'Acc10rel':>10}{'Acc5':>7}{'Acc10':>7}{'degen':>7}")
    print(hdr)
    print("-" * len(hdr))

    def fmt(v, w, p=3):
        return f"{'n/a':>{w}}" if v != v else f"{v:>{w}.{p}f}"

    for a, r in out["flow"].items():
        print(f"{a:<16}{fmt(r['epe'], 10, 5)}{fmt(r.get('acc_t1', float('nan')), 9)}"
              f"{fmt(r.get('acc_t2', float('nan')), 9)}{fmt(r['angle'], 8)}"
              f"{fmt(r['moving']['angle_moving'], 8)}{fmt(r['acc5_rel'], 9)}"
              f"{fmt(r['acc10_rel'], 10)}{fmt(r['acc5'], 7)}{fmt(r['acc10'], 7)}"
              f"{fmt(r['frac_degenerate'], 7)}")

    any_arm = next(iter(out["flow"].values()), None)
    if any_arm:
        m = any_arm["moving"]
        print(f"\n  points: {any_arm['n_points']:,}   moving (>{c['motion_thresh']} m): "
              f"{m['frac']*100:.1f}% of them")
        print("  degen = fraction with zero gt OR zero predicted flow, where the "
              "angle is 0/0.\n          theta counts those as pi/2 (NSFP's "
              "convention); th_mov excludes them.")
        print(f"  {l1}/{l2} = fraction of points with EPE under "
              f"{at[0]*1000:g} mm / {at[1]*1000:g} mm (absolute only).")
        sat = [a for a, r in out["flow"].items() if r["acc5"] > 0.999]
        if sat:
            print("  NOTE: the NSFP-standard Acc5/Acc10 (0.05/0.1 m) are saturated "
                  "for " + ", ".join(sat) + ";\n        they are kept only so the "
                  "numbers stay comparable with the NSFP paper.")
    s = out.get("stiffness")
    if s:
        print(f"\n--- stiffness vs planted Young's modulus "
              f"({s.get('n_pairs')} pairs, align={s.get('align')}) ---")
        for k in ("rmse_log", "rmse_log_raw", "rmse_log_affine", "rmse_rel",
                  "slope", "r2", "spearman", "auc"):
            if k in s:
                sd = s.get(k + "_std")
                tail = f"  (sd {sd:.3f})" if isinstance(sd, float) and math.isfinite(sd) else ""
                print(f"  {k:<16} {s[k]:>9.4f}{tail}")
        print("  rmse_log is in log-Pa, after removing the one unidentifiable "
              "scale factor. It is the number to quote.")
    elif "trained" in out["flow"]:
        print("\n  no stiffness ground truth on this split -- "
              "use --synthetic-root for the stiffness RMSE.")
    sf = out.get("stiffness_formula")
    if sf:
        print(f"\n--- stiffness from the formula k = mu/E_arap, mu = {sf['mu']:g}  "
              f"({sf['n_pairs']} pairs, moving points) ---")
        print("  reference = the formula on the EXACT GT flow (best case for the formula)")
        print(f"  {'estimate':<14}{'spearman':>10}{'±se':>8}{'rmse_log':>10}{'slope':>10}"
              f"{'class_rho':>11}")
        for est in ("trained",):
            if est in sf:
                e = sf[est]
                print(f"  {est:<14}{e['spearman']:>10.3f}{e['spearman_se']:>8.3f}"
                      f"{e['rmse_log']:>10.3f}{e['slope']:>10.2f}"
                      f"{e.get('class_spearman', float('nan')):>11.3f}")
        print("  spearman/rmse_log/slope: per pair, then averaged. rmse_log in ln-units"
              " after one offset.\n  class_rho: rank agreement of per-class median k "
              "with the GT-flow formula.")
        pc = sf.get("per_class_log10k", {})
        if pc:
            print(f"\n  per-class median log10 k (sorted stiff -> soft by GT-flow formula)")
            print(f"  {'class':<28}{'n':>4}{'gt':>8}{'trained':>9}")
            for c, d in sorted(pc.items(), key=lambda kv: -kv[1]["gt"]):
                print(f"  {c:<28}{d['n_pairs']:>4}{d['gt']:>8.2f}"
                      f"{d.get('trained', float('nan')):>9.2f}")

    be = out.get("by_episode")
    if be:
        names = {"all": "all pairs", "fit": "fit frames", "predict": "held-out"}
        print(f"\n--- per recording, EPE in mm (same fit / held-out cut as "
              f"eval_phystwin.py) ---")
        arms = list(out["flow"])
        hdr = f"{'recording':<28}{'part':<12}" + "".join(
            f"{a + ' all':>12}{a + ' mov':>12}" for a in arms)
        print(hdr); print("-" * len(hdr))
        for key in sorted(be):
            for part in ("all", "fit", "predict"):
                if part not in be[key]:
                    continue
                r = be[key][part]
                cells = "".join(f"{fmt(1000 * r[a]['epe'], 12)}"
                                f"{fmt(1000 * r[a]['moving']['epe'], 12)}" for a in arms)
                print(f"{key:<28}{names[part]:<12}{cells}")
        print("  all = every scored point, mov = points that moved more than "
              f"{out['config']['motion_thresh'] * 1000:g} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=("val", "test", "train", "all"))
    ap.add_argument("--protocol", default="object", choices=("object", "temporal"))
    ap.add_argument("--root", default=None)
    ap.add_argument("--synthetic-root", default=None,
                    help="synth_fem.py output dir; enables the stiffness RMSE")
    ap.add_argument("--out", default=None, help="JSON path (default results/<split>.json)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arms", default="zero,trained", help="comma list of: zero, trained")
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="default 32, or every pair when --episodes is given")
    ap.add_argument("--episodes", default=None, metavar="CLS/EP,...",
                    help="score only these recordings, e.g. 043-dog/episode_0,"
                         "123-pipe-cleaner/episode_0 (ignores --split), and report "
                         "each one split into fit / held-out frames like eval_phystwin.py")
    ap.add_argument("--phystwin-cases", default=None, metavar="DIR",
                    help="with --episodes: PhysTwin's data/different_types folder. "
                         "Only the particles PhysTwin modelled are used (drops the "
                         "robot's points in the rope recording)")
    ap.add_argument("--phystwin-near", type=float, default=0.01,
                    help="metres: keep particles this close to the PhysTwin case")
    ap.add_argument("--stride", type=int, default=1,
                    help="with --episodes: use every Nth first frame")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--frame-gap", type=int, default=5)
    ap.add_argument("--scale", type=float, default=100.0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--motion-thresh", type=float, default=1e-3,
                    help="metres; ||gt|| above this counts as moving")
    ap.add_argument("--knn", type=int, default=16, help="kNN graph for the stiffness formula")
    # trained model (train.py); use the same settings it was trained with
    ap.add_argument("--trained-ckpt", default=None,
                    help="prefix of <prefix>_motion.pt / <prefix>_stiffness.pt from train.py")
    ap.add_argument("--trained-grid-size", type=float, default=0.02)
    ap.add_argument("--trained-num-iters", type=int, default=1)
    ap.add_argument("--trained-no-ptv3", action="store_true")
    ap.add_argument("--trained-no-stiffness", action="store_true",
                    help="checkpoint was trained with --no_stiffness")
    # stiffness
    ap.add_argument("--stiff-align", default="pair", choices=("pair", "global", "none"))
    ap.add_argument("--stiff-moving-only", type=int, default=1,
                    help="score stiffness on moving points only, as go_nogo.py does")
    ap.add_argument("--acc-thresh", type=float, nargs=2, default=[1e-3, 2e-3],
                    metavar=("TIGHT", "LOOSE"),
                    help="absolute-only accuracy thresholds in METRES "
                         "(default 0.001 0.002, matched to this dataset). The "
                         "NSFP-standard Acc5/Acc10 at 0.05/0.1 are reported "
                         "alongside regardless, for comparability.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    bad = set(args.arms.split(",")) - set(ARMS)
    if bad:
        raise SystemExit(f"unknown arm(s) {sorted(bad)}; choose from {ARMS}. NSFP is no longer "
                         "run here -- its numbers are in results/nsfp_baseline/.")
    if args.out is None:
        tag = (os.path.basename(args.synthetic_root.rstrip("/")) if args.synthetic_root
               else "episodes" if args.episodes else args.split)
        args.out = os.path.join("results", f"eval_{tag}.json")

    out = evaluate(args)
    report(out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
