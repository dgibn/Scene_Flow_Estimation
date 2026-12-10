#!/usr/bin/env python3
"""Week 4 go/no-go: is there enough signal in the motion to recover stiffness?

For every synthetic episode, measure how much each particle's neighbourhood
bends between frames instead of just rotating (the as-rigid-as-possible
residual, the same quantity the method's rigidity penalty uses), average it over
the interaction, and call low bending "stiff". Then compare with the planted
stiffness.

This is also the proposal's "stiffness straight from how much each region bends"
baseline. Run it on the true motion first (an upper bound: is the signal there
at all), then with --noise to mimic flow estimation error.

Only particles that actually moved are scored: a region that never moves gives
no evidence either way, for this check or for the method.

    python tests/go_nogo.py --root data/synthetic_data
    python tests/go_nogo.py --root data/synthetic_data --noise 0.001 --gap 3

Scores are reported per episode and pooled per object (a particle counts as
soft if it bent a lot in any episode; synthetic particles are the same across
an object's episodes). Verdict: GO if the pooled mean AUC (soft vs stiff, over
objects with two stiffness levels) is at least --go (0.75 by default).
AUC 0.5 is chance, 1.0 is perfect.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr


def load_episode(edir):
    with open(os.path.join(edir, "metadata.json")) as f:
        md = json.load(f)
    s, e = md["start_frame"], md["end_frame"]
    P = np.stack([np.load(os.path.join(edir, "pcd_clean", f"{t:06d}.npz"))["pts"]
                  for t in range(s, e + 1)]).astype(np.float64)
    st = np.load(os.path.join(edir, "stiffness.npz"))
    return md, P, st["E"].astype(np.float64)


def bending(P, k=12, gap=1, ref="start"):
    """Mean as-rigid-as-possible residual per particle over the sequence.

    For particle i with neighbours j (found in the first frame), fit the best
    rotation taking the offsets p_j - p_i at time t to those at t + gap, and
    keep what the rotation cannot explain, relative to the neighbourhood size.
    """
    _, nbr = cKDTree(P[0]).query(P[0], k=k + 1)
    nbr = nbr[:, 1:]
    total = np.zeros(P.shape[1])
    count = 0
    for t in range(0, len(P) - gap, gap):
        s = 0 if ref == "start" else t                # compare to the rest shape, or frame to frame
        A = P[s][nbr] - P[s][:, None]                 # (N,k,3)
        B = P[t + gap][nbr] - P[t + gap][:, None]
        H = np.einsum("nki,nkj->nij", A, B)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", Vt.transpose(0, 2, 1),
                                            U.transpose(0, 2, 1))))
        D = np.zeros_like(H)
        D[:, 0, 0] = D[:, 1, 1] = 1.0
        D[:, 2, 2] = d
        R = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)    # maps A to B
        res = B - np.einsum("nij,nkj->nki", R, A)
        total += (res ** 2).sum((1, 2)) / ((A ** 2).sum((1, 2)) + 1e-12)
        count += 1
    return total / max(count, 1)


def auc(score, positive):
    """Probability a random positive outscores a random negative (ties count half)."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_data"))
    ap.add_argument("--classes", help="comma-separated (default: all under root)")
    ap.add_argument("--k", type=int, default=12, help="neighbours per particle")
    ap.add_argument("--gap", type=int, default=1, help="frames between compared clouds")
    ap.add_argument("--ref", choices=("start", "pair"), default="start",
                    help="start: bending relative to the first frame of the interaction "
                         "(signal grows, noise does not); pair: frame t vs t + gap")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="std of Gaussian noise added to positions, metres")
    ap.add_argument("--moved-mm", type=float, default=2.0,
                    help="score only particles that moved at least this far")
    ap.add_argument("--go", type=float, default=0.75, help="AUC needed for GO")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    classes = args.classes.split(",") if args.classes else sorted(
        os.path.basename(c) for c in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(c))

    print(f"{'episode':34s} {'action':22s} {'moved':>6s} {'spearman':>9s} {'AUC':>6s}")
    aucs, obj_aucs = [], []
    for cls in classes:
        pooled, pooled_moved, E_obj = None, None, None
        for edir in sorted(glob.glob(os.path.join(args.root, cls, "episode_*")),
                           key=lambda p: int(p.rsplit("_", 1)[1])):
            md, P, E = load_episode(edir)
            if args.noise > 0:
                P = P + rng.normal(0, args.noise, P.shape)
            moved = np.linalg.norm(P - P[:1], axis=2).max(0) > args.moved_mm / 1000
            name = f"{cls}/{os.path.basename(edir)}"
            if np.ptp(np.log(E)) < 1e-6:
                print(f"{name:34s} {md['action']:22s} {moved.mean():6.0%} {'n/a':>9s} {'n/a':>6s}"
                      "   (uniform stiffness: nothing to find)")
                continue
            bend = bending(P, args.k, args.gap, args.ref)
            score = -np.log(bend + 1e-12)                  # higher = stiffer
            if pooled is None or len(pooled) != len(bend):
                pooled, pooled_moved, E_obj = np.zeros_like(bend), np.zeros(len(bend), bool), E
            # object level: a particle is as soft as the most it ever bent
            pooled = np.maximum(pooled, np.where(moved, bend, 0.0))
            pooled_moved |= moved
            if moved.sum() < 20:
                print(f"{name:34s} {md['action']:22s} {moved.mean():6.0%}   too little motion")
                continue
            if np.ptp(np.log(E[moved])) < 1e-6:
                print(f"{name:34s} {md['action']:22s} {moved.mean():6.0%}   "
                      "only one stiffness level moved")
                continue
            rho = spearmanr(score[moved], np.log(E[moved])).statistic
            levels = np.unique(np.round(np.log10(E), 3))
            a = np.nan
            if len(levels) == 2:
                a = auc(score[moved], np.log10(E[moved]) > levels.mean())
                if not np.isnan(a):
                    aucs.append(a)
            print(f"{name:34s} {md['action']:22s} {moved.mean():6.0%} {rho:9.2f} "
                  f"{'' if np.isnan(a) else f'{a:6.2f}':>6s}")
        if pooled is not None and pooled_moved.sum() >= 20 and np.ptp(np.log(E_obj)) > 1e-6:
            s = -np.log(pooled[pooled_moved] + 1e-12)
            lv = np.unique(np.round(np.log10(E_obj), 3))
            rho = spearmanr(s, np.log(E_obj[pooled_moved])).statistic
            a = auc(s, np.log10(E_obj[pooled_moved]) > lv.mean()) if len(lv) == 2 else np.nan
            if not np.isnan(a):
                obj_aucs.append(a)
            print(f"{cls + ' (all episodes)':34s} {'':22s} {pooled_moved.mean():6.0%} {rho:9.2f} "
                  f"{'' if np.isnan(a) else f'{a:6.2f}':>6s}")

    if aucs:
        print(f"\nmean AUC, single episodes:   {np.mean(aucs):.2f}  ({len(aucs)} episodes)")
    if obj_aucs:
        m = float(np.mean(obj_aucs))
        print(f"mean AUC, pooled per object: {m:.2f}  ({len(obj_aucs)} objects)  "
              f"noise {1000 * args.noise:.1f} mm, gap {args.gap}, ref {args.ref}")
        print("GO" if m >= args.go else "NO-GO", f"(threshold {args.go}, on the pooled number)")
    elif not aucs:
        print("\nno two-level episodes found to score")


if __name__ == "__main__":
    main()
