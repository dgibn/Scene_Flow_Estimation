#!/usr/bin/env python3
"""Score PhysTwin on Deform360 with the team's metrics (eval_flow.py).

PhysTwin is not a scene flow method: it fits a spring-mass model to ONE recording
and simulates it. To compare it with the other methods, this script turns its
simulated motion into scene flow on Deform360's tracked points and scores it the
same way eval_flow.py scores everything else:

    for each frame pair (t, t + gap) in the interaction window:
        pc1  = tracked points at frame t (sampled like the loader)
        gt   = their true motion to frame t + gap
        pred = motion of the nearest PhysTwin vertices between t and t + gap,
               interpolated to each tracked point (inverse-distance, k nearest)

Run from the Scene_Flow_Estimation folder (it imports eval_flow.py):

    # 1. check the pipeline first: uses the tracked points as the "prediction",
    #    so the error must come out ~0
    python eval_phystwin.py --root /path/to/processed --episode 043-dog/episode_0 --sanity

    # 2. real run: PhysTwin's simulated vertex positions, one row per frame
    python eval_phystwin.py --root /path/to/processed --episode 043-dog/episode_0 \
        --pred phystwin_vertices.npy \
        --source data/different_types/d360_dog_ep0/d360_source.json

--pred is a (T, V, 3) array of PhysTwin vertex positions in metres, in the same
world frame as Deform360 (true if the PhysTwin case was built from Deform360's
camera calibration), where row 0 is Deform360 frame --pred-start. A .pkl from
PhysTwin also works if it holds such an array; the script prints what it finds.

Writes results/phystwin_<class>_<episode>.json and prints the numbers next to the
zero-motion baseline, with the same cutoffs as eval_flow.py.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle

import sys
import types

import numpy as np
import torch
from scipy.spatial import cKDTree

try:
    from eval_flow import FlowAccumulator
except ImportError:
    # eval_flow.py imports joint_nsfp (and through it pytorch3d) at the top, but the
    # metric code used here needs neither, so a machine without pytorch3d still works.
    sys.modules["joint_nsfp"] = types.ModuleType("joint_nsfp")
    from eval_flow import FlowAccumulator


def load_pred(path):
    """(T, V, 3) float array from a .npy, or from a .pkl holding one."""
    if path.endswith(".npy"):
        a = np.load(path)
    else:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, np.ndarray):
            a = obj
        elif isinstance(obj, dict):
            print("keys in", path, ":", {k: getattr(v, "shape", type(v).__name__)
                                          for k, v in obj.items()})
            cands = [np.asarray(v) for v in obj.values()
                     if hasattr(v, "shape") and np.asarray(v).ndim == 3
                     and np.asarray(v).shape[-1] == 3]
            if not cands:
                raise SystemExit("no (T, V, 3) array in that pickle: save the simulated "
                                 "vertices per frame with np.save and pass the .npy")
            a = max(cands, key=lambda x: x.shape[0])
            print(f"using the (T, V, 3) array of shape {a.shape}")
        else:
            raise SystemExit(f"unexpected object in {path}: {type(obj).__name__}")
    a = np.asarray(a, np.float64)
    if a.ndim != 3 or a.shape[-1] != 3:
        raise SystemExit(f"--pred must be (T, V, 3), got {a.shape}")
    return a


def interp_flow(query, verts_t, verts_t2, k=4):
    """Motion at `query` points, from the motion of the k nearest vertices (1/d weights)."""
    d, j = cKDTree(verts_t).query(query, k=k)
    if k == 1:
        d, j = d[:, None], j[:, None]
    w = 1.0 / np.maximum(d, 1e-6)
    w /= w.sum(1, keepdims=True)
    return ((verts_t2 - verts_t)[j] * w[..., None]).sum(1)


def score_by_id(args, pred_d360):
    """Compare each fitted particle's simulated motion with its own true motion.

    PhysTwin's vertices start with the tracked particles from final_data.pkl, in the
    same order, so vertex i and particle i are the same point. Done in PhysTwin's frame
    (distances do not depend on the frame), with the case's own frames."""
    if not args.source:
        raise SystemExit("--match id needs --source")
    case_dir = os.path.dirname(os.path.abspath(args.source))
    with open(args.source) as f:
        src = json.load(f)
    with open(os.path.join(case_dir, "final_data.pkl"), "rb") as f:
        gt_all = np.asarray(pickle.load(f)["object_points"], np.float64)
    M = np.asarray(src["to_phystwin"], float)
    pred = pred_d360 @ M[:3, :3].T + M[:3, 3]                     # back into PhysTwin's frame
    T, N = min(len(pred), len(gt_all)), gt_all.shape[1]
    pred = pred[:T, :N]
    gt_all = gt_all[:T]
    cut = int(src["train_frames"])
    at = tuple(args.acc_thresh)
    parts = ("all", "fit", "predict")
    accs = {(a, part): FlowAccumulator(args.motion_thresh, at)
            for a in ("zero", "phystwin") for part in parts}
    count = {part: 0 for part in parts}
    rng = np.random.default_rng(args.seed)
    for k in range(0, T - args.frame_gap, args.stride):
        i = rng.choice(N, args.num_points, replace=N < args.num_points)
        gt = torch.from_numpy((gt_all[k + args.frame_gap, i] - gt_all[k, i])[None]).float()
        f = torch.from_numpy((pred[k + args.frame_gap, i] - pred[k, i])[None]).float()
        for part in ("all", "fit" if k + args.frame_gap < cut else "predict"):
            accs[("phystwin", part)].add(f, gt)
            accs[("zero", part)].add(torch.zeros_like(gt), gt)
            count[part] += 1
    res = {part: {a: accs[(a, part)].result() for a in ("zero", "phystwin")}
           for part in parts if count[part]}
    cls, ep = args.episode.split("/")[:2]
    out = args.out or os.path.join("results", f"phystwin_{cls}_{ep}_byid.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(dict(episode=args.episode, match="id", pairs=count, train_frames=cut,
                       particles=int(N), config=vars(args), flow=res), f, indent=1)
    names = {"all": "all frame pairs", "fit": "frames PhysTwin was fitted on",
             "predict": "held-out frames PhysTwin had to predict"}
    print(f"\n{args.episode}: each of the {N} fitted particles vs its own simulated motion, gap {args.frame_gap}")
    for part, rr in res.items():
        print(f"\n  {names[part]} ({count[part]} pairs)")
        print(f"  {'arm':<10}{'EPE (mm)':>10}{'moving EPE (mm)':>17}{'<1mm':>8}{'<2mm':>8}")
        for a, r in rr.items():
            print(f"  {a:<10}{1000 * r['epe']:>10.3f}{1000 * r['moving']['epe']:>17.3f}"
                  f"{r.get('acc_t1', float('nan')):>8.3f}{r.get('acc_t2', float('nan')):>8.3f}")
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help=".../deform360_processed/processed")
    ap.add_argument("--episode", required=True, help="e.g. 043-dog/episode_0")
    ap.add_argument("--pred", help="PhysTwin vertices per frame, (T, V, 3) .npy or .pkl")
    ap.add_argument("--pred-start", type=int, default=None,
                    help="Deform360 frame of --pred row 0 (default: from --source, else "
                         "the interaction start)")
    ap.add_argument("--source", default=None,
                    help="d360_source.json written by d360_to_phystwin.py: maps PhysTwin's "
                         "frame back to Deform360's and gives the first frame")
    ap.add_argument("--sanity", action="store_true",
                    help="use the tracked points as the prediction; error should be ~0")
    ap.add_argument("--match", choices=("nearest", "id"), default="nearest",
                    help="nearest: each tracked point takes the motion of the PhysTwin vertices "
                         "nearest to it at that frame (scene-flow style); id: PhysTwin's first N "
                         "vertices ARE the N tracked particles it was fitted to, so compare each "
                         "particle's own simulated motion with its true motion (PhysTwin's own "
                         "tracking comparison; needs --source)")
    ap.add_argument("--near", type=float, default=0.02,
                    help="score only tracked particles within this distance (m) of PhysTwin's "
                         "vertices in the first frame: drops points the conversion left out, "
                         "such as robot points removed with --keep-touched (0 = all)")
    ap.add_argument("--frame-gap", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1, help="score every k-th pair")
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--motion-thresh", type=float, default=1e-3)
    ap.add_argument("--acc-thresh", type=float, nargs=2, default=[1e-3, 2e-3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.sanity and not args.pred:
        raise SystemExit("give --pred (PhysTwin output) or --sanity")

    edir = os.path.join(args.root, args.episode)
    with open(os.path.join(edir, "metadata.json")) as f:
        md = json.load(f)
    start, end = int(md["start_frame"]), int(md["end_frame"])
    frame = lambda t: np.load(os.path.join(edir, "pcd_clean", f"{t:06d}.npz"))["pts"].astype(np.float64)

    if args.sanity:
        p0 = args.pred_start if args.pred_start is not None else start
        pred = np.stack([frame(t) for t in range(p0, end + 1)])
        print(f"sanity mode: tracked points stand in for PhysTwin ({pred.shape[1]} vertices)")
    else:
        pred = load_pred(args.pred)
        p0 = args.pred_start if args.pred_start is not None else start
        if args.source:
            with open(args.source) as f:
                src = json.load(f)
            if args.pred_start is None:
                p0 = int(src["start_frame"])
            M = np.asarray(src["to_phystwin"], float)
            Minv = np.linalg.inv(M)                            # PhysTwin frame -> Deform360
            pred = pred @ Minv[:3, :3].T + Minv[:3, 3]
            print(f"mapped PhysTwin output back to Deform360's frame; row 0 = frame {p0}")
        else:
            print("no --source given: assuming --pred is already in Deform360's frame")
    p_end = p0 + len(pred) - 1

    lo, hi = max(start, p0), min(end, p_end) - args.frame_gap
    if hi < lo:
        raise SystemExit(f"no frame pairs: window {start}..{end}, PhysTwin covers "
                         f"{p0}..{p_end}, gap {args.frame_gap}")
    if args.match == "id":
        return score_by_id(args, pred)

    # which tracked particles PhysTwin was fitted to
    first = frame(max(start, p0))
    if args.near > 0 and not args.sanity:
        use = cKDTree(pred[max(start, p0) - p0]).query(first)[0] < args.near
        print(f"scoring {use.sum()} of {len(use)} tracked particles "
              f"(within {1000 * args.near:.0f} mm of PhysTwin's object)")
    else:
        use = np.ones(len(first), bool)
    idx_all = np.where(use)[0]

    # frames PhysTwin trained on vs frames it had to predict (Deform360's own test cut)
    cut = None
    if args.source and not args.sanity:
        cut = p0 + int(src["train_frames"])
    at = tuple(args.acc_thresh)
    parts = ("all", "fit", "predict") if cut is not None else ("all",)
    accs = {(a, part): FlowAccumulator(args.motion_thresh, at)
            for a in ("zero", "phystwin") for part in parts}
    count = {part: 0 for part in parts}
    rng = np.random.default_rng(args.seed)
    for t in range(lo, hi + 1, args.stride):
        p1, p2 = frame(t)[idx_all], frame(t + args.frame_gap)[idx_all]
        n = p1.shape[0]
        i1 = rng.choice(n, args.num_points, replace=n < args.num_points)
        q = p1[i1]
        gt = torch.from_numpy((p2[i1] - p1[i1])[None]).float()
        f = torch.from_numpy(interp_flow(q, pred[t - p0], pred[t + args.frame_gap - p0], args.knn)[None]).float()
        here = ["all"] + ([] if cut is None else ["fit" if t + args.frame_gap < cut else "predict"])
        for part in here:
            accs[("phystwin", part)].add(f, gt)
            accs[("zero", part)].add(torch.zeros_like(gt), gt)
            count[part] += 1
    n_pairs = count["all"]

    res = {part: {a: accs[(a, part)].result() for a in ("zero", "phystwin")}
           for part in parts if count[part]}
    cls, ep = args.episode.split("/")[:2]
    out = args.out or os.path.join("results", f"phystwin_{cls}_{ep}{'_sanity' if args.sanity else ''}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(dict(episode=args.episode, pairs=count, frames=[lo, hi + args.frame_gap],
                       train_cut=cut, particles_scored=int(use.sum()), config=vars(args),
                       flow=res), f, indent=1)

    print(f"\n{args.episode}: {n_pairs} pairs, frames {lo}..{hi + args.frame_gap}, gap {args.frame_gap}")
    names = {"all": "all frame pairs", "fit": "frames PhysTwin was fitted on",
             "predict": "held-out frames PhysTwin had to predict"}
    for part, rr in res.items():
        print(f"\n  {names[part]} ({count[part]} pairs)")
        print(f"  {'arm':<10}{'EPE (mm)':>10}{'moving EPE (mm)':>17}{'<1mm':>8}{'<2mm':>8}")
        for a, r in rr.items():
            print(f"  {a:<10}{1000 * r['epe']:>10.3f}{1000 * r['moving']['epe']:>17.3f}"
                  f"{r.get('acc_t1', float('nan')):>8.3f}{r.get('acc_t2', float('nan')):>8.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
