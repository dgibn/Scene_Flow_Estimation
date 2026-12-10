#!/usr/bin/env python3
"""Sanity check: does k = mu / E_arap recover anything, on REAL Deform360?

Real Deform360 has no per-point stiffness label, so nothing here is scored
against ground truth. What it does instead, using the dataset's EXACT flow
(pts[t+gap] - pts[t], row i is the same tracked particle):

  A. rigid null      -- apply a random rotation+translation; E_arap must be ~0.
                        Sets the numerical floor the real signal has to clear.
  B. dynamic range   -- distribution of E_arap over moving points, and what
                        fraction is indistinguishable from the rigid null.
  C. temporal consistency -- within one episode, k from two DISJOINT frame pairs
                        on the same particles. Spearman. This is the real test:
                        a per-point quantity that does not repeat on the same
                        object minutes apart is measuring noise, not material.
  D. spatial coherence    -- rank correlation of k_i with the mean k of its
                        neighbours. Noise ~ 0; a real field is high.
  E. class ordering       -- median log E per class over episodes.

Reads episode dirs directly with numpy (no dataloader subsampling), so row i
stays the same particle throughout.
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

MU = 0.01  # same constant as eval_flow.MU (was lam_logk / lam_arap of the removed StiffnessMLP)


def arap_residual(P0, P1, nbr):
    """Per-point relative ARAP residual between two clouds (same rows).

    E_i = min_R mean_j ||(q_j-q_i) - R(p_j-p_i)||^2 / sum_j ||p_j-p_i||^2
    Scale-free (it is a strain), matching go_nogo.bending's normalisation.
    """
    A = P0[nbr] - P0[:, None]
    B = P1[nbr] - P1[:, None]
    H = np.einsum("nki,nkj->nij", A, B)
    U, _, Vt = np.linalg.svd(H)
    V = Vt.transpose(0, 2, 1)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", V, U.transpose(0, 2, 1))))
    d[d == 0] = 1.0
    D = np.zeros_like(H)
    D[:, 0, 0] = D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    R = V @ D @ U.transpose(0, 2, 1)
    res = B - np.einsum("nij,nkj->nki", R, A)
    return (res ** 2).sum((1, 2)) / ((A ** 2).sum((1, 2)) + 1e-30)


def load_frames(edir, frames):
    return {t: np.load(os.path.join(edir, "pcd_clean", f"{t:06d}.npz"))["pts"].astype(np.float64)
            for t in frames}


def knn(P, k):
    _, nbr = cKDTree(P).query(P, k=k + 1)
    return nbr[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch/gupta.divyam/deform360_processed/processed")
    ap.add_argument("--classes", nargs="*", default=[
        "005-thread", "010-orange-cloth", "046-sponge", "062-banana",
        "063-flower", "090-sloth", "117-bubble-wrap-cloth",
        "118-envelope-cloth", "129-pack-coaster-cloth"])
    ap.add_argument("--episodes-per-class", type=int, default=2)
    ap.add_argument("--gap", type=int, default=5)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--motion-thresh", type=float, default=0.001)  # 1 mm, as eval_flow
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"root={args.root}  gap={args.gap}  knn={args.k}  "
          f"motion>{args.motion_thresh*1000:.0f}mm  mu={MU}\n")

    # ---------------- A. rigid null -------------------------------------
    ep0 = sorted(glob.glob(os.path.join(args.root, args.classes[0], "episode_*")))[0]
    md = json.load(open(os.path.join(ep0, "metadata.json")))
    t0 = md["start_frame"]
    P = load_frames(ep0, [t0])[t0]
    nbr = knn(P, args.k)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    P_rigid = P @ Q.T + rng.normal(size=3) * 0.1
    E_null = arap_residual(P, P_rigid, nbr)
    print("A. RIGID NULL (exact rotation+translation of a real cloud)")
    print(f"   E_arap  median {np.median(E_null):.3e}   p99 {np.percentile(E_null,99):.3e}"
          f"   max {E_null.max():.3e}")
    floor = float(np.percentile(E_null, 99))
    print(f"   -> numerical floor (p99) = {floor:.3e}\n")

    # ---------------- walk episodes --------------------------------------
    rows, per_class = [], {}
    for cls in args.classes:
        eps = sorted(glob.glob(os.path.join(args.root, cls, "episode_*")))[:args.episodes_per_class]
        for edir in eps:
            md = json.load(open(os.path.join(edir, "metadata.json")))
            s, e = md["start_frame"], md["end_frame"]
            n = e - s + 1
            if n < 4 * args.gap + 2:
                continue
            # two DISJOINT frame pairs, one early one late
            a0 = s + n // 4
            b0 = s + (3 * n) // 4
            want = [a0, a0 + args.gap, b0, b0 + args.gap]
            if want[-1] > e:
                continue
            try:
                F = load_frames(edir, want)
            except FileNotFoundError:
                continue
            if len({v.shape for v in F.values()}) != 1:
                continue
            Pa, Pb = F[a0], F[b0]
            nbr_a, nbr_b = knn(Pa, args.k), knn(Pb, args.k)
            Ea = arap_residual(Pa, F[a0 + args.gap], nbr_a)
            Eb = arap_residual(Pb, F[b0 + args.gap], nbr_b)
            mov_a = np.linalg.norm(F[a0 + args.gap] - Pa, axis=1) > args.motion_thresh
            mov_b = np.linalg.norm(F[b0 + args.gap] - Pb, axis=1) > args.motion_thresh
            both = mov_a & mov_b
            ka, kb = MU / (Ea + 1e-30), MU / (Eb + 1e-30)

            # C. temporal consistency on particles moving in BOTH windows
            rho_t = spearmanr(ka[both], kb[both]).statistic if both.sum() > 20 else np.nan
            # D. spatial coherence of k on the early window
            lk = np.log(ka + 1e-30)
            nb_mean = lk[nbr_a].mean(1)
            rho_s = spearmanr(lk[mov_a], nb_mean[mov_a]).statistic if mov_a.sum() > 20 else np.nan
            # B. how much of the moving signal clears the rigid floor
            above = float((Ea[mov_a] > floor).mean()) if mov_a.sum() else np.nan

            rows.append(dict(cls=cls, ep=os.path.basename(edir), n=len(Pa),
                             mov=float(mov_a.mean()), both=int(both.sum()),
                             above=above, rho_t=rho_t, rho_s=rho_s,
                             medE=float(np.median(Ea[mov_a])) if mov_a.sum() else np.nan))
            per_class.setdefault(cls, []).append(rows[-1]["medE"])

    # ---------------- report ---------------------------------------------
    print("B/C/D. PER EPISODE  (gap %d, exact GT flow)" % args.gap)
    print(f"{'class':24s} {'episode':11s} {'N':>6s} {'moving':>7s} {'>floor':>7s} "
          f"{'medE':>10s} {'rho_time':>9s} {'rho_space':>10s}")
    for r in rows:
        print(f"{r['cls']:24s} {r['ep']:11s} {r['n']:6d} {r['mov']:7.1%} {r['above']:7.1%} "
              f"{r['medE']:10.3e} {r['rho_t']:9.3f} {r['rho_s']:10.3f}")

    rt = np.array([r["rho_t"] for r in rows], float)
    rs = np.array([r["rho_s"] for r in rows], float)
    ab = np.array([r["above"] for r in rows], float)
    print(f"\n   mean fraction above rigid floor : {np.nanmean(ab):.1%}")
    print(f"   mean rho_time  (k repeats on the same particles) : {np.nanmean(rt):+.3f} "
          f"(sd {np.nanstd(rt):.3f}, n={np.isfinite(rt).sum()})")
    print(f"   mean rho_space (k agrees with its neighbours)    : {np.nanmean(rs):+.3f} "
          f"(sd {np.nanstd(rs):.3f})")

    print("\nE. CLASS ORDERING  (median E_arap over moving points; LOW E = stiff)")
    order = sorted(per_class.items(), key=lambda kv: np.nanmedian(kv[1]))
    for cls, v in order:
        print(f"   {cls:26s} medE {np.nanmedian(v):.3e}   k={MU/np.nanmedian(v):10.3f}")


if __name__ == "__main__":
    main()
