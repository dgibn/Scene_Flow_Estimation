#!/usr/bin/env python3
"""Turn one Deform360 recording into a PhysTwin case, ready for optimize_cma.py,
train_warp.py and inference_warp.py.

PhysTwin normally builds its training file (final_data.pkl) from raw RGB-D video with
segmentation, 2D tracking and a generative shape prior. Deform360 already ships the
results of that kind of processing, so this script fills final_data.pkl directly:

    object_points        (T, N, 3)  Deform360's tracked particles (pcd_clean), metres
    object_visibilities  (T, N)     seen by at least one camera
    object_motions_valid (T, N)     same as visibility
    object_colors        (T, N, 3)  grey (Deform360 publishes no particle colours)
    controller_points    (T, 30, 3) the gripper's two finger pads, from robot.npy's pose
                                    (T_worlds) and finger opening (openings)
    controller_mask      (N,)       zeros (no tracked point belongs to the controller)
    surface_points       (S, 3)     samples of the visual hull surface
    interior_points      (I, 3)     points filling the inside of the visual hull

Everything is moved into PhysTwin's convention (table at z = 0, up along -z, as its
configs set reverse_z), with "up" found from the hull's flat underside.

plus calibrate.pkl (camera-to-world, 3 cameras), metadata.json, split.json (Deform360's
own train/test cut, so PhysTwin's "future prediction" frames are the dataset's test
frames), color/<cam>/<frame>.png for PhysTwin's visualisations, and d360_source.json,
which records which Deform360 frame is PhysTwin frame 0 (baselines/PhysTwin/eval_phystwin.py --pred-start).

    python baselines/PhysTwin/d360_to_phystwin.py \
        --episode /scratch/$USER/deform360/processed/043-dog/episode_0 \
        --case d360_dog_ep0 --out <PhysTwin checkout>/data/different_types

--out defaults to ./data/different_types relative to where you run it, i.e. it assumes
you run it from inside a PhysTwin checkout. Pass --out explicitly when running from this
repo, or the case lands inside this repo's own data/ package.

Name cloth cases with "cloth" in them (e.g. d360_wipe_cloth_ep0): PhysTwin picks its
cloth settings from the case name.

It prints checks at the end. The important one is the gripper-to-object distance: it
should stay at about a centimetre or less the whole time the gripper holds the object.
If it is tens of centimetres, the gripper is in a different frame from the particles
and the fit will be meaningless.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import shutil
import tarfile
import tempfile

import numpy as np
from scipy.spatial import cKDTree


def quat_to_R(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_cameras(path):
    """metric_params_refined_undistorted.txt -> {cam_name: 4x4 camera-to-world}.
    Rows: cam_id W H fx fy cx cy k1 k2 p1 p2 cam_name qw qx qy qz tx ty tz, where the
    quaternion and translation map world to camera (COLMAP convention)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            name = p[11]
            qw, qx, qy, qz, tx, ty, tz = map(float, p[12:19])
            w2c = np.eye(4)
            w2c[:3, :3] = quat_to_R(qw, qx, qy, qz)
            w2c[:3, 3] = [tx, ty, tz]
            out[name] = np.linalg.inv(w2c)
    return out


def densify(points, per_pair=3):
    """Add evenly spaced points on the segment between every pair of controller points,
    so the gripper touches more of the object than its few keypoints would."""
    T, C, _ = points.shape
    extra = []
    for i, j in itertools.combinations(range(C), 2):
        for s in np.linspace(0, 1, per_pair + 2)[1:-1]:
            extra.append((1 - s) * points[:, i] + s * points[:, j])
    return np.concatenate([points, np.stack(extra, 1)], 1) if extra else points


def fill_interior(H, n, seed=0, pitch=0.004):
    """Points inside a shell of points, tolerant of holes in the shell.

    A voxel counts as inside if, looking along the six axis directions, it sees the
    shell in at least five of them. A closed-volume fill needs a watertight shell;
    this still works when the shell has gaps, such as an open bottom where the object
    sat on the table."""
    rng = np.random.default_rng(seed)
    lo = H.min(0) - 2 * pitch
    idx = np.floor((H - lo) / pitch).astype(int)
    shell = np.zeros(idx.max(0) + 3, bool)
    shell[tuple(idx.T)] = True
    from scipy import ndimage
    shell = ndimage.binary_dilation(shell)                    # close pinholes
    hits = np.zeros(shell.shape, np.int8)
    for ax in range(3):
        fwd = np.maximum.accumulate(shell, axis=ax)
        bwd = np.flip(np.maximum.accumulate(np.flip(shell, ax), axis=ax), ax)
        hits += fwd.astype(np.int8) + bwd.astype(np.int8)
    inside = (hits >= 5) & ~shell
    pts = (np.argwhere(inside) + 0.5) * pitch + lo
    if len(pts) > n:
        pts = pts[rng.choice(len(pts), n, replace=False)]
    return pts, f"filled from the shell ({1000 * pitch:.0f} mm voxels, {int(inside.sum())} inside)"


def hull_points(path, n_surface=800, n_interior=1500, seed=0):
    import trimesh
    rng = np.random.default_rng(seed)
    g = trimesh.load(path, process=False)
    if isinstance(g, trimesh.Trimesh) and len(g.faces) and g.is_watertight:
        surf = trimesh.sample.sample_surface_even(g, n_surface, seed=seed)[0]
        lo, hi = g.bounds
        pitch = (np.prod(hi - lo) / (3 * n_interior)) ** (1 / 3)
        grid = np.stack(np.meshgrid(*[np.arange(a, b, pitch) for a, b in zip(lo, hi)],
                                    indexing="ij"), -1).reshape(-1, 3)
        inside = grid[g.contains(grid)]
        if len(inside) > n_interior:
            inside = inside[rng.choice(len(inside), n_interior, replace=False)]
        return np.asarray(surf, float), np.asarray(inside, float), "watertight mesh"
    H = np.asarray(g.vertices if hasattr(g, "vertices") else g, float)
    surf = H[rng.choice(len(H), n_surface, replace=False)] if len(H) > n_surface else H
    inside, how = fill_interior(H, n_interior, seed)
    return surf, inside, f"point shell, interior {how}"


def gripper_points(Tw, opening, frames, P, offset=None, seed=0):
    """Finger pads of a parallel gripper from its pose and opening.

    robot.npy's T_worlds is the gripper pose; the fingertips sit `offset` metres
    along the pose's 2nd axis (found from the data unless given), and the two pads
    are opening/2 either side of that point along the closing axis (the 1st or 3rd
    pose axis, whichever puts both pads on the object). Each pad is a small 3x5 grid
    of points, 30 in all, like PhysTwin's hand points."""
    T = len(frames)
    R, p, w = Tw[frames, :3, :3], Tw[frames, :3, 3], np.asarray(opening)[frames]
    look = list(range(0, T, max(1, T // 20)))
    trees = {k: cKDTree(P[k]) for k in look}
    med = lambda pts: float(np.median([np.mean(trees[k].query(np.atleast_2d(pts[k]))[0]) for k in look]))
    if offset is None:
        Ls = np.arange(0.10, 0.30, 0.005)
        offset = float(Ls[int(np.argmin([med(p + L * R[:, :, 1]) for L in Ls]))])
    centre = p + offset * R[:, :, 1]
    score = {}
    for k in (0, 2):
        pads = np.stack([centre + 0.5 * w[:, None] * R[:, :, k],
                         centre - 0.5 * w[:, None] * R[:, :, k]], 1)
        score[k] = med(pads)
    k = min(score, key=score.get)
    m = 2 if k == 0 else 0                                   # across the pad
    pts = []
    for side in (1, -1):
        pad = centre + side * 0.5 * w[:, None] * R[:, :, k]
        for du in (-0.01, 0.0, 0.01):                         # along the finger
            for dv in (-0.008, -0.004, 0.0, 0.004, 0.008):    # across the finger
                pts.append(pad + du * R[:, :, 1] + dv * R[:, :, m])
    return np.stack(pts, 1), dict(offset_m=offset, closing_axis=int(k),
                                  pad_to_object_mm=1000 * score[k])


def find_up(H, cam_centres):
    """Which way is up, from the shape of the visual hull.

    The object rests on a table, so the hull is cut flat on its underside. For each of
    the six axis directions, take the hull points within 5 mm of the far end in that
    direction and measure how flat and wide that slab is; the flattest, widest slab is
    the table side, and up is the opposite direction. The cameras' average direction is
    printed as a second opinion but does not decide."""
    cands = {}
    for ax, name in enumerate("xyz"):
        for sgn in (1, -1):
            d = np.zeros(3)
            d[ax] = sgn
            h = H @ d
            slab = H[h > h.max() - 0.005]
            if len(slab) < 10:
                cands[f"{'+' if sgn > 0 else '-'}{name}"] = (0.0, d)
                continue
            ev = np.sort(np.linalg.eigvalsh(np.cov((slab - slab.mean(0)).T)))
            area = np.sqrt(max(ev[1], 0) * max(ev[2], 0))          # in-plane spread
            cands[f"{'+' if sgn > 0 else '-'}{name}"] = (area * len(slab), d)
    down_name = max(cands, key=lambda k: cands[k][0])
    up = -cands[down_name][1]
    v = cam_centres - H.mean(0)
    cam_bias = (v / np.linalg.norm(v, axis=1, keepdims=True)).mean(0)
    return up, down_name, {k: round(float(v[0]), 6) for k, v in cands.items()}, cam_bias


def to_phystwin_frame(up, table_point):
    """4x4 transform into PhysTwin's convention (configs: reverse_z true): table at
    z = 0 and up along -z, so the object sits at z <= 0, as in PhysTwin's own data."""
    up = up / np.linalg.norm(up)
    z = -up
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.stack([x, y, z])                                    # rows: new axes
    M = np.eye(4)
    M[:3, :3] = Rm
    M[:3, 3] = -Rm @ table_point
    return M


def apply(M, X):
    return X @ M[:3, :3].T + M[:3, 3]


def export_color(cameras_tar, cams, frames, out_dir):
    """First frames of each chosen camera's undistorted.mp4 -> color/<i>/<k>.png.
    Used only by PhysTwin's visualisations, not by the fit."""
    import cv2
    tmp = tempfile.mkdtemp()
    try:
        with tarfile.open(cameras_tar) as t:
            for i, cam in enumerate(cams):
                t.extract(f"{cam}/undistorted.mp4", tmp)
                cap = cv2.VideoCapture(os.path.join(tmp, cam, "undistorted.mp4"))
                os.makedirs(os.path.join(out_dir, "color", str(i)), exist_ok=True)
                f, k = 0, 0
                while k < len(frames):
                    ok, img = cap.read()
                    if not ok:
                        break
                    if f == frames[k]:
                        cv2.imwrite(os.path.join(out_dir, "color", str(i), f"{k}.png"), img)
                        k += 1
                    f += 1
                cap.release()
                print(f"  color: {cam} -> {k} frames")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True, help=".../processed/<class>/episode_<k>")
    ap.add_argument("--case", required=True, help="PhysTwin case name to create")
    ap.add_argument("--out", default="./data/different_types")
    ap.add_argument("--cams", type=int, nargs=3, default=[0, 12, 24],
                    help="indices into metadata['cameras'] for the 3 PhysTwin views")
    ap.add_argument("--start", type=int, default=None, help="default: interaction start")
    ap.add_argument("--end", type=int, default=None, help="default: interaction end")
    ap.add_argument("--max-points", type=int, default=5000)
    ap.add_argument("--tool-offset", type=float, default=None,
                    help="fingertip distance from the gripper pose along its 2nd axis, "
                         "metres (default: found from the data)")
    ap.add_argument("--up", default="auto",
                    help="which way is up: one of +x -x +y -y +z -z; flat (for a rope or "
                         "cloth: the normal of its resting shape, toward the gripper); or auto "
                         "(from the hull's flat underside, unreliable)")
    ap.add_argument("--keep-touched", action="store_true",
                    help="keep only the tracked pieces the gripper touches (drops a second, "
                         "separate group of points, e.g. part of the robot)")
    ap.add_argument("--interior", choices=("auto", "yes", "no"), default="auto",
                    help="fill the object's inside with points; auto = no for cases named "
                         "*cloth* or *rope*, yes otherwise")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ep = args.episode.rstrip("/")
    with open(os.path.join(ep, "metadata.json")) as f:
        md = json.load(f)
    s = md["start_frame"] if args.start is None else args.start
    e = md["end_frame"] if args.end is None else args.end
    frames = list(range(s, e + 1))
    T = len(frames)
    out = os.path.join(args.out, args.case)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- tracked particles
    pcd = os.path.join(ep, "pcd_clean")
    if not os.path.isdir(pcd):
        raise SystemExit(f"{pcd} missing: run  tar -xf {ep}/pcd_clean.tar -C {ep}")
    # pick the particles to keep from the first frame, then load only those, so a
    # recording with many particles does not need gigabytes of memory
    N0 = np.load(os.path.join(pcd, f"{frames[0]:06d}.npz"))["pts"].shape[0]
    keep = np.sort(rng.choice(N0, args.max_points, replace=False)) if N0 > args.max_points else np.arange(N0)
    N = len(keep)
    P = np.empty((T, N, 3), np.float64)
    V = np.empty((T, N), bool)
    for k, t in enumerate(frames):
        d = np.load(os.path.join(pcd, f"{t:06d}.npz"))
        P[k] = d["pts"][keep]
        V[k] = d["visibility_matrix"][keep].astype(bool).any(1)
        del d

    # ---- stray particles: a few tracked points float away from the object (tracking
    # noise). PhysTwin would give them no springs and they would fall on their own, so
    # drop points whose 8th-nearest neighbour is unusually far, in the first frame.
    d8 = cKDTree(P[0]).query(P[0], k=9)[0][:, -1]
    stray = d8 > max(0.01, 4 * np.median(d8))
    if stray.any():
        P, V, keep = P[:, ~stray], V[:, ~stray], keep[~stray]
        N = len(keep)
    n_stray = int(stray.sum())

    # ---- gripper
    r = np.load(os.path.join(ep, "robot", "robot.npy"), allow_pickle=True).item()
    if bool(r.get("bimanual", False)):
        print("  WARNING: bimanual recording; only the first gripper pose is used")
    Tw = np.asarray(r["T_worlds"], np.float64).reshape(-1, 4, 4)
    if Tw.shape[0] <= e:
        raise SystemExit(f"robot.npy has {Tw.shape[0]} frames, need frame {e}")
    ctrl, ginfo = gripper_points(Tw, r["openings"], frames, P, args.tool_offset, args.seed)

    # ---- only the object the gripper is holding: tracked points can include a second,
    # separate piece (for example part of the robot picked up by the segmentation). Split
    # the first frame into pieces of points within 2 cm of each other and keep the
    # pieces that come within 3 cm of the gripper pads.
    n_other = 0
    if args.keep_touched:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        pairs = cKDTree(P[0]).query_pairs(0.02, output_type="ndarray")
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N, N))
        n_comp, lab = connected_components(g, directed=False)
        touch = cKDTree(ctrl[0]).query(P[0])[0] < 0.03
        good = np.isin(lab, np.unique(lab[touch]))
        if good.any() and not good.all():
            n_other = int((~good).sum())
            P, V, keep = P[:, good], V[:, good], keep[good]
            N = len(keep)
        print(f"  pieces in the first frame: {n_comp}; kept the ones touching the gripper, "
              f"dropped {n_other} points")

    # ---- shape
    surface, interior, how = hull_points(os.path.join(ep, "visual_hull_simple_full.ply"), seed=args.seed)
    thin = args.interior == "no" or (args.interior == "auto" and
                                     any(w in args.case for w in ("cloth", "rope")))
    if thin:
        interior, how = np.zeros((0, 3)), "none: thin object (rope or cloth)"

    # ---- orientation: PhysTwin simulates gravity and a table in its own convention
    c2w_all = read_cameras(os.path.join(ep, "metric_params_refined_undistorted.txt"))
    import trimesh
    _g = trimesh.load(os.path.join(ep, "visual_hull_simple_full.ply"), process=False)
    H_all = np.asarray(_g.vertices, float)
    cam_c = np.array([m[:3, 3] for m in c2w_all.values()])
    up, down_name, scores, cam_bias = find_up(H_all, cam_c)
    if args.up == "flat":
        # A rope or cloth lies flat on the table before the robot touches it, so up is
        # the direction its resting points spread least in, pointing toward the gripper.
        rest0 = np.load(os.path.join(pcd, "000000.npz"))["pts"][keep].astype(np.float64)
        w_, v_ = np.linalg.eigh(np.cov((rest0 - rest0.mean(0)).T))
        up = v_[:, 0]
        if (ctrl.reshape(-1, 3).mean(0) - rest0.mean(0)) @ up < 0:
            up = -up
        down_name = f"flat resting shape, {np.degrees(np.arccos(abs(up[1]))):.0f} degrees from the y axis"
    elif args.up != "auto":
        up = np.zeros(3)
        up["xyz".index(args.up[1])] = 1.0 if args.up[0] == "+" else -1.0
    # The table is where the object rests before the robot touches it: the lowest tracked
    # particle in the take's first frame (the interaction window may start mid-lift).
    rest = np.load(os.path.join(pcd, "000000.npz"))["pts"][keep].astype(np.float64)
    lowest = min(float((rest @ up).min()), float((P[0] @ up).min()))
    M = to_phystwin_frame(up, up * lowest)
    P = apply(M, P)
    ctrl = apply(M, ctrl)
    surface, interior = apply(M, surface), apply(M, interior)
    # The hull is rougher than the tracked particles (it can bulge or fill concave gaps),
    # so keep only shape points close to the particles and not below the table.
    near0 = cKDTree(P[0])
    def clean(X, r):
        if not len(X):
            return X
        return X[(near0.query(X)[0] < r) & (X[:, 2] <= 0.0)]
    n_s, n_i = len(surface), len(interior)
    surface, interior = clean(surface, 0.02), clean(interior, 0.04)
    how += f"; kept {len(surface)}/{n_s} surface and {len(interior)}/{n_i} interior near the particles"

    final = dict(
        controller_mask=np.zeros(N, np.int64),
        controller_points=ctrl,
        object_points=P,
        object_colors=np.full((T, N, 3), 0.5),
        object_visibilities=V,
        object_motions_valid=V.copy(),
        surface_points=surface,
        interior_points=interior,
    )
    with open(os.path.join(out, "final_data.pkl"), "wb") as f:
        pickle.dump(final, f)

    # ---- cameras, metadata, split
    names = md["cameras"]
    cams = [names[i] for i in args.cams]
    missing = [c for c in cams if c not in c2w_all]
    if missing:
        raise SystemExit(f"no calibration for {missing}; pick other --cams")
    with open(os.path.join(out, "calibrate.pkl"), "wb") as f:
        pickle.dump([M @ c2w_all[c] for c in cams], f)            # cameras in the same frame
    with open(os.path.join(out, "metadata.json"), "w") as f:
        json.dump(dict(intrinsics=[md["intrinsics"][i] for i in args.cams], serial_numbers=cams,
                       fps=md.get("fps", 30), WH=md["WH"], frame_num=T,
                       start_step=s, end_step=e), f)
    with open(os.path.join(ep, "split.json")) as f:
        dsplit = json.load(f)
    cut = min(max(int(dsplit["test"][0]) - s, 2), T - 1)     # Deform360's own test frames
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"frame_len": T, "train": [0, cut], "test": [cut, T]}, f)
    with open(os.path.join(out, "d360_source.json"), "w") as f:
        json.dump(dict(episode=ep, start_frame=s, end_frame=e, particles_kept=int(N),
                       particles_total=int(N0), train_frames=cut, cams=cams,
                       up=up.tolist(), to_phystwin=M.tolist()), f, indent=1)

    if not args.no_color:
        try:
            export_color(os.path.join(ep, "cameras.tar"), cams, frames, out)
        except Exception as err:                          # visualisation only
            print(f"  color export skipped ({type(err).__name__}: {err})")

    # ---- checks
    tree = [cKDTree(P[k]) for k in (0, T // 2, T - 1)]
    near = [float(np.min(tr.query(ctrl[k])[0])) for tr, k in zip(tree, (0, T // 2, T - 1))]
    moved = np.linalg.norm(P[-1] - P[0], axis=1)
    hull_gap = float(np.median(cKDTree(surface).query(P[0])[0])) if len(surface) else float("nan")
    print(f"\nwrote {out}")
    print(f"  frames {s}..{e} ({T}), train {cut} / test {T - cut} (Deform360's split)")
    print(f"  particles {N} of {N0} ({n_stray} stray ones dropped), visible on average {V.mean():.0%}")
    print(f"  gripper: {ctrl.shape[1]} pad points, fingertips {100 * ginfo['offset_m']:.1f} cm "
          f"along the pose's 2nd axis, closing along axis {ginfo['closing_axis'] + 1}, "
          f"pads to object (median) {ginfo['pad_to_object_mm']:.1f} mm")
    print(f"  shape: {len(surface)} surface, {len(interior)} interior ({how})")
    print(f"  gripper-to-object distance at start / middle / end: "
          + " / ".join(f"{1000 * d:.1f} mm" for d in near))
    print(f"  particles to hull surface, median: {1000 * hull_gap:.1f} mm")
    print(f"  up: {np.round(up, 3).tolist()} (table side {down_name}; flat-slab scores {scores}; "
          f"cameras lean {np.round(cam_bias, 2).tolist()})")
    print(f"  in PhysTwin's frame, object height {-1000 * P[0][:, 2].min():.0f} mm above the table "
          f"(99% of points below {-1000 * np.percentile(P[0][:, 2], 1):.0f} mm), "
          f"lowest point {1000 * P[0][:, 2].max():.1f} mm (at rest before the robot: "
          f"{1000 * apply(M, rest)[:, 2].max():.1f} mm); gripper height "
          f"{-1000 * ctrl[:, :, 2].mean():.0f} mm (should be above 0)")
    print(f"  particle motion over the window: median {1000 * np.median(moved):.1f} mm, "
          f"max {1000 * moved.max():.1f} mm")
    if min(near) > 0.03:
        print("  WARNING: the gripper never comes within 3 cm of the object. Check that "
              "robot.npy 'actions' are in the same frame as the particles before fitting.")


if __name__ == "__main__":
    main()
