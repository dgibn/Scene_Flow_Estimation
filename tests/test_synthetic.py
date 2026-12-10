#!/usr/bin/env python3
"""Check that generated synthetic data is valid before anyone trains on it.

    python tests/test_synthetic.py --root data/synthetic_data          # every episode
    python tests/test_synthetic.py --root data/synthetic_data --quick  # first episode per object

File checks (numpy only, run anywhere):
    layout     every episode has pcd_clean/, metadata.json, split.json,
               stiffness.npz, mesh.npz, and frames numbered 000000.. with no gaps
    metadata   30 fps, start < end < number of frames, split ranges inside the window
    frames     same keys, shapes and types as Deform360 (pts, vels, colors,
               camera_indices, visibility_matrix); same point count every frame;
               at least 512 points (the loader drops smaller episodes)
    physics    no NaN or infinity, nothing below the table, nothing moving
               impossibly fast, something actually moved during the interaction,
               and the object did not fall over or wander off (skipped for
               drag takes, which move the object on purpose)
    velocity   pts[t+1] == pts[t] + vels[t] / fps, the same rule Deform360 follows
    stiffness  one positive value per point, matching the planted per-part values;
               uniform objects have one level, the others more than one
    objects    every episode of an object has the same particles and stiffness,
               which the go/no-go check relies on to pool results

Loader checks (only if PyTorch and dataloader.py are importable):
    shapes     pc1, pc2, flow (N,3) and stiffness (N,) come out of synthetic_loader
    flow       flow is exactly the motion of pc1's points between the two frames
    repeat     the same item comes out the same twice

Exit code is 0 if everything passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)          # so `data.synthetic_loader` imports from tests/

FPS = 30
KEYS = {
    "pts": ((None, 3), np.float32),
    "vels": ((None, 3), np.float32),
    "colors": ((None, 3), np.float32),
    "camera_indices": ((None,), None),
    "visibility_matrix": ((None, 36), np.uint8),
}
MIN_POINTS = 512
MAX_SPEED = 3.0          # m/s; plush being lifted moves centimetres per second
MIN_MOVE = 0.001         # m; something must move at least 1 mm during the interaction
MAX_DRIFT = 0.02         # m; mean end-of-take displacement, catches toppling


class Report:
    def __init__(self):
        self.failures = []
        self.passed = 0

    def check(self, ok, where, what):
        if ok:
            self.passed += 1
        else:
            self.failures.append(f"{where}: {what}")
        return ok


def episodes(root, quick):
    out = []
    for cdir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(cdir):
            continue
        eps = sorted(glob.glob(os.path.join(cdir, "episode_*")),
                     key=lambda p: int(p.rsplit("_", 1)[1]))
        out.extend(eps[:1] if quick else eps)
    return out


def check_episode(edir, r):
    name = os.path.relpath(edir, os.path.dirname(os.path.dirname(edir)))

    # layout
    for f in ("metadata.json", "split.json", "stiffness.npz", "mesh.npz", "pcd_clean"):
        if not r.check(os.path.exists(os.path.join(edir, f)), name, f"missing {f}"):
            return None
    frames = sorted(os.listdir(os.path.join(edir, "pcd_clean")))
    want = [f"{t:06d}.npz" for t in range(len(frames))]
    r.check(frames == want, name, "frame files are not numbered 000000.. without gaps")

    # metadata and split
    md = json.load(open(os.path.join(edir, "metadata.json")))
    sp = json.load(open(os.path.join(edir, "split.json")))
    s, e, n = md.get("start_frame"), md.get("end_frame"), len(frames)
    r.check(md.get("fps") == FPS, name, f"fps is {md.get('fps')}, expected {FPS}")
    r.check(md.get("n_frames", n) == n, name, f"metadata says {md.get('n_frames')} frames, found {n}")
    if not r.check(isinstance(s, int) and isinstance(e, int) and 0 <= s < e < n,
                   name, f"bad interaction window start={s} end={e} frames={n}"):
        return None
    tr, te = sp.get("train"), sp.get("test")
    r.check(tr is not None and te is not None and s <= tr[0] < tr[1] == te[0] < te[1] <= e + 1,
            name, f"split ranges {tr} / {te} do not tile the window {s}..{e}")

    # frames
    P, V = [], []
    n_pts = None
    for f in frames:
        d = np.load(os.path.join(edir, "pcd_clean", f))
        for k, (shape, dtype) in KEYS.items():
            if not r.check(k in d, name, f"{f} has no '{k}'"):
                return None
            a = d[k]
            r.check(a.ndim == len(shape) and all(w is None or a.shape[i] == w
                                                 for i, w in enumerate(shape)),
                    name, f"{f} '{k}' has shape {a.shape}")
            if dtype is not None:
                r.check(a.dtype == dtype, name, f"{f} '{k}' is {a.dtype}, expected {dtype.__name__}")
        n_pts = n_pts or d["pts"].shape[0]
        r.check(d["pts"].shape[0] == n_pts, name, f"{f} has {d['pts'].shape[0]} points, first frame had {n_pts}")
        P.append(d["pts"])
        V.append(d["vels"])
    r.check(n_pts >= MIN_POINTS, name, f"only {n_pts} points; the loader skips episodes under {MIN_POINTS}")
    P, V = np.stack(P), np.stack(V)

    # physics
    if not r.check(np.isfinite(P).all() and np.isfinite(V).all(), name, "NaN or infinity in positions or velocities"):
        return None
    r.check(P[..., 1].min() > -1e-4, name, f"points {1000 * -P[..., 1].min():.2f} mm below the table")
    speed = np.linalg.norm(V, axis=2).max()
    r.check(speed < MAX_SPEED, name, f"a point moves at {speed:.2f} m/s; simulation likely blew up")
    moved = np.linalg.norm(P[s:e + 1] - P[s], axis=2).max()
    r.check(moved > MIN_MOVE, name, f"nothing moved more than {1000 * moved:.2f} mm during the interaction")
    drift = np.linalg.norm(P[-1] - P[s], axis=1).mean()
    if md.get("motion") != "drag":                  # a drag moves the object on purpose
        r.check(drift < MAX_DRIFT, name, f"object ends {1000 * drift:.1f} mm from where it started; it may have fallen over")

    # velocity rule
    err = np.abs(P[:-1] + V[:-1] / FPS - P[1:]).max()
    r.check(err < 1e-5, name, f"pts[t+1] != pts[t] + vels[t]/fps (max error {err:.2e} m)")

    # stiffness
    st = np.load(os.path.join(edir, "stiffness.npz"))
    E, part, names = st["E"], st["part"], list(st["part_names"])
    r.check(E.shape == (n_pts,), name, f"stiffness has shape {E.shape}, expected ({n_pts},)")
    r.check((E > 0).all(), name, "stiffness has zero or negative values")
    r.check(part.min() >= 0 and part.max() < len(names), name, "part ids out of range")
    planted = md.get("part_E", {})
    for i, nm in enumerate(names):
        m = part == i
        if m.any() and nm in planted:
            r.check(np.allclose(E[m], planted[nm], rtol=1e-5), name,
                    f"part '{nm}' stiffness does not match metadata ({planted[nm]})")
    levels = len(np.unique(np.round(np.log10(E), 4)))
    if "uniform" in md.get("object", ""):
        r.check(levels == 1, name, f"uniform object has {levels} stiffness levels")
    else:
        r.check(levels > 1, name, "only one stiffness level; nothing for the method to find")

    return dict(cls=os.path.basename(os.path.dirname(edir)), E=E, rest=P[0])


def check_objects(results, r):
    by_cls = {}
    for x in results:
        by_cls.setdefault(x["cls"], []).append(x)
    for cls, xs in by_cls.items():
        for x in xs[1:]:
            r.check(np.array_equal(x["E"], xs[0]["E"]), cls,
                    "stiffness differs between episodes; particles are not shared")
            gap = np.linalg.norm(x["rest"] - xs[0]["rest"], axis=1).max()
            r.check(gap < 1e-3, cls, f"rest shapes differ by {1000 * gap:.2f} mm between episodes")


def check_loader(root, r):
    try:
        import torch                                    # noqa: F401
        from data.synthetic_loader import SyntheticFlow
    except Exception as e:                              # no torch (or data/ not importable)
        print(f"  loader checks skipped ({type(e).__name__}: {e})")
        return
    ds = SyntheticFlow(root, num_points=1024, frame_gap=5, deterministic=True)
    r.check(len(ds) > 0, "loader", "no pairs")
    item = ds[0]
    N = 1024
    for k, shape in (("pc1", (N, 3)), ("pc2", (N, 3)), ("flow", (N, 3)), ("stiffness", (N,))):
        r.check(tuple(item[k].shape) == shape, "loader", f"{k} has shape {tuple(item[k].shape)}, expected {shape}")
    r.check(bool((item["stiffness"] > 0).all()), "loader", "stiffness has zero or negative values")

    # flow must be the true motion of pc1's points: rebuild it from the raw frames
    ei, t = ds.pairs[0]
    e = ds.episodes[ei]
    p1 = ds._frame(e, t)["pts"]
    p2 = ds._frame(e, t + ds.frame_gap)["pts"]
    rng = np.random.default_rng([ds.seed, 0])
    i1 = rng.choice(p1.shape[0], N, replace=p1.shape[0] < N)
    r.check(np.allclose(item["flow"].numpy(), p2[i1] - p1[i1], atol=1e-6), "loader",
            "flow does not match the motion of pc1's points")
    E = np.load(os.path.join(root, e["cls"], e["ep"], "stiffness.npz"))["E"]
    r.check(np.allclose(item["stiffness"].numpy(), E[i1]), "loader",
            "stiffness is not lined up with pc1's points")

    again = ds[0]
    r.check(all(np.array_equal(item[k].numpy(), again[k].numpy()) for k in ("pc1", "pc2", "flow")),
            "loader", "the same item came out differently twice")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_data"))
    ap.add_argument("--quick", action="store_true", help="first episode per object only")
    ap.add_argument("--no-loader", action="store_true", help="skip the PyTorch loader checks")
    args = ap.parse_args()

    eps = episodes(args.root, args.quick)
    if not eps:
        print(f"no episodes under {args.root}")
        return 1
    print(f"checking {len(eps)} episode(s) under {args.root}")
    r = Report()
    results = []
    for edir in eps:
        x = check_episode(edir, r)
        if x is not None:
            results.append(x)
    check_objects(results, r)
    if not args.no_loader:
        check_loader(args.root, r)

    print(f"  {r.passed} checks passed, {len(r.failures)} failed")
    for f in r.failures[:50]:
        print(f"  FAIL {f}")
    if len(r.failures) > 50:
        print(f"  ... and {len(r.failures) - 50} more")
    print("PASS" if not r.failures else "FAIL")
    return 0 if not r.failures else 1


if __name__ == "__main__":
    sys.exit(main())
