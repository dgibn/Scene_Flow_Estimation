#!/usr/bin/env python3
"""Synthetic plush-animal and rope episodes with known per-point stiffness.

Builds a tetrahedral mesh with planted stiff and soft parts, has a virtual
gripper lift or wave one part, simulates it with the finite element method
(stable Neo-Hookean material, explicit time stepping, sticky table contact), and
writes every take in the same layout as deform360_processed, so dataloader.py
reads it unchanged:

    <out>/<class>/episode_<k>/
        pcd_clean/000000.npz ...  pts (N,3) m, vels (N,3) m/s, colors, camera_indices,
                                  visibility_matrix (N,36)  -- same keys as Deform360
        metadata.json             fps, start_frame, end_frame, object, action, ...
        split.json                train / test frame ranges inside the window (half-open)
        stiffness.npz             E (N,) Young's modulus in Pa, part (N,) id, part_names
        mesh.npz                  rest vertices, tets, per-tet E (for PhysTwin / debugging)

Row i is the same particle in every frame, exactly like Deform360, and
pts[t+1] == pts[t] + vels[t] / fps. Unlike Deform360, row i is also the same
particle in every episode of an object, so stiffness can be pooled per object.

Usage
    python data/synth_fem.py                                  # every class, every action -> data/synthetic_data/
    python data/synth_fem.py --classes s01-dog-soft-limbs --episodes 2
    python data/synth_fem.py --list
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import zlib

import numpy as np
import scipy.sparse as sp

FPS = 30
SYNTH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_data")   # default output: data/synthetic_data/
GRAVITY = np.array([0.0, -9.81, 0.0])

# --------------------------------------------------------------------------- #
# shapes: boxes of voxels, in voxel units, half-open [lo, hi) on x, y, z.
# x runs along the body, y is up, z is across. Earlier boxes win overlaps.
# --------------------------------------------------------------------------- #

QUADRUPED = [
    ("leg_fl", (9, 11), (0, 3), (0, 2)),
    ("leg_fr", (9, 11), (0, 3), (5, 7)),
    ("leg_bl", (1, 3), (0, 3), (0, 2)),
    ("leg_br", (1, 3), (0, 3), (5, 7)),
    ("body", (0, 12), (3, 8), (0, 7)),
    ("head", (11, 15), (5, 10), (1, 6)),
    ("tail", (-6, 0), (6, 8), (3, 4)),
]

ROPE = [
    ("left", (0, 15), (0, 2), (0, 2)),
    ("right", (15, 30), (0, 2), (0, 2)),
]

STIFF, SOFT, MID = 4.0e4, 5.0e3, 1.4e4      # Young's modulus, Pa (plush-like range, 8x ratio)

# A "class" is one object: a shape plus a fixed stiffness for each part.
CLASSES = {
    "s01-dog-soft-limbs": dict(shape="quadruped", E=dict(
        body=STIFF, head=STIFF, leg_fl=SOFT, leg_fr=SOFT, leg_bl=SOFT, leg_br=SOFT, tail=SOFT)),
    "s02-dog-stiff-limbs": dict(shape="quadruped", E=dict(
        body=SOFT, head=SOFT, leg_fl=STIFF, leg_fr=STIFF, leg_bl=STIFF, leg_br=STIFF, tail=STIFF)),
    "s03-dog-uniform": dict(shape="quadruped", E="uniform"),      # control: nothing to find
    "s04-dog-random": dict(shape="quadruped", E="random"),        # fixed per class, seeded
    "s05-rope-half": dict(shape="rope", E=dict(left=STIFF, right=SOFT)),
}

# Actions mirror the real metadata (wave front leg, lift tail, ...).
# Each is a list of (part, end) grasps; end picks where on the part to grab.
QUADRUPED_ACTIONS = [
    ("lift front leg", "lift", [("leg_fl", "bottom")]),
    ("lift back leg", "lift", [("leg_bl", "bottom")]),
    ("lift tail", "lift", [("tail", "x_min")]),
    ("wave front leg", "wave", [("leg_fr", "bottom")]),
    ("wiggle tail", "wave", [("tail", "x_min")]),
    ("lift head", "lift", [("head", "x_max")]),
    ("lift other front leg", "lift", [("leg_fr", "bottom")]),
    ("wave back leg", "wave", [("leg_br", "bottom")]),
    ("lift both front legs", "lift", [("leg_fl", "bottom"), ("leg_fr", "bottom")]),
    ("lift head and tail", "lift", [("head", "x_max"), ("tail", "x_min")]),
]

ROPE_ACTIONS = [
    ("lift left end", "lift", [("left", "x_min")]),
    ("lift right end", "lift", [("right", "x_max")]),
    ("wave left end", "wave", [("left", "x_min")]),
    ("wave right end", "wave", [("right", "x_max")]),
    ("drag left end", "drag", [("left", "x_min")]),
    ("drag right end", "drag", [("right", "x_max")]),
    ("lift both ends", "lift", [("left", "x_min"), ("right", "x_max")]),
    ("wave both ends", "wave", [("left", "x_min"), ("right", "x_max")]),
    ("lift middle", "lift", [("left", "x_max")]),
    ("drag both ends", "drag", [("left", "x_min"), ("right", "x_max")]),
]


# --------------------------------------------------------------------------- #
# mesh
# --------------------------------------------------------------------------- #

def voxel_mesh(boxes, h):
    """Tetrahedral mesh of the union of boxes. Six tets per voxel (Kuhn split,
    so neighbouring voxels share faces exactly). Returns verts (V,3), tets (T,4),
    tet_part (T,) and the part names."""
    names = [b[0] for b in boxes]
    owner = {}
    for pid, (_, xr, yr, zr) in enumerate(boxes):
        for ijk in itertools.product(range(*xr), range(*yr), range(*zr)):
            owner.setdefault(ijk, pid)

    vid = {}
    def vert(ijk):
        if ijk not in vid:
            vid[ijk] = len(vid)
        return vid[ijk]

    axes = np.eye(3, dtype=int)
    tets, tet_part = [], []
    for (i, j, k), pid in owner.items():
        base = np.array([i, j, k])
        for perm in itertools.permutations(range(3)):
            c0 = base
            c1 = c0 + axes[perm[0]]
            c2 = c1 + axes[perm[1]]
            c3 = c2 + axes[perm[2]]
            tets.append([vert(tuple(c)) for c in (c0, c1, c2, c3)])
            tet_part.append(pid)

    verts = np.zeros((len(vid), 3))
    for ijk, n in vid.items():
        verts[n] = np.array(ijk, float) * h
    tets = np.array(tets)
    # positive orientation everywhere
    d = verts[tets[:, 1:]] - verts[tets[:, :1]]
    neg = np.linalg.det(d) < 0
    tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
    verts[:, 1] -= verts[:, 1].min()          # stand on the table at y = 0
    return verts, tets, np.array(tet_part), names


def boundary_faces(tets):
    """Triangles used by exactly one tet, with the tet that owns each."""
    faces = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]],
                            tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    owner = np.tile(np.arange(len(tets)), 4)
    key = np.sort(faces, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep = cnt[inv.ravel()] == 1
    return faces[keep], owner[keep]


def sample_surface(verts, faces, n, rng):
    """n particles embedded in boundary triangles with fixed barycentric weights,
    so their motion (and flow) is exact. Area-weighted."""
    a, b, c = (verts[faces[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    fi = rng.choice(len(faces), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    bary = np.stack([1 - u - v, u, v], 1)
    return fi, bary


# --------------------------------------------------------------------------- #
# finite element simulator
# --------------------------------------------------------------------------- #

class FEMSim:
    """Linear tetrahedra, stable Neo-Hookean energy (Smith et al. 2018),
    symplectic Euler, mass damping, table at y = 0 with sticky friction."""

    def __init__(self, verts, tets, E, nu=0.3, density=80.0, damping=15.0):
        self.x = verts.copy()
        self.v = np.zeros_like(verts)
        self.tets = tets
        Dm = (verts[tets[:, 1:]] - verts[tets[:, :1]]).transpose(0, 2, 1)   # columns = edges
        self.Dm_inv = np.linalg.inv(Dm)
        self.vol = np.abs(np.linalg.det(Dm)) / 6.0
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.mu, self.lam = mu, lam + mu                  # stable Neo-Hookean reparameterisation
        self.alpha = 1.0 + self.mu / self.lam
        m = np.zeros(len(verts))
        np.add.at(m, tets.ravel(), np.repeat(density * self.vol / 4, 4))
        self.m = m
        self.damping = damping
        # stable step from the fastest wave speed and the shortest tet height
        c = np.sqrt((lam + 2 * mu).max() / density)
        hmin = (6 * self.vol).min() ** (1 / 3) * 0.6
        self.dt = 0.4 * hmin / c
        self.fixed = np.zeros(len(verts), bool)
        self.target = None
        # F is linear in the positions: F[:, i, :] = G @ x[:, i], with G sparse (3T x V).
        T, B = len(tets), self.Dm_inv
        rows = np.repeat(np.arange(3 * T), 4)
        cols = np.empty((T, 3, 4), int)
        vals = np.empty((T, 3, 4))
        for j in range(3):
            cols[:, j] = tets
            vals[:, j, 1:] = B[:, :, j]
            vals[:, j, 0] = -B[:, :, j].sum(1)
        self.G = sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(3 * T, len(verts)))
        self.GT = self.G.T.tocsr()

    def forces(self):
        T = len(self.tets)
        F = np.stack([(self.G @ self.x[:, i]).reshape(T, 3) for i in range(3)], 1)   # (T,3,3)
        f1, f2, f3 = F[:, :, 0], F[:, :, 1], F[:, :, 2]
        cof = np.stack([np.cross(f2, f3), np.cross(f3, f1), np.cross(f1, f2)], axis=2)
        J = np.einsum("ij,ij->i", f1, cof[:, :, 0])
        P = self.mu[:, None, None] * F + (self.lam * (J - self.alpha))[:, None, None] * cof
        P *= self.vol[:, None, None]
        f = np.stack([-(self.GT @ P[:, i, :].ravel()) for i in range(3)], 1)
        return f + self.m[:, None] * GRAVITY

    def step(self, dt):
        f = self.forces()
        self.v += dt * f / self.m[:, None]
        self.v *= max(0.0, 1.0 - self.damping * dt)
        if self.target is not None:
            self.v[self.fixed] = (self.target - self.x[self.fixed]) / dt
        # table contact at velocity level: land exactly on y = 0 and stick
        hit = (self.x[:, 1] + dt * self.v[:, 1] < 0) & ~self.fixed
        if hit.any():
            self.v[hit, 1] = -self.x[hit, 1] / dt
            self.v[np.ix_(hit, [0, 2])] = 0.0
        self.x += dt * self.v

    def advance(self, seconds, target=None):
        """Step forward. If target is given, the fixed (grasped) vertices glide
        linearly from where they are to target over this interval, so the
        gripper moves smoothly instead of jumping once per frame."""
        n = max(1, int(np.ceil(seconds / self.dt)))
        start = self.x[self.fixed].copy() if target is not None else None
        for k in range(n):
            self.target = None if target is None else start + (k + 1) / n * (target - start)
            self.step(seconds / n)
        self.target = None


# --------------------------------------------------------------------------- #
# gripper motion
# --------------------------------------------------------------------------- #

def smooth(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def offset(kind, t, T, amp, side):
    """Gripper displacement at time t of a T-second interaction."""
    up = np.array([0.0, 1.0, 0.0])
    a, b = 0.3 * T, 0.7 * T                    # rise, hold / move, fall
    rise = smooth(t / a) - smooth((t - b) / (T - b))
    if kind == "lift":
        return amp * rise * up
    if kind == "wave":
        mid = np.clip((t - a) / (b - a), 0, 1)
        sway = np.sin(2 * np.pi * 2 * mid) * (0 < mid < 1)
        return 0.6 * amp * rise * up + 0.8 * amp * sway * np.array([0.0, 0.0, 1.0])
    if kind == "drag":
        push = smooth(t / b)
        return amp * (0.15 * rise * up + 1.5 * push * side)
    raise ValueError(kind)


def grasp_vertices(verts, vpart, pid, end, h):
    sel = np.where(vpart == pid)[0]
    p = verts[sel]
    if end == "bottom":
        sel = sel[p[:, 1] < p[:, 1].min() + 1.5 * h]
    elif end == "x_min":
        sel = sel[p[:, 0] < p[:, 0].min() + 1.5 * h]
    elif end == "x_max":
        sel = sel[p[:, 0] > p[:, 0].max() - 1.5 * h]
    else:
        raise ValueError(end)
    return sel


# --------------------------------------------------------------------------- #
# one object, one episode
# --------------------------------------------------------------------------- #

def build_object(cls, h, seed):
    spec = CLASSES[cls]
    boxes = QUADRUPED if spec["shape"] == "quadruped" else ROPE
    verts, tets, tet_part, names = voxel_mesh(boxes, h)
    if spec["E"] == "uniform":
        part_E = {n: MID for n in names}
    elif spec["E"] == "random":
        r = np.random.default_rng(seed)
        part_E = {n: float(10 ** r.uniform(np.log10(SOFT * 0.7), np.log10(STIFF * 1.7)))
                  for n in names}
    else:
        part_E = spec["E"]
    tet_E = np.array([part_E[names[p]] for p in tet_part])
    # a vertex belongs to the part of any tet that uses it (first wins); used for grasping
    vpart = np.full(len(verts), -1)
    for p in range(len(names)):
        vs = np.unique(tets[tet_part == p])
        vpart[vs[vpart[vs] < 0]] = p
    return verts, tets, tet_part, tet_E, vpart, names, part_E


def run_episode(cls, ep, action, out, h=0.01, n_points=2048, seed=0, amp=None, verbose=True):
    spec = CLASSES[cls]
    verts, tets, tet_part, tet_E, vpart, names, part_E = build_object(cls, h, seed + 101)
    rng = np.random.default_rng([seed, ep])
    faces, face_tet = boundary_faces(tets)
    # same particles in every episode of an object, so stiffness can be pooled per object
    fi, bary = sample_surface(verts, faces, n_points,
                              np.random.default_rng([seed, zlib.crc32(cls.encode())]))
    tri = faces[fi]                                        # (N,3) vertex ids per particle

    label, kind, grasps = action
    amp = amp or (0.03 if spec["shape"] == "quadruped" else 0.06)
    sim = FEMSim(verts, tets, tet_E)
    sim.advance(0.6)                                      # settle under gravity, not recorded

    handles, sides = [], []
    centre = sim.x.mean(0)
    for part, end in grasps:
        g = grasp_vertices(sim.x, vpart, names.index(part), end, h)
        handles.append(g)
        d = sim.x[g].mean(0) - centre
        d[1] = 0.0
        sides.append(d / (np.linalg.norm(d) + 1e-9))
    if kind == "drag" and len(grasps) > 1:
        # drag every grasp the same way (sideways): pulling two ends apart
        # would just stretch the object, then snap it back on release
        sides = [np.array([0.0, 0.0, 1.0])] * len(grasps)
    allh = np.concatenate(handles)
    grip0 = sim.x.copy()

    T = float(rng.uniform(2.2, 2.8))                       # interaction length, s
    pre, post = 0.3, 0.4
    n_frames = int(round((pre + T + post) * FPS))
    start, end = int(round(pre * FPS)), int(round((pre + T) * FPS))

    edir = os.path.join(out, cls, f"episode_{ep}")
    os.makedirs(os.path.join(edir, "pcd_clean"), exist_ok=True)

    t0 = time.time()
    frames = []
    for f in range(n_frames):
        frames.append(np.einsum("nk,nkd->nd", bary, sim.x[tri]).astype(np.float32))
        t_next = (f + 1) / FPS - pre                       # interaction clock at next frame
        sim.fixed[:] = False
        if 0 <= t_next <= T:
            sim.fixed[allh] = True
            tgt = np.concatenate([grip0[g] + offset(kind, t_next, T, amp, s)
                                  for g, s in zip(handles, sides)])
            sim.advance(1.0 / FPS, target=tgt)
        else:
            sim.advance(1.0 / FPS)

    zeros = np.zeros((n_points, 3), np.float32)
    vis = np.ones((n_points, 36), np.uint8)               # every particle "seen"; see notes
    for f, p in enumerate(frames):
        vel = (frames[f + 1] - p) * FPS if f + 1 < n_frames else zeros
        np.savez(os.path.join(edir, "pcd_clean", f"{f:06d}.npz"),
                 pts=p, vels=vel.astype(np.float32), colors=zeros,
                 camera_indices=np.zeros(n_points, np.int64), visibility_matrix=vis)

    p_E = tet_E[face_tet[fi]].astype(np.float32)
    p_part = tet_part[face_tet[fi]]
    np.savez(os.path.join(edir, "stiffness.npz"), E=p_E, part=p_part,
             part_names=np.array(names))
    np.savez(os.path.join(edir, "mesh.npz"), verts=verts.astype(np.float32), tets=tets,
             tet_E=tet_E.astype(np.float32), tet_part=tet_part, part_names=np.array(names),
             particle_tri=tri, particle_bary=bary.astype(np.float32))

    cut = start + int(0.8 * (end + 1 - start))
    with open(os.path.join(edir, "metadata.json"), "w") as fh:
        json.dump(dict(object=cls, synthetic=True, shape=spec["shape"], action=label,
                       motion=kind, grasps=[list(g) for g in grasps],
                       bimanual="yes" if len(grasps) > 1 else "no",
                       fps=FPS, start_frame=start, end_frame=end, n_frames=n_frames,
                       part_E={k: float(v) for k, v in part_E.items()},
                       voxel_size_m=h, seed=seed), fh, indent=1)
    with open(os.path.join(edir, "split.json"), "w") as fh:
        json.dump(dict(train=[start, cut], test=[cut, end + 1]), fh)

    if verbose:
        moved = np.linalg.norm(frames[end] - frames[start], axis=1)
        print(f"  {cls}/episode_{ep:<2d} {label:22s} {n_frames} frames  "
              f"max move {1000 * moved.max():5.1f} mm  {time.time() - t0:5.1f} s", flush=True)
    return edir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=SYNTH_DIR, help="output root (default data/synthetic_data/)")
    ap.add_argument("--classes", help="comma-separated class names (default: all)")
    ap.add_argument("--episodes", type=int, help="first N actions per class (default: all 10)")
    ap.add_argument("--points", type=int, default=2048)
    ap.add_argument("--voxel", type=float, default=0.01, help="voxel size, metres")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for c, s in CLASSES.items():
            print(f"  {c:22s} shape={s['shape']:9s} E={s['E'] if isinstance(s['E'], str) else 'per part'}")
        return
    classes = args.classes.split(",") if args.classes else list(CLASSES)
    for cls in classes:
        acts = QUADRUPED_ACTIONS if CLASSES[cls]["shape"] == "quadruped" else ROPE_ACTIONS
        acts = acts[:args.episodes] if args.episodes else acts
        for ep, act in enumerate(acts):
            run_episode(cls, ep, act, args.out, h=args.voxel, n_points=args.points,
                        seed=args.seed)


if __name__ == "__main__":
    main()
