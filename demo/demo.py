#!/usr/bin/env python
"""Demo: predict scene flow between two point clouds with a trained StiffFlow model,
then score it (EPE, Acc) against ground truth when ground truth is available.

Inputs (all in METRES; the model normalises each pair internally, so units do not matter):
    --pc1 / --pc2    .npz with key "pts" (a Deform360 pcd_clean frame), or .npy/.txt of shape (N,3)
    --gt             optional (N,3) flow in metres, defined on --pc1's rows (.npy/.txt)
    --gt-from-rows   pc1 and pc2 are two frames of the same Deform360 episode: row i is the same
                     particle, so GT flow = pc2 - pc1 (this is how the dataset defines flow)

Run on a trained checkpoint (GPU needed for PTv3):
    python demo/demo.py --ckpt ckpt/run \
        --pc1 demo/pc_t.npz --pc2 demo/pc_t_plus_tau.npz --gt-from-rows --plot demo.png

Run the pipeline end to end with no checkpoint and no GPU (random weights, tiny backbone,
synthetic bending bar -- checks the script only, the numbers mean nothing):
    python demo/demo.py --smoke

As in training, pc1 and pc2 are subsampled with INDEPENDENT index sets (--num-points each),
so the network cannot read correspondence off the row order. GT is read off pc1's rows.
Metrics are the project's own (eval_flow.FlowAccumulator): all points and the moving subset
(||gt|| > 1 mm); Acc 1 mm / 2 mm are absolute, Acc5rel / Acc10rel relative.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root: eval_flow.py, model/
sys.path.insert(0, ROOT)
from eval_flow import FlowAccumulator          # noqa: E402


def resolve_device(label):
    """None -> cuda:0 if available else cpu;  "1" -> cuda:1;  "cpu" / "cuda" / "cuda:N" as given."""
    if label is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    label = str(label).strip()
    dev = torch.device(f"cuda:{label}" if label.isdigit() else label)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(f"--device {label}: CUDA is not available here")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise SystemExit(f"--device {label}: only {torch.cuda.device_count()} GPU(s) visible")
    return dev


def load_cloud(path):
    if path.endswith(".npz"):
        d = np.load(path)
        return np.asarray(d["pts"], dtype=np.float32)
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return np.loadtxt(path, dtype=np.float32)[:, :3]


def synthetic_pair(n=4000, seed=42):
    """A bar clamped at x=0 that bends upward when its free end is pushed (metres)."""
    rng = np.random.default_rng(seed)
    p = np.c_[rng.uniform(0, .30, n), rng.uniform(-.02, .02, n), rng.uniform(-.02, .02, n)].astype(np.float32)
    lift = 0.02 * (p[:, 0] / .30) ** 2               # quadratic bend, 2 cm at the tip
    q = p.copy(); q[:, 2] += lift
    return p, q, q - p


def subsample(n_total, n, rng):
    return rng.choice(n_total, n, replace=n_total < n)


def load_model(args, dev):
    from model.stiffflow_split import JointModel, SplitCfg, load_models
    if args.smoke:
        cfg = SplitCfg(use_ptv3=False)
        model = JointModel(cfg).to(dev)
        model.use_stiffness = True
    else:
        cfg_path = f"{args.ckpt}_cfg.json"
        if not os.path.exists(cfg_path):
            raise SystemExit(f"{cfg_path} not found: pass the prefix train.py saved (e.g. ckpt/run)")
        saved = json.load(open(cfg_path))
        saved.setdefault("motion_encoder", "concat")     # same fallback as eval_flow.load_trained
        cfg = SplitCfg(**saved)
        model = JointModel(cfg).to(dev)
        load_models(model, args.ckpt, dev)
        model.use_stiffness = cfg.stiff_start_step < 10 ** 9
    return model.eval(), cfg


def fmt_row(name, r):
    m = r["moving"]
    return (f"{name:<10}{r['epe']*1e3:>9.2f}{r['acc_t1']:>10.3f}{r['acc_t2']:>10.3f}"
            f"{m['epe']*1e3:>11.2f}{m['acc_t1']:>10.3f}{m['acc_t2']:>10.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="checkpoint prefix from train.py (reads <ckpt>_cfg.json, _motion.pt, _stiffness.pt)")
    ap.add_argument("--pc1"); ap.add_argument("--pc2")
    ap.add_argument("--gt", help="(N,3) GT flow in metres on pc1's rows")
    ap.add_argument("--gt-from-rows", action="store_true", help="GT = pc2 - pc1 (same-episode Deform360 frames)")
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="demo_out.npz", help="saves pc1, pc2, pred_flow (and gt_flow, logk)")
    ap.add_argument("--plot", default=None, help="save a PNG of pc1, pc2 and predicted vs GT flow")
    ap.add_argument("--smoke", action="store_true", help="random-weight tiny model on CPU (synthetic pair unless --pc1/--pc2 given)")
    ap.add_argument("--device", default=None, help='GPU index, e.g. 0 or 1 (-> cuda:0 / cuda:1); also "cpu" or "cuda:N". Default: GPU 0 if CUDA is available, else CPU')
    ap.add_argument("--cpu", action="store_true", help="same as --device cpu")
    args = ap.parse_args()

    if not args.smoke and not (args.ckpt and args.pc1 and args.pc2):
        ap.error("need --ckpt, --pc1 and --pc2 (or --smoke)")
    if args.cpu:
        args.device = "cpu"
    dev = resolve_device(args.device)
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else ""))
    if dev.type == "cpu" and not args.smoke:
        print("warning: no GPU, PTv3 (spconv / flash-attn) will most likely fail on CPU")

    # ---- inputs -------------------------------------------------------------------------------
    if args.smoke and not args.pc1:
        P1, P2, G = synthetic_pair(seed=args.seed)
    else:
        P1, P2 = load_cloud(args.pc1), load_cloud(args.pc2)
        G = None
        if args.gt:
            G = load_cloud(args.gt)
        elif args.gt_from_rows:
            if len(P1) != len(P2):
                raise SystemExit("--gt-from-rows needs the same number of points in pc1 and pc2")
            G = P2 - P1
        if G is not None and len(G) != len(P1):
            raise SystemExit(f"GT has {len(G)} rows but pc1 has {len(P1)}")
    rng = np.random.default_rng(args.seed)
    i1, i2 = subsample(len(P1), args.num_points, rng), subsample(len(P2), args.num_points, rng)
    pc1, pc2 = P1[i1], P2[i2]
    gt = G[i1] if G is not None else None
    print(f"pc1: {len(P1)} -> {len(pc1)} points   pc2: {len(P2)} -> {len(pc2)} points   (independent subsets)")

    # ---- predict ------------------------------------------------------------------------------
    model, _ = load_model(args, dev)
    t1, t2 = torch.from_numpy(pc1).to(dev), torch.from_numpy(pc2).to(dev)   # everything below stays on dev
    with torch.no_grad():
        out = model(t1[None], t2[None])
    pred = out["flow"][0]                                       # (N,3) metres, on dev
    logk = out["logk"][0] if out["stiff_on"] else None          # (N,), on dev
    mag = pred.norm(dim=-1)
    print(f"predicted flow: mean |f| = {mag.mean().item()*1e3:.2f} mm, max = {mag.max().item()*1e3:.2f} mm"
          + ("" if logk is None else f"   log k in [{logk.min().item():.2f}, {logk.max().item():.2f}]"))

    save = dict(pc1=pc1, pc2=pc2, pred_flow=pred.cpu().numpy())       # numpy only at the file boundary
    if logk is not None:
        save["logk"] = logk.cpu().numpy()

    # ---- score --------------------------------------------------------------------------------
    if gt is not None:
        g = torch.from_numpy(gt).to(dev)
        res = {}
        for name, p in (("zero", torch.zeros_like(g)), ("trained", pred)):
            res[name] = FlowAccumulator().add(p[None], g[None])
        print(f"\n{'':<10}{'---- all points ----':^29}{'---- moving points ----':^31}")
        print(f"{'':<10}{'EPE mm':>9}{'Acc 1mm':>10}{'Acc 2mm':>10}{'EPE mm':>11}{'Acc 1mm':>10}{'Acc 2mm':>10}")
        for name in ("zero", "trained"):
            print(fmt_row(name, res[name]))
        m = res["trained"]["moving"]
        print(f"\nmoving points: {m['n_points']} of {res['trained']['n_points']} ({m['frac']*100:.1f}%),"
              f"  Acc5rel = {m['acc5_rel']:.3f}")
        save["gt_flow"] = gt
    else:
        print("no ground truth given: flow predicted, nothing to score (use --gt or --gt-from-rows)")
    np.savez(args.out, **save)
    print(f"saved {args.out}")

    # ---- plot ---------------------------------------------------------------------------------
    if args.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pr = lambda P: np.c_[P[:, 0] + 0.45 * P[:, 2], P[:, 1] + 0.35 * P[:, 2]]
        panels = [("point cloud at t", pc1, "#4F5BD5"), ("point cloud at t+tau", pc2, "#F59E0B")]
        _, axs = plt.subplots(1, 4 if gt is not None else 3, figsize=(16 if gt is not None else 12, 3.8))
        for a, (t, P, c) in zip(axs, panels):
            a.scatter(*pr(P).T, s=1, c=c, lw=0); a.set_title(t)
        sel = np.arange(len(pc1))[::max(1, len(pc1) // 120)]
        for a, (t, F) in zip(axs[2:], [("predicted flow (x4)", pred.cpu().numpy())] + ([("ground-truth flow (x4)", gt)] if gt is not None else [])):
            a.scatter(*pr(pc1).T, s=.5, c="#CCC", lw=0)
            a.quiver(*pr(pc1)[sel].T, *(4 * (pr(pc1 + F) - pr(pc1)))[sel].T, angles="xy", scale_units="xy", scale=1,
                     width=.004, color="#BE185D"); a.set_title(t)
        for a in axs: a.set_aspect("equal", adjustable="datalim"); a.set_xticks([]); a.set_yticks([])
        plt.tight_layout(); plt.savefig(args.plot, dpi=140); print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
