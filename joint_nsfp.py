"""Joint NSFP + stiffness fit.

Credit
    The motion network (model.Neural_Prior), the Chamfer loss (loss.py, itself
    adapted from PyTorch3D), EarlyStopping (utils.py) and the structure of the
    solver loop (optimization.py) come from Neural Scene Flow Prior:
        Li, Pontes, Lucey. "Neural Scene Flow Prior." NeurIPS 2021.
        https://github.com/Lilac-Lee/Neural_Scene_Flow_Prior
    Keep that repo's LICENSE and copyright notice with the files you reuse
    (its README shows an MIT badge; confirm against the LICENSE file).
    This file only adds the stiffness network and the stiffness penalty.

What it does, per pair of point clouds (as in NSFP, nothing is trained across
pairs; fresh networks are created for every pair):

    NSFP loss = Chamfer(pc2, pc1 + f(pc1))                       forward term
              + Chamfer(pc1 + f(pc1) - f_inv(pc1 + f(pc1)), pc1) cycle term
    total     = NSFP loss + stiffness_penalty(pc1, pc1 + f(pc1), g(pc1))

The penalty is applied to the forward flow only. With stiffness=False this
reduces to NSFP's own objective, which is your baseline.

Settings that matter for object-scale data
    * dist_thd: NSFP truncates Chamfer terms whose *squared* distance is >= 2.
      That is fine in metres for driving scenes, but if you load with scale=100
      (cm) it silently zeroes real matches. Default here is None (no truncation).
    * min_delta: NSFP's EarlyStopping uses an absolute min_delta (1e-4). Check
      it against the size of your loss, which depends on `scale`.
    * metrics: NSFP's Acc5/Acc10/outlier thresholds are in metres (0.05, 0.1,
      0.3). With millimetre motions they are trivially satisfied; report EPE
      (and angle error) instead.

    python joint_nsfp.py --synthetic
    python joint_nsfp.py --root /path/to/processed
"""

from __future__ import annotations

import argparse
import copy
import time
from typing import Dict, Optional, Tuple

import torch

from nsfp.loss import my_chamfer_fn
from nsfp.model import Neural_Prior
from stiffness_mlp import (StiffnessMLP, edge_norm, knn_graph,
                           stiffness_penalty)
from nsfp.utils import EarlyStopping, scene_flow_metrics


def solve_pair(pc1: torch.Tensor, pc2: torch.Tensor, *,
               stiffness: bool = True,
               iters: int = 5000, lr: float = 8e-3, stiff_lr: float = 2e-3,
               hidden_units: int = 128, layer_size: int = 8, act_fn: str = "relu",
               backward_flow: bool = True,
               early_patience: int = 30, min_delta: float = 1e-4,
               weight_decay: float = 0.0,
               dist_thd: Optional[float] = None,
               warmup: int = 200, knn: int = 16,
               lam_arap: float = 1.0, lam_logk: float = 1e-2, lam_smooth: float = 0.1,
               stiff_kw: Optional[dict] = None, seed: Optional[int] = None,
               trace_fn=None,
               ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """Fit NSFP (and optionally the StiffnessMLP) on one pair.

    pc1 (N,3), pc2 (M,3), on the device to run on (pytorch3d's knn wants CUDA
    float32). Returns (flow (N,3), stiffness (N,) or None, stats). The flow and
    stiffness returned are from the best step, as in NSFP's solver.

    trace_fn, if given, is called once per iteration as
        trace_fn(it, loss, loss_nsfp, flow, logk)
    purely for observation -- it CANNOT influence which step is selected, and
    this function still never sees the ground-truth flow. eval_flow.py uses it
    to measure how far the loss-selected step is from the lowest-EPE step.
    A new pair is signalled by it == 0.
    """
    if seed is not None:
        torch.manual_seed(seed)
    dev = pc1.device
    p1 = pc1[None].contiguous()                      # (1,N,3), the shape NSFP expects
    p2 = pc2[None].contiguous()

    net = Neural_Prior(filter_size=hidden_units, act_fn=act_fn, layer_size=layer_size).to(dev)
    # weight_decay applies to the flow networks only (never the StiffnessMLP).
    # Upstream optimization.py builds Adam(weight_decay=0) but its param groups
    # carry options.weight_decay=1e-4, which overrides it -- so stock NSFP with
    # --backward_flow (always on there) runs Adam L2 1e-4. Default 0 here keeps
    # earlier results reproducible; pass 1e-4 for the paper configuration.
    groups = [{"params": net.parameters(), "lr": lr, "weight_decay": weight_decay}]
    if backward_flow:
        net_inv = copy.deepcopy(net)
        groups.append({"params": net_inv.parameters(), "lr": lr,
                       "weight_decay": weight_decay})
    if stiffness:
        stiff = StiffnessMLP(**(stiff_kw or {})).to(dev)
        groups.append({"params": stiff.parameters(), "lr": stiff_lr})
        nbr = knn_graph(pc1, knn)
        norm = edge_norm(pc1, nbr)
    opt = torch.optim.Adam(groups, weight_decay=0)

    # With stiffness, the loss changes definition at the end of warmup (the
    # penalty switches on), so best-tracking and early stopping start there.
    start = warmup if stiffness else 0
    stopper = None
    best_loss, best_flow, best_logk, best_it, best_diag = float("inf"), None, None, 0, {}

    for it in range(iters):
        opt.zero_grad()

        # ---- NSFP objective, as in optimization.py -------------------------
        flow_pred = net(p1)
        p1_def = p1 + flow_pred
        loss_fwd, _ = my_chamfer_fn(p2, p1_def, dist_thd=dist_thd)
        if backward_flow:
            flow_back = net_inv(p1_def)
            p1_prime = p1_def - flow_back
            loss_cyc, _ = my_chamfer_fn(p1_prime, p1, dist_thd=dist_thd)
            loss = loss_fwd + loss_cyc
        else:
            loss = loss_fwd
        loss_nsfp = loss.item()

        # ---- stiffness penalty (the only addition) -------------------------
        logk, diag = None, {}
        if stiffness and it >= warmup:
            logk = stiff(pc1)
            pen, diag = stiffness_penalty(pc1, p1_def[0], logk, nbr, norm,
                                          lam_arap, lam_logk, lam_smooth)
            loss = loss + pen

        if it >= start:
            if stopper is None:
                stopper = EarlyStopping(patience=early_patience, min_delta=min_delta)
            if loss.item() <= best_loss:
                best_loss, best_it = loss.item(), it
                best_flow = (p1_def - p1)[0].detach().clone()
                best_logk = None if logk is None else logk.detach().clone()
                best_diag = dict(diag, nsfp_loss=loss_nsfp)
            if stopper.step(loss.detach()):
                break

        if trace_fn is not None:
            trace_fn(it, loss.item(), loss_nsfp, (p1_def - p1)[0].detach(),
                     None if logk is None else logk.detach())

        loss.backward()
        opt.step()

    if best_flow is None:                            # iters <= start
        best_flow = (p1_def - p1)[0].detach().clone()
        best_logk = None if logk is None else logk.detach().clone()
    stats = {"iters": it + 1, "best_iter": best_it, "loss": best_loss, **best_diag}
    k = None if best_logk is None else best_logk.exp()
    return best_flow, k, stats


def solve_batch(batch: Dict[str, torch.Tensor], device: str = "cuda", **kw):
    """solve_pair on every item of a Deform360Flow batch.

    Returns flow (B,N,3), stiffness (B,N) or None, and a list of per-item stats.
    Reads only pc1 and pc2; batch['flow'] is never used for fitting.
    """
    flows, ks, stats = [], [], []
    seed = kw.pop("seed", None)
    for i in range(batch["pc1"].shape[0]):
        f, k, s = solve_pair(batch["pc1"][i].to(device), batch["pc2"][i].to(device),
                             seed=None if seed is None else seed + i, **kw)
        flows.append(f.cpu()); stats.append(s)
        if k is not None:
            ks.append(k.cpu())
    return torch.stack(flows), (torch.stack(ks) if ks else None), stats


# --------------------------------------------------------------------------- #
# demo / sanity check
# --------------------------------------------------------------------------- #

def _two_material_batch(B: int = 2, n: int = 2048, seed: int = 0) -> Dict[str, torch.Tensor]:
    """Sphere shell. Left half (x<0) translates rigidly; right half also bends."""
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(B, n, 3, generator=g)
    p = p / p.norm(dim=-1, keepdim=True) * 0.1
    soft = torch.sigmoid(60 * p[..., 0])                     # ~0 left, ~1 right
    bend = 0.01 * torch.stack([torch.zeros_like(p[..., 0]),
                               torch.sin(30 * p[..., 0]),
                               torch.cos(30 * p[..., 1])], dim=-1)
    flow = torch.tensor([0.005, 0.0, 0.0]) + soft[..., None] * bend
    idx = torch.stack([torch.randperm(n, generator=g) for _ in range(B)])
    pc2 = torch.gather(p + flow, 1, idx[..., None].expand(-1, -1, 3))
    return {"pc1": p, "pc2": pc2, "flow": flow}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--split", default="val")
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--frame-gap", type=int, default=5)
    ap.add_argument("--scale", type=float, default=100.0, help="metres -> centimetres")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--early-patience", type=int, default=30)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--dist-thd", type=float, default=None,
                    help="NSFP truncation on squared distance; default off")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.synthetic:
        batch, scale = _two_material_batch(args.batch_size, args.num_points, args.seed), 1.0
    else:
        from dataloader import DEFAULT_ROOT, make_dataloader, set_seed
        set_seed(args.seed)
        dl = make_dataloader(args.split, batch_size=args.batch_size, num_workers=2,
                             root=args.root or DEFAULT_ROOT, seed=args.seed,
                             num_points=args.num_points, frame_gap=args.frame_gap,
                             scale=args.scale)
        batch, scale = next(iter(dl)), args.scale
    gt = batch["flow"]

    common = dict(device=dev, iters=args.iters, early_patience=args.early_patience,
                  min_delta=args.min_delta, dist_thd=args.dist_thd, seed=args.seed)
    t0 = time.time()
    base, _, _ = solve_batch(batch, stiffness=False, **common)      # NSFP alone
    t1 = time.time()
    flow, k, stats = solve_batch(batch, stiffness=True, **common)   # NSFP + stiffness
    t2 = time.time()

    def report(name, pred):
        epe, _, _, _, ang = scene_flow_metrics(pred / scale, gt / scale)
        print(f"  {name:<14} EPE (m): {epe:.5f}   angle error (rad): {ang:.3f}")

    print(f"device={dev}  scale={scale}  NSFP {t1 - t0:.1f}s  joint {t2 - t1:.1f}s")
    report("zero flow", torch.zeros_like(gt))
    report("NSFP", base)
    report("NSFP+stiffness", flow)
    for i, s in enumerate(stats):
        print(f"  item {i}: stopped at {s['iters']} (best {s['best_iter']}), "
              f"NSFP loss {s['nsfp_loss']:.3e}, mean ARAP {s['arap']:.3e}, "
              f"mean k {s['k_mean']:.2f}")
    if args.synthetic:
        x = batch["pc1"][..., 0]
        print(f"  mean k  rigid half: {k[x < -0.03].mean():.2f}   "
              f"bending half: {k[x > 0.03].mean():.2f}   (expect rigid > bending)")
    else:
        q = torch.quantile(k.flatten(), torch.tensor([0.05, 0.5, 0.95]))
        print(f"  k percentiles 5/50/95: {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}")


if __name__ == "__main__":
    main()
