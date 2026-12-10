#!/usr/bin/env python
"""Score a trained PointPWC-Net with eval_flow.py's harness.

Every option except --ckpt / --arms is eval_flow.py's, and the same options pick
the same pairs (same split, seed, --max-pairs, batch size), so these numbers
sit right next to eval_flow's zero / trained results. Run from the repo root:

    python baselines/PointPWC/eval_pointpwc.py --ckpt ckpt/pointpwc_best.pt --split test
    python baselines/PointPWC/eval_pointpwc.py --ckpt ckpt/pointpwc_best.pt \\
        --episodes 043-dog/episode_0,123-pipe-cleaner/episode_0,035-wipe-cloth/episode_0 \\
        --phystwin-cases /path/to/PhysTwin/data/different_types   # next to PhysTwin
    python baselines/PointPWC/eval_pointpwc.py --ckpt ckpt/pointpwc_best.pt \\
        --synthetic-root data/synthetic_data

Stiffness: PointPWC-Net predicts motion only. Its stiffness is eval_flow's
formula k = mu / E_arap applied to its predicted flow. On real data that is
scored against the same formula on the exact flow (eval_flow's
stiffness_formula block); on synthetic data against the planted Young's modulus.

The network was trained at --scale 100 (centimetres); keep eval at the same scale.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import eval_flow                                                  # noqa: E402
from pointpwc import load_pointpwc                               # noqa: E402


class PointPWCArm(torch.nn.Module):
    """Looks like eval_flow's `trained` model: flow in the input's units, and
    log k from the formula on that flow."""

    def __init__(self, ckpt: str, dev, mu: float, knn: int):
        super().__init__()
        self.net = load_pointpwc(ckpt, dev)
        self.mu, self.knn = mu, knn

    def forward(self, pc1, pc2):
        from model.arap import arap_energy, edge_norm, knn_graph
        flow = self.net(pc1, pc2)["flow"]
        logk = []
        for p, f in zip(pc1, flow):                  # edge_norm makes E unit-free
            nbr = knn_graph(p, self.knn)
            E = arap_energy(p, p + f, nbr, edge_norm(p, nbr))
            logk.append(torch.log(self.mu / E.clamp_min(1e-20)))
        return {"flow": flow, "stiff_on": True, "logk": torch.stack(logk)}


def rename(x, forward: bool, skip: str = ""):
    """trained <-> pointpwc in every key and in the arms list (except under `skip`)."""
    a, b = ("trained", "pointpwc") if forward else ("pointpwc", "trained")
    if isinstance(x, dict):
        return {(b if k == a else k): (v if k == skip else rename(v, forward, skip))
                for k, v in x.items()}
    if isinstance(x, list):
        return [b if v == a else rename(v, forward, skip) for v in x]
    return x


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--ckpt", required=True, help="pointpwc checkpoint (e.g. ckpt/pointpwc_best.pt)")
    pre.add_argument("--arms", default="zero,pointpwc")
    pre.add_argument("--out", default=None)
    pre.add_argument("--split", default="val")
    pre.add_argument("--episodes", default=None)
    pre.add_argument("--synthetic-root", default=None)
    pre.add_argument("--scale", type=float, default=100.0)
    pre.add_argument("--resume", action="store_true")
    a, rest = pre.parse_known_args()

    arms = [s for s in a.arms.split(",") if s]
    bad = [x for x in arms if x not in ("zero", "pointpwc")]
    if bad:
        raise SystemExit(f"--arms takes zero and pointpwc here, not {', '.join(bad)} "
                         "(run the trained model with eval_flow.py)")
    if "pointpwc" not in arms:
        arms.append("pointpwc")
    if a.scale != 100.0:
        print(f"WARNING: --scale {a.scale}, but the network was trained at 100")
    tag = (os.path.basename(a.synthetic_root.rstrip("/")) if a.synthetic_root
           else "episodes" if a.episodes else a.split)
    out_path = a.out or os.path.join("results", f"eval_pointpwc_{tag}.json")

    # a resumed JSON was written with our names; eval_flow wants its own back
    if a.resume and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        with open(out_path, "w") as f:
            json.dump(rename(prev, forward=False), f)

    sys.argv = [sys.argv[0], *rest, "--arms", ",".join("trained" if s == "pointpwc" else s
                                                       for s in arms),
                "--trained-ckpt", a.ckpt, "--out", out_path, "--split", a.split,
                "--scale", str(a.scale)]
    if a.episodes:
        sys.argv += ["--episodes", a.episodes]
    if a.synthetic_root:
        sys.argv += ["--synthetic-root", a.synthetic_root]
    if a.resume:
        sys.argv.append("--resume")

    mu = getattr(eval_flow, "MU", 1e-2)              # eval_flow's formula constant
    eval_flow.load_trained = lambda args, dev: PointPWCArm(a.ckpt, dev, mu, args.knn)
    original_report = eval_flow.report

    def report(out):
        # eval_flow's stiffness-formula table only knows the name 'trained'
        original_report(rename(out, forward=True, skip="stiffness_formula"))
        if out.get("stiffness_formula"):
            print("  (in the stiffness-formula table, 'trained' is PointPWC-Net: the "
                  "formula on its predicted flow)")
        with open(out_path, "w") as f:
            json.dump(rename(out, forward=True), f, indent=2)

    eval_flow.report = report
    print("(the per-pair rows below call PointPWC-Net 'trained'; the summary and "
          "the JSON call it 'pointpwc')")
    eval_flow.main()


if __name__ == "__main__":
    main()
