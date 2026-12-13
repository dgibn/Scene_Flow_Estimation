#!/usr/bin/env python
"""Train PointPWC-Net (pointpwc.py) on Deform360's train split, from scratch.

Supervised with the paper's multi-scale loss on the dataset's exact flow.
Same data pipeline as everything else in this repo (data/dataloader.Deform360Flow:
object protocol, interaction window, random rotation + scale + jitter on train),
fed at --scale 100 so the network sees centimetres, like eval_flow.

Only recordings that are actually on disk are used, so a partial download
works; the script prints how many train / val recordings it found.

    # from the repo root
    python baselines/PointPWC/train_pointpwc.py --root /path/to/deform360/processed \
        --out ckpt/pointpwc
    # Slurm jobs have a time limit: --time-limit (minutes) saves and exits
    # cleanly before it, and rerunning the same command resumes.

Then score it with baselines/PointPWC/eval_pointpwc.py.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import data.dataloader as d360                                    # noqa: E402
from pointpwc import PointPWC, multiscale_loss, save_ckpt        # noqa: E402


def on_disk(root: str, eps):
    return [e for e in eps if os.path.isdir(os.path.join(root, e["cls"], e["ep"], "pcd_clean"))]


def make_set(split, root, eps, args, augment=None):
    try:
        return d360.Deform360Flow(split=split, root=root, episodes=eps, protocol="object",
                                  num_points=args.num_points, frame_gap=args.frame_gap,
                                  scale=args.scale, seed=args.seed, augment=augment)
    except RuntimeError:          # no pairs: none of this split's recordings are here
        return None


@torch.no_grad()
def validate(model, ds, idx, args, dev):
    model.eval()
    err = mov = n = nm = 0.0
    for s in range(0, len(idx), args.batch_size):
        items = [ds[i] for i in idx[s:s + args.batch_size]]
        pc1 = torch.stack([it["pc1"] for it in items]).to(dev)
        pc2 = torch.stack([it["pc2"] for it in items]).to(dev)
        gt = torch.stack([it["flow"] for it in items]).to(dev)
        e = (model(pc1, pc2)["flow"] - gt).norm(dim=-1) / args.scale    # metres
        m = gt.norm(dim=-1) / args.scale > 1e-3
        err += e.sum().item(); n += e.numel()
        mov += e[m].sum().item(); nm += m.sum().item()
    model.train()
    return 1000 * err / max(n, 1), 1000 * mov / max(nm, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="ckpt/pointpwc", help="checkpoint prefix")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--halve-every", type=int, default=10000,
                    help="halve the learning rate every N steps (paper: every 80 epochs)")
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--frame-gap", type=int, default=5)
    ap.add_argument("--scale", type=float, default=100.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-pairs", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--time-limit", type=float, default=None, metavar="MIN",
                    help="save and stop after this many minutes (set below the Slurm limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    d360.set_seed(args.seed)
    root = args.root or d360.DEFAULT_ROOT
    eps = on_disk(root, d360.cache_index(root))
    train = make_set("train", root, eps, args)
    if train is None:
        raise SystemExit(f"no train-split recordings under {root}")
    val = make_set("val", root, eps, args, augment=False)
    n_tr = len(train.episodes)
    n_va = 0 if val is None else len(val.episodes)
    print(f"{n_tr} train recordings ({len(train)} pairs), {n_va} val recordings"
          f"{'' if val is None else f' ({len(val)} pairs)'} found under {root}", flush=True)
    val_idx = ([] if val is None else
               np.random.default_rng(0).choice(len(val), min(args.val_pairs, len(val)),
                                               replace=False).tolist())
    if val_idx:                       # the number to beat: predict no motion at all
        g = torch.stack([val[i]["flow"] for i in val_idx]).norm(dim=-1) / args.scale
        print(f"  val  zero-motion EPE {1000 * g.mean().item():.3f} mm   moving "
              f"{1000 * g[g > 1e-3].mean().item():.3f} mm   (beat these)", flush=True)

    model = PointPWC().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step, best, log = 0, float("inf"), []
    last = args.out + "_last.pt"
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, best, log = ck["step"], ck.get("best", best), ck.get("log", [])
        print(f"resumed from {last} at step {step}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(last)), exist_ok=True)

    def save(path):
        save_ckpt(path, model, opt=opt.state_dict(), step=step, best=best, log=log,
                  args=vars(args))

    gen = torch.Generator(); gen.manual_seed(args.seed + step)
    dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.num_workers, generator=gen, pin_memory=dev == "cuda",
                    persistent_workers=args.num_workers > 0)
    model.train()
    run, t_log, epoch = 0.0, time.time(), step // max(len(dl), 1)
    stop = False
    while step < args.steps and not stop:
        train.set_epoch(epoch); epoch += 1
        for batch in dl:
            for g in opt.param_groups:
                g["lr"] = args.lr * 0.5 ** (step // args.halve_every)
            pc1, pc2, gt = (batch[k].to(dev, non_blocking=True) for k in ("pc1", "pc2", "flow"))
            loss = multiscale_loss(model(pc1, pc2), gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            step += 1
            run += loss.item()

            if step % 100 == 0:
                dt = (time.time() - t_log) / 100
                print(f"step {step:>6}  loss {run / 100:8.3f}  lr {opt.param_groups[0]['lr']:.1e}"
                      f"  {dt:.2f}s/step", flush=True)
                run, t_log = 0.0, time.time()
            if val_idx and step % args.val_every == 0:
                epe, epe_m = validate(model, val, val_idx, args, dev)
                log.append({"step": step, "val_epe_mm": epe, "val_epe_moving_mm": epe_m})
                tag = ""
                if epe < best:
                    best = epe
                    save(args.out + "_best.pt")
                    tag = "  (best, saved)"
                print(f"  val  EPE {epe:.3f} mm   moving {epe_m:.3f} mm{tag}", flush=True)
            if step % args.save_every == 0:
                save(last)
            if args.time_limit and (time.time() - t0) / 60 > args.time_limit:
                print(f"time limit reached at step {step}; rerun to resume", flush=True)
                stop = True
            if step >= args.steps or stop:
                break

    save(last)
    if not val_idx:                    # no val data: the last checkpoint is the one to use
        save(args.out + "_best.pt")
    with open(args.out + "_log.json", "w") as f:
        json.dump({"args": vars(args), "step": step, "best_val_epe_mm": best, "val": log}, f, indent=1)
    print(f"saved {last} (step {step}); best checkpoint {args.out}_best.pt", flush=True)


if __name__ == "__main__":
    main()
