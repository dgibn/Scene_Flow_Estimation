"""
Train / evaluate the split motion + stiffness model on Deform360 (via your dataloader.py).

    python train.py                                          # full model
    python train.py --no_stiffness --out ckpt/motion_only    # ablation
    python train.py --no_ptv3 --epochs 1 --steps_per_epoch 20   # dry run, no Pointcept
    python train.py --eval_only --eval_split test            # quick test numbers
For the numbers in the report, score every method with eval_flow.py instead
(--arms zero,nsfp,trained --trained-ckpt ckpt/run), so all use the same metrics.
The data path comes from DEFAULT_ROOT in dataloader.py; --root is only an optional override.
"""
import argparse
import collections
import functools
import os
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

import dataloader as dl
from dataloader import Deform360Flow, set_seed
from stiffflow_split import (JointModel, SplitCfg, build_optimizer, evaluate,
                             load_models, save_models, train_step)

FAMILIES = ("cloth", "foam", "food", "other", "paper", "plastic", "plush", "rope")


# ----------------------------------------------------------------------------
# Dataset pieces
# ----------------------------------------------------------------------------
class Deform360FlowJ(Deform360Flow):
    """Deform360Flow with a configurable jitter (the original hard-codes 1 mm, which is
    larger than the 0.9 mm median motion at frame_gap=1)."""
    jitter = 0.001

    def _augment(self, pc1, pc2, flow, rng):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ], np.float32)
        s = np.float32(rng.uniform(0.9, 1.1))
        pc1, pc2, flow = (pc1 @ R.T) * s, (pc2 @ R.T) * s, (flow @ R.T) * s
        if self.jitter > 0:                       # jitter the observations, never the target
            pc1 = pc1 + rng.normal(0, self.jitter, pc1.shape).astype(np.float32)
            pc2 = pc2 + rng.normal(0, self.jitter, pc2.shape).astype(np.float32)
        return pc1, pc2, flow


def class_to_family_from_source(path):
    """dataloader.py groups classes by material family only through '# cloth', '# foam', ...
    comments inside the TRAIN/VAL/TEST tuples, so read them back from the source."""
    fam, out = None, {}
    pat = re.compile(r"\s*#\s*(%s)\s*$" % "|".join(FAMILIES))
    with open(path) as f:
        for line in f:
            if line.startswith("CLASS_SPLIT"):
                break
            m = pat.match(line)
            if m:
                fam = m.group(1)
                continue
            if fam is not None:
                for c in re.findall(r'"(\d{3}-[^"/]+)"', line):
                    out[c] = fam
    return out


class EpisodeGroupedBatchSampler(Sampler):
    """Each batch = `episodes_per_batch` episodes x `frames_per_episode` frames, so the
    episode-consistency loss always has same-episode pairs and the family loss has
    different-episode (often different-family) pairs."""

    def __init__(self, episode_ids, episodes_per_batch=4, frames_per_episode=2,
                 steps_per_epoch=500, seed=0):
        self.by_ep = collections.defaultdict(list)
        for i, e in enumerate(episode_ids):
            self.by_ep[e].append(i)
        self.eps = list(self.by_ep)
        self.epb, self.fpe, self.steps = episodes_per_batch, frames_per_episode, steps_per_epoch
        self.rng = random.Random(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch = []
            for e in self.rng.sample(self.eps, min(self.epb, len(self.eps))):
                pool = self.by_ep[e]
                batch += (self.rng.sample(pool, self.fpe) if len(pool) >= self.fpe
                          else self.rng.choices(pool, k=self.fpe))
            yield batch


def make_ds(split, args, **extra):
    ds = Deform360FlowJ(split, root=args.root, protocol=args.protocol, num_points=args.num_points,
                        frame_gap=args.frame_gap, window=args.window, seed=args.seed, **extra)
    ds.jitter = args.jitter
    return ds


def loader_kwargs(args):
    return dict(num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                worker_init_fn=functools.partial(dl._worker_init, base_seed=args.seed))


def get_args():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--root", type=str, default=dl.DEFAULT_ROOT)
    p.add_argument("--protocol", type=str, default="object", choices=("object", "temporal"))
    p.add_argument("--num_points", type=int, default=2048)
    p.add_argument("--frame_gap", type=int, default=5, help="README: gap 1 = 0.9 mm median motion, gap 5 = 3.9 mm; 5 is the sane default")
    p.add_argument("--window", type=str, default="interaction", choices=("interaction", "full"))
    p.add_argument("--jitter", type=float, default=0.001, help="train-time point jitter in metres (loader default 1 mm)")
    p.add_argument("--val_stride", type=int, default=5, help="use every k-th validation pair")
    p.add_argument("--episodes_per_batch", type=int, default=4)
    p.add_argument("--frames_per_episode", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    # training
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps_per_epoch", type=int, default=500)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=500, help="motion-only steps before stiffness switches on")
    p.add_argument("--out", type=str, default="ckpt/run")
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>_last.pt if it exists (after a time-limit stop)")
    p.add_argument("--eval_only", action="store_true", help="load --out checkpoints and evaluate")
    p.add_argument("--eval_split", type=str, default="test", choices=("val", "test"))
    p.add_argument("--thr", type=float, nargs=2, default=(0.001, 0.002),
                   help="accuracy thresholds in metres (same as eval_flow.py)")
    p.add_argument("--move_thr", type=float, default=0.001,
                   help="a point counts as 'moving' above this GT motion (m), same as eval_flow.py")
    # model / ablations
    p.add_argument("--no_ptv3", action="store_true", help="use the tiny fallback backbone")
    p.add_argument("--ptv3_in_pad", type=int, default=8, help="zero-pad PTv3 input channels to a multiple of this (0 = off)")
    p.add_argument("--no_stiffness", action="store_true", help="motion-only ablation")
    p.add_argument("--detach_flow", action="store_true", help="stiffness sees detached flow")
    p.add_argument("--detach_stiff", action="store_true", help="flow loss does not reach stiffness model")
    p.add_argument("--gate_max", type=float, default=0.5)
    p.add_argument("--num_iters", type=int, default=1)
    p.add_argument("--grid_size", type=float, default=0.02,
                   help="PTv3 voxel size in normalized units (2048+2048 pts on a unit ball are ~0.05 apart)")
    p.add_argument("--w_arap", type=float, default=0.05)
    p.add_argument("--w_episode", type=float, default=0.1)
    p.add_argument("--w_family", type=float, default=0.05)
    p.add_argument("--w_chamfer", type=float, default=0.0)
    return p.parse_args()


def main():
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cfg = SplitCfg(
        use_ptv3=not args.no_ptv3, ptv3_in_pad=args.ptv3_in_pad, grid_size=args.grid_size, num_iters=args.num_iters,
        gate_max=0.0 if args.no_stiffness else args.gate_max,
        detach_flow_for_stiffness=args.detach_flow, detach_stiff_for_motion=args.detach_stiff,
        stiff_start_step=10 ** 9 if args.no_stiffness else args.warmup_steps,
        w_arap=args.w_arap, w_episode=args.w_episode, w_family=args.w_family, w_chamfer=args.w_chamfer)
    model = JointModel(cfg).to(device)
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  ptv3={cfg.use_ptv3}")

    # ------------------------------------------------------------ eval only
    if args.eval_only:
        load_models(model, args.out, device)
        ds = make_ds(args.eval_split, args, stride=args.val_stride)
        loader = DataLoader(ds, batch_size=8, shuffle=False, **loader_kwargs(args))
        # Evaluate the model the way it was trained. Switching stiffness off on weights
        # trained with it on is not an ablation (the motion head was trained to expect the
        # refinement step). The ablation is a separate run trained with --no_stiffness.
        model.use_stiffness = not args.no_stiffness
        res = evaluate(model, loader, device, thr=tuple(args.thr), move_thr=args.move_thr)
        print(f"[{args.eval_split}] {'motion only' if args.no_stiffness else 'full model'}: {res['overall']}")
        for i, b in enumerate(res["by_motion_bin"]):
            print(f"    motion bin {i}: {b}")
        return

    # ------------------------------------------------------------ data
    train_ds = make_ds("train", args)
    val_ds = make_ds("val", args, stride=args.val_stride)
    small = sum(e["n_points"] < args.num_points for e in train_ds.episodes)
    print(f"train pairs {len(train_ds):,} from {len(train_ds.episodes)} episodes | val pairs {len(val_ds):,}")
    print(f"{small} train episodes have < {args.num_points} points (sampled with replacement -> duplicate points; "
          f"the model masks zero-length edges, or lower --num_points)")

    class_to_family = class_to_family_from_source(dl.__file__)
    missing = {e["cls"] for e in train_ds.episodes} - set(class_to_family)
    if missing:
        print(f"no family for {len(missing)} classes (e.g. {sorted(missing)[:3]}): disabling the family loss")
        cfg.w_family = 0.0

    episode_ids = [p[0] for p in train_ds.pairs]          # unique per (class, episode)
    sampler = EpisodeGroupedBatchSampler(episode_ids, args.episodes_per_batch, args.frames_per_episode,
                                         args.steps_per_epoch, args.seed)
    train_dl = DataLoader(train_ds, batch_sampler=sampler, **loader_kwargs(args))
    val_dl = DataLoader(val_ds, batch_size=8, shuffle=False, **loader_kwargs(args))

    opt = build_optimizer(model, args.lr, args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch)

    step, best, start_epoch = 0, float("inf"), 0
    last_path = f"{args.out}_last.pt"
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.motion.load_state_dict(ck["motion"])
        model.stiffness.load_state_dict(ck["stiffness"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, start_epoch = ck["step"], ck["best"], ck["epoch"] + 1
        print(f"resumed from {last_path}: starting at epoch {start_epoch}, step {step}")

    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)                          # new augmentation stream each epoch
        for batch in train_dl:
            logs = train_step(model, batch, opt, cfg, step, class_to_family, device)
            sched.step()
            if step % args.log_every == 0:
                print(f"[ep {epoch} step {step}] " + "  ".join(f"{k}={v:.4f}" for k, v in logs.items()))
            step += 1

        model.use_stiffness = not args.no_stiffness and step >= cfg.stiff_start_step
        res = evaluate(model, val_dl, device, thr=tuple(args.thr), move_thr=args.move_thr)
        epe = res["overall"]["epe"]
        print(f"== epoch {epoch} val: {res['overall']}")
        for i, b in enumerate(res["by_motion_bin"]):
            print(f"   motion bin {i}: {b}")
        if epe < best:
            best = epe
            save_models(model, args.out)
            print(f"   saved best (EPE {epe:.5f})")
        torch.save(dict(motion=model.motion.state_dict(), stiffness=model.stiffness.state_dict(),
                        opt=opt.state_dict(), sched=sched.state_dict(),
                        step=step, best=best, epoch=epoch), last_path)      # for --resume


if __name__ == "__main__":
    main()