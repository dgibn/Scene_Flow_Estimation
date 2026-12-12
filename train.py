"""
Train the stiffness-aware scene-flow model (model/stiffflow_split.py) on Deform360.

    torchrun --nproc_per_node=2 train.py --root <data> --out ckpt/run            # 2 GPUs
    torchrun --nproc_per_node=2 train.py --root <data> --out ckpt/run --resume   # after a time-limit stop
    torchrun --nproc_per_node=2 train.py --root <data> --out ckpt/smoke --smoke  # 1 epoch x 20 steps

One epoch = every training pair once, reshuffled each epoch. With 2 GPUs each GPU takes 16 pairs
per step (32 in total); gradients are averaged across GPUs (DistributedDataParallel).
Every epoch prints the mean training loss, scores the val split (EPE in metres, same code as
eval_flow.py) and keeps the lowest-EPE weights. Files written next to --out:
    <out>_motion.pt, <out>_stiffness.pt   best weights
    <out>_cfg.json                        model config (eval_flow.py rebuilds the model from it)
    <out>_best.json                       which epoch was best, with its val metrics
    <out>_last.pt                         latest state, for --resume
Then evaluate:  python eval_flow.py --split test --trained-ckpt <out>
"""
import argparse
import collections
import dataclasses
import functools
import json
import os
import random
import re
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

import data.dataloader as dl
from eval_flow import FlowAccumulator
from model.stiffflow_split import JointModel, SplitCfg, build_optimizer, save_models, train_step

# ---------------------------------------------------------------------------- settings
NUM_POINTS = 2048          # points per cloud
FRAME_GAP = 5              # pair = frame t and t+5 (median motion 3.9 mm)
EPOCHS = 10                # one epoch = every training pair once (175,133 pairs)
EPISODES_PER_BATCH = 8     # per GPU: 8 episodes x 2 frame pairs = 16 pairs (32 pairs per step on 2 GPUs)
FRAMES_PER_EPISODE = 2     # >= 2 so the episode-consistency loss has pairs to compare
LR = 4e-4                  # 2e-4 at 8 pairs/step, x sqrt(4) for the 4x larger batch
WARMUP_STEPS = 500         # motion only (no stiffness, no refine) before this step
VAL_STRIDE = 5             # score every 5th val pair (validated after every epoch)
SEED = 0

MODEL = SplitCfg(grid_size=0.02, stiff_start_step=WARMUP_STEPS)   # everything else: SplitCfg defaults

FAMILIES = ("cloth", "foam", "food", "other", "paper", "plastic", "plush", "rope")


# ---------------------------------------------------------------------------- helpers
def class_to_family():
    """Material family of each class. dataloader.py records it only as '# cloth', '# foam', ...
    comment lines inside its class lists, so read them back from its source."""
    fam, out = None, {}
    header = re.compile(r"\s*#\s*(%s)\s*$" % "|".join(FAMILIES))
    with open(dl.__file__) as f:
        for line in f:
            if line.startswith("CLASS_SPLIT"):
                break
            m = header.match(line)
            if m:
                fam = m.group(1)
            elif fam is not None:
                for c in re.findall(r'"(\d{3}-[^"/]+)"', line):
                    out[c] = fam
    return out


class EpisodeBatches(Sampler):
    """One epoch = every training pair once, in a new random order each epoch.

    The pairs of each episode are shuffled and cut into groups of FRAMES_PER_EPISODE (an odd
    leftover is topped up with another pair of the same episode). The groups are shuffled
    across all episodes and dealt into batches of EPISODES_PER_BATCH groups, so every batch
    holds >= 2 pairs per episode, which the episode-consistency loss needs.
    With several GPUs, batch b goes to GPU b % world; all GPUs build the same order
    (same seed) and take the same number of batches (the last few are dropped if uneven).
    """

    def __init__(self, episode_of_pair, seed, rank=0, world=1, max_steps=None):
        self.by_ep = collections.defaultdict(list)
        for i, e in enumerate(episode_of_pair):
            self.by_ep[e].append(i)
        self.seed, self.rank, self.world, self.epoch = seed, rank, world, 0
        n_groups = sum(-(-len(v) // FRAMES_PER_EPISODE) for v in self.by_ep.values())
        self.n_batches = -(-n_groups // EPISODES_PER_BATCH) // world
        if max_steps:
            self.n_batches = min(self.n_batches, max_steps)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = random.Random(self.seed * 100003 + self.epoch)      # same on every GPU and on --resume
        groups = []
        for pool in self.by_ep.values():
            pool = rng.sample(pool, len(pool))
            for s in range(0, len(pool), FRAMES_PER_EPISODE):
                g = pool[s:s + FRAMES_PER_EPISODE]
                g += rng.choices(pool, k=FRAMES_PER_EPISODE - len(g))
                groups.append(g)
        rng.shuffle(groups)
        for k in range(self.n_batches):
            b = k * self.world + self.rank
            yield [i for g in groups[b * EPISODES_PER_BATCH:(b + 1) * EPISODES_PER_BATCH] for i in g]


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    acc = FlowAccumulator()
    for b in loader:
        pc1, pc2, gt = (b[k].to(device).float() for k in ("pc1", "pc2", "flow"))
        acc.add(model(pc1, pc2)["flow"], gt)
    return acc.result()


# ---------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=dl.DEFAULT_ROOT, help="Deform360 processed/ directory")
    p.add_argument("--out", default="ckpt/run", help="checkpoint prefix")
    p.add_argument("--resume", action="store_true", help="continue from <out>_last.pt")
    p.add_argument("--smoke", action="store_true", help="1 epoch x 20 steps (real PTv3 on GPU, tiny fallback backbone on CPU)")
    p.add_argument("--num_workers", type=int, default=4, help="data workers per GPU")
    p.add_argument("--epochs", type=int, default=None, help="override EPOCHS (set at the top of this file); cosine LR decays over this many")
    p.add_argument("--no_stiffness", action="store_true",
                   help="motion model only for the whole run: no stiffness model, no refine, no ARAP/episode/family "
                        "loss (stiff_start_step=10**9, which eval_flow.py reads as no-stiffness)")
    p.add_argument("--arap_flow", choices=("ratio", "sqrt"), default=None,
                   help="how ARAP acts on the flow (SplitCfg.arap_flow); default: the SplitCfg default")
    args = p.parse_args()

    global EPOCHS
    smoke_steps = None
    cfg = MODEL
    if args.epochs is not None:
        EPOCHS = args.epochs
    if args.no_stiffness:
        cfg = dataclasses.replace(cfg, stiff_start_step=10 ** 9)
    if args.arap_flow is not None:
        cfg = dataclasses.replace(cfg, arap_flow=args.arap_flow)
    if args.smoke:
        EPOCHS, smoke_steps = 1, 20
        cfg = dataclasses.replace(cfg, stiff_start_step=10 ** 9 if args.no_stiffness else 10)     # steps 10-19 run the stiffness side too
        if not torch.cuda.is_available():
            cfg = dataclasses.replace(cfg, use_ptv3=False)

    # one process per GPU (torchrun sets these); plain `python train.py` = 1 process
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))   # before init: real CUDA errors surface here
        device = f"cuda:{torch.cuda.current_device()}"
    else:
        device = "cpu"
    if world > 1:
        dist.init_process_group("nccl" if device != "cpu" else "gloo")
    main_proc = rank == 0
    log = print if main_proc else (lambda *a, **k: None)

    dl.set_seed(SEED)                                   # same init on every GPU
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # model
    core = JointModel(cfg).to(device)
    model = DDP(core, find_unused_parameters=True) if world > 1 else core   # stiffness side is idle in warm-up
    if main_proc:
        with open(f"{args.out}_cfg.json", "w") as fh:
            json.dump(dataclasses.asdict(cfg), fh, indent=2)
    log(f"device={device} x {world}  params={sum(q.numel() for q in core.parameters()) / 1e6:.2f}M  ptv3={cfg.use_ptv3}")

    # data (train is augmented: random rotation, scale 0.9-1.1, 1 mm jitter on the inputs)
    common = dict(root=args.root, num_points=NUM_POINTS, frame_gap=FRAME_GAP, seed=SEED)
    train_ds = dl.Deform360Flow("train", **common)
    val_ds = dl.Deform360Flow("val", stride=VAL_STRIDE, **common)
    log(f"train pairs {len(train_ds):,} from {len(train_ds.episodes)} episodes | val pairs {len(val_ds):,}")

    families = class_to_family()
    if {e["cls"] for e in train_ds.episodes} - set(families):
        log("some train classes have no material family: family loss disabled")
        cfg.w_family = 0.0

    workers = dict(num_workers=args.num_workers, pin_memory=device != "cpu",
                   worker_init_fn=functools.partial(dl._worker_init, base_seed=SEED + 1000 * rank))
    sampler = EpisodeBatches([q[0] for q in train_ds.pairs], SEED, rank, world, max_steps=smoke_steps)
    train_dl = DataLoader(train_ds, batch_sampler=sampler, **workers)
    val_dl = DataLoader(val_ds, batch_size=16, shuffle=False, **workers)
    per_gpu = EPISODES_PER_BATCH * FRAMES_PER_EPISODE
    log(f"{len(sampler):,} steps per epoch, batch {per_gpu} pairs/GPU x {world} GPU = {per_gpu * world} pairs/step")

    # optimiser: AdamW + cosine decay over the whole run
    opt = build_optimizer(core, LR, LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(sampler))

    step, best, start_epoch = 0, float("inf"), 0
    last = f"{args.out}_last.pt"
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device)
        core.motion.load_state_dict(ck["motion"])
        core.stiffness.load_state_dict(ck["stiffness"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, start_epoch = ck["step"], ck["best"], ck["epoch"] + 1
        log(f"resumed from {last} at epoch {start_epoch + 1}, step {step}")

    keys = ("loss", "flow", "arap", "episode", "family", "epe_metric")
    for epoch in range(start_epoch, EPOCHS):
        train_ds.set_epoch(epoch)                     # fresh augmentation each epoch
        sampler.set_epoch(epoch)                      # fresh pair order each epoch
        sums = torch.zeros(len(keys), dtype=torch.float64, device=device)
        t0 = time.time()
        for batch in train_dl:
            core.use_stiffness = step >= cfg.stiff_start_step
            logs = train_step(model, batch, opt, cfg, step, families, device)
            sched.step()
            sums += torch.tensor([logs[k] for k in keys], dtype=torch.float64, device=device)
            step += 1
        if world > 1:
            dist.all_reduce(sums)                     # mean over every step on every GPU
        m = dict(zip(keys, (sums / (len(sampler) * world)).tolist()))
        log(f"epoch {epoch + 1}/{EPOCHS}  train (mean of {len(sampler)} steps): loss {m['loss']:.4f}  "
            f"flow {m['flow']:.4f}  arap {m['arap']:.4f}  episode {m['episode']:.4f}  "
            f"family {m['family']:.4f}  EPE {m['epe_metric']:.6f} m", flush=True)
        mem = torch.cuda.max_memory_allocated() / 2**30 if device != "cpu" else 0.0
        log(f"   time {(time.time() - t0) / 60:.1f} min ({(time.time() - t0) / len(sampler):.2f} s/step)  "
            f"peak GPU memory {mem:.1f} GiB (GPU 0)", flush=True)

        if main_proc:                                 # validate + save on GPU 0; the other GPU waits
            core.use_stiffness = step >= cfg.stiff_start_step
            res = validate(core, val_dl, device)
            mv = res["moving"]
            log(f"   val: EPE {res['epe']:.6f} m | moving ({mv['frac']:.1%}): "
                f"EPE {mv['epe']:.6f} m  acc5% {mv['acc5_rel']:.4f}  acc10% {mv['acc10_rel']:.4f}", flush=True)
            if res["epe"] < best:
                best = res["epe"]
                save_models(core, args.out)
                with open(f"{args.out}_best.json", "w") as fh:
                    json.dump(dict(epoch=epoch + 1, step=step, val=res), fh, indent=2, default=float)
                log(f"   saved best (val EPE {best:.6f} m)", flush=True)
            torch.save(dict(motion=core.motion.state_dict(), stiffness=core.stiffness.state_dict(),
                            opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, best=best, epoch=epoch), last)
        if world > 1:
            dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
