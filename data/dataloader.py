"""Scene-flow dataset and loaders for Deform360.

Deform360 (Brown/Columbia/MIT, arXiv 2607.05390) records one deformable object
being squeezed, folded or dragged inside a 36-camera dome. Its processed release
gives, per episode, a *tracked* particle cloud: `pcd_clean/NNNNNN.npz` holding

    pts   (N,3) float32  particle positions in metres, world frame
    vels  (N,3) float32  particle velocity in metres per SECOND
    colors(N,3) float32  all zeros in every published episode -- unusable
    camera_indices (N,)  all zeros -- unusable
    visibility_matrix (N,36) uint8  which cameras see the particle

N is constant inside an episode and row i is the same particle in every frame,
so consecutive frames give exact per-point scene flow:

    pts[t+1] == pts[t] + vels[t] / fps        (fps = 30, verified to 1.5e-8)

Two consequences this file is built around:

1. Flow supervision is free and exact -- no nearest-neighbour pseudo-labels.
2. The index-level correspondence is a shortcut a network must not see, so the
   two clouds of a pair are subsampled with *independent* index sets. Flow is
   defined on the points of cloud 1.

Frame numbering: the npz files cover the whole take (0..n_frames-1), while
metadata.json's start_frame/end_frame mark the interaction window -- the part
where the object is actually being deformed. Default is to train on the window.

Contents
    Deform360Flow      Dataset of (pc1, pc2, flow) pairs. Knobs: split,
                       protocol, num_points/num_points2, frame_gap, window,
                       stride, scale, center, augment, deterministic, seed.
                       set_epoch(e) re-seeds augmentation per epoch.
    make_dataloader    Seeded DataLoader -- shuffle generator, worker streams
                       and item sampling all key off one `seed`.
    set_seed           Seeds python / numpy / torch / cuda for a whole run.
    scan_episodes      Episode records read from the json sidecars.
    cache_index        ...cached to splits/deform360_index.json (1,627 usable
                       episodes: 1,649 minus 4 empty and 18 under 512 points).
    TRAIN/VAL/TEST_CLASSES, CLASS_SPLIT
                       The frozen class split, grouped by material family.
    load_splits        Serves CLASS_SPLIT (or a json override).
    write_split_files  Dumps splits/{train,val,test}.json from CLASS_SPLIT.
    build_class_splits Proposes a fresh class-disjoint assignment.
    write_splits       ...writes it to splits/deform360_classes.json. Neither is
                       read by the loader; the constant is.
    check_root         Early, readable failure when the data path is unset.
    main               CLI: --build-splits, split table, seeded smoke test.

    No scoring here -- metrics are defined elsewhere, later.

A batch contains
    pc1      (B,N,3)  float32  metres, centred on pc1's centroid
    pc2      (B,M,3)  float32  cloud at t+frame_gap, sampled independently
    flow     (B,N,3)  float32  ground-truth displacement of pc1's points
    cls      list[str]         object class, e.g. '043-dog'
    episode  list[str]         e.g. 'episode_7'
    frame    (B,)     int64    index of the first frame of the pair

Splits (object protocol, interaction window)
    train 149 classes / 181,741 frames  77.7%
    val     9 classes /  16,005 frames   6.8%
    test   27 classes /  36,123 frames  15.4%

    Frozen in CLASS_SPLIT below, stratified so every material family is split
    ~80/5/15. 185 classes, not 186: every episode of 146-frog is under the
    512-point floor, so the class drops out of the index entirely.

Usage
    from data.dataloader import make_dataloader, set_seed
    set_seed(0)
    train = make_dataloader("train", batch_size=8, num_points=2048, seed=0)
    for epoch in range(epochs):
        train.dataset.set_epoch(epoch)
        for b in train:
            b["pc1"], b["pc2"], b["flow"]      # (B,N,3) each, metres

    python data/dataloader.py --build-splits     # regenerate splits/deform360_classes.json
    python data/dataloader.py                    # split table + smoke test
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Point this at .../deform360_processed/processed, or set DEFORM360_ROOT, or
# pass --root / root= . Left as a placeholder so no one's scratch path is baked
# into the repo.
DEFAULT_ROOT = os.environ.get("DEFORM360_ROOT", "PATH TO THE DATA")
_HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_FILE = os.path.join(_HERE, "splits", "deform360_classes.json")
INDEX_FILE = os.path.join(_HERE, "splits", "deform360_index.json")

# --------------------------------------------------------------------------- #
# The split. Frozen on purpose: regenerating it silently changes what "test"
# means, and every number measured before the change stops being comparable.
# Built once with build_class_splits() under a per-family quota, so each
# material family is split ~80/5/15 and none of them sits entirely in train.
# 185 classes (146-frog is under the 512-point floor and drops out).
#   train 149 classes / 181,741 window frames  77.7%
#   val     9 classes /  16,005 window frames   6.8%
#   test   27 classes /  36,123 window frames  15.4%
# --------------------------------------------------------------------------- #

TRAIN_CLASSES = (
    # cloth
    "008-pink-cloth", "009-yellow-cloth", "011-green-cloth", "012-hat-cloth",
    "013-glove-cloth", "016-shirt-cloth", "017-chessboard-cloth",
    "022-handkerchief", "023-cleaning-cloth", "024-glass-cleaner-cloth",
    "030-bandage-cloth", "031-cotton-cloth", "037-mop-cloth", "038-mat-cloth",
    "039-bday-hat", "042-necktie-cloth", "066-glove-half-black-cloth",
    "082-curtain-cloth", "083-blanket-cloth", "084-apron-cloth",
    "085-scarf-cloth", "086-cotton-scarf-cloth", "098-beach-ball-cloth",
    "107-mitt-cloth", "108-drying-mat-cloth", "109-pouch-cloth",
    "110-shower-cap-cloth", "111-headband-cloth", "112-wristband-cloth",
    "113-collar", "115-cotton-gauze-cloth", "119-seal-cloth",
    "122-sheets-cloth", "133-hiking-glove-cloth", "142-shoe-sole-cloth",
    "144-jar-opener-cloth", "157-sack-cloth", "158-jewelry-pouch-cloth",
    "165-glove-yellow-cloth", "167-glove-gray-cloth", "169-pencilcase-cloth",
    "181-belt", "183-shower-cap-transparent-cloth",
    # foam
    "029-foam-cloth", "047-rectangle-sponge", "048-butter-sponge",
    "056-makeup-sponge", "057-kitchen-sponge", "097-pillow", "105-clay-cloth",
    "116-hydrogel-patch-cloth", "128-stress-cube", "130-stress-donut",
    "135-makeup-sponge", "136-foam-letters-cloth", "138-sponge-stamps",
    "141-eraser", "152-slime", "155-crystal-slime", "188-foam-roll-small",
    # food
    "060-bread-cloth", "065-pita-bread-cloth", "095-watermelon", "153-cake",
    "185-cheese",
    # other
    "003-cable", "006-fur", "049-ball", "050-boxing", "051-cube",
    "053-squeezer", "054-toothpaste", "059-shoe", "061-cup", "064-box",
    "075-leather", "080-wool", "093-squeezable-fruit", "094-ring",
    "099-teeth", "106-baking-mat", "127-pen-grip", "134-earplug",
    "147-baking-mold", "177-bottle-cover", "180-box-big",
    # paper
    "032-teabag-cloth", "036-napkin-cloth", "041-wrap-paper-cloth",
    "058-roll-napkin", "124-tulle-fabric-cloth", "137-kitchen-napkin-cloth",
    "148-crepe-paper-cloth", "149-sticker-paper-cloth",
    "150-shredded-packing-paper-cloth", "151-parchment-paper-cloth",
    "172-napkin-case-cloth",
    # plastic
    "004-rubber-band", "014-glove-vinyl-cloth", "015-airbag-cloth",
    "018-trashbag-cloth", "019-trashbag-plastic-cloth", "021-bag-cloth",
    "025-bag-small-cloth", "027-umbrella-bag-cloth", "028-ziplog-cloth",
    "034-plastic-bag-cloth", "038-black-bag-cloth", "139-rubber-ball",
    "140-rubber-glove-cloth", "143-silicone-wristband", "145-rubber-toy",
    "156-mesh-produce-bag-cloth", "161-tube", "162-straw",
    "175-plastic-bag-cloth", "176-candy-packet-cloth",
    "182-plastic-sheets-cloth",
    # plush
    "044-doll", "045-cat", "052-rubber-duck", "088-snake", "096-octopus",
    "100-puppet", "120-bread-plush", "121-croissant-plush", "125-rabbit",
    "131-animal-toy", "163-bear", "164-sheep", "168-cat-big", "170-spider",
    "171-penguin", "186-monster", "187-white-bear", "189-bear-big",
    # rope
    "001-rope", "002-rope-silk", "067-paracord", "068-nylon-rope",
    "069-jump-rope", "071-climbing-rope", "072-cotton-clohesline",
    "073-shoelace", "074-string", "077-hemp-rope", "078-fishing-line",
    "081-stripe-rope", "174-chain",
)

VAL_CLASSES = (
    # cloth
    "010-orange-cloth", "129-pack-coaster-cloth",
    # foam
    "046-sponge",
    # food
    "062-banana",
    # other
    "063-flower",
    # paper
    "118-envelope-cloth",
    # plastic
    "117-bubble-wrap-cloth",
    # plush
    "090-sloth",
    # rope
    "005-thread",
)

TEST_CLASSES = (
    # cloth
    "020-cutting-mat-cloth", "026-sock-cloth", "033-mask-cloth",
    "035-wipe-cloth", "091-net-cloth", "103-ice-pack-cloth",
    "166-glove-green-cloth", "178-bottle-accessory-cloth",
    # foam
    "030-foam-flat-cloth", "102-stress-ball", "184-foam-roller-thick-cloth",
    # food
    "055-lettuce-cloth",
    # other
    "007-feather", "089-football", "104-alloy", "159-purse",
    # paper
    "040-paper-cloth", "173-poster-paper-cloth",
    # plastic
    "076-rubber-bands", "087-plastic-bag-blue-cloth", "114-finger-wrap-cloth",
    "160-hose",
    # plush
    "043-dog", "092-squirrel", "126-jellyfish",
    # rope
    "079-chain-metal", "123-pipe-cleaner",
)

CLASS_SPLIT: Dict[str, str] = {
    **{c: "train" for c in TRAIN_CLASSES},
    **{c: "val" for c in VAL_CLASSES},
    **{c: "test" for c in TEST_CLASSES},
}

# Episodes whose every frame holds zero points. Dead in the published data.
BROKEN = {
    "016-shirt-cloth/episode_0", "016-shirt-cloth/episode_2",
    "085-scarf-cloth/episode_3", "085-scarf-cloth/episode_6",
}

def check_root(root: str) -> None:
    """Fail early and say what to fix, instead of a FileNotFoundError mid-epoch."""
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"Deform360 root {root!r} does not exist. Set DEFAULT_ROOT at the top "
            f"of this file, export DEFORM360_ROOT, or pass --root / root=. It "
            f"should be the directory holding 001-rope/, 002-rope-silk/, ...")


def scan_episodes(root: str = DEFAULT_ROOT, min_points: int = 512) -> List[Dict]:
    """One record per usable episode, read from the json sidecars.

    Cheap enough to run live (~1.6k json reads plus one npz header each), but
    cache_index() stores it so training jobs start instantly.
    """
    check_root(root)
    out = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for ep in sorted(os.listdir(cdir), key=lambda s: int(s.split("_")[1])):
            key = f"{cls}/{ep}"
            if key in BROKEN:
                continue
            edir = os.path.join(cdir, ep)
            with open(os.path.join(edir, "metadata.json")) as f:
                md = json.load(f)
            with open(os.path.join(edir, "split.json")) as f:
                sp = json.load(f)
            frames = sorted(os.listdir(os.path.join(edir, "pcd_clean")))
            n_pts = int(np.load(os.path.join(edir, "pcd_clean", frames[0]))["pts"].shape[0])
            if n_pts < min_points:
                continue
            out.append(dict(
                cls=cls, ep=ep, key=key, n_frames=len(frames), n_points=n_pts,
                fps=int(md["fps"]),
                start=int(md["start_frame"]), end=int(md["end_frame"]),
                # split.json ranges are half-open and partition the window ~80/20
                train_range=[int(sp["train"][0]), int(sp["train"][1])],
                test_range=[int(sp["test"][0]), int(sp["test"][1])],
            ))
    return out


def cache_index(root: str = DEFAULT_ROOT, path: str = INDEX_FILE,
                refresh: bool = False, min_points: int = 512) -> List[Dict]:
    if os.path.exists(path) and not refresh:
        with open(path) as f:
            return json.load(f)
    eps = scan_episodes(root, min_points)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(eps, f)
    return eps


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #

def build_class_splits(episodes: Sequence[Dict],
                       fractions=(0.70, 0.10, 0.20)) -> Dict[str, str]:
    """Assign whole object classes to train/val/test.

    Class-disjoint, because consecutive frames of one episode are near-identical
    and even two episodes of the same object share its geometry: anything finer
    than a per-object split measures memorisation, not scene-flow generalisation.

    Classes are walked largest-first and handed to whichever split is furthest
    below its quota, measured in interaction-window frames (roughly, in training
    pairs). Deterministic -- no seed, ties broken by name.
    """
    frames: Dict[str, int] = {}
    for e in episodes:
        frames[e["cls"]] = frames.get(e["cls"], 0) + (e["end"] - e["start"] + 1)
    total = sum(frames.values())
    names = ("train", "val", "test")
    quota = {n: f * total for n, f in zip(names, fractions)}
    have = {n: 0.0 for n in names}

    assign = {}
    for cls in sorted(frames, key=lambda c: (-frames[c], c)):
        pick = min(names, key=lambda n: (have[n] - quota[n]) / max(quota[n], 1.0))
        assign[cls] = pick
        have[pick] += frames[cls]
    return dict(sorted(assign.items()))


def write_splits(root: str = DEFAULT_ROOT, path: str = SPLIT_FILE,
                 fractions=(0.70, 0.10, 0.20)) -> Dict[str, str]:
    """Regenerate the allocation and write it to json.

    Not what the loader reads -- CLASS_SPLIT is. Use this only to propose a new
    split; adopting it means pasting the result into the constant above and
    re-running everything you had already measured.
    """
    eps = cache_index(root)
    assign = build_class_splits(eps, fractions)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"fractions": list(fractions), "assign": assign}, f, indent=1)
    return assign


def write_split_files(root: str = DEFAULT_ROOT, out_dir: Optional[str] = None,
                      index_file: str = INDEX_FILE) -> Dict[str, str]:
    """Dump splits/{train,val,test}.json from the frozen CLASS_SPLIT.

    Derived artifacts, for scripts and collaborators that want a plain list
    rather than a python import -- CLASS_SPLIT stays the source of truth, and
    these are rewritten from it, never read back by the loader.
    """
    out_dir = out_dir or os.path.join(_HERE, "splits")
    os.makedirs(out_dir, exist_ok=True)
    eps = cache_index(root, index_file)
    written = {}
    for split in ("train", "val", "test"):
        classes = sorted(c for c, v in CLASS_SPLIT.items() if v == split)
        mine = [e for e in eps if CLASS_SPLIT.get(e["cls"]) == split]
        path = os.path.join(out_dir, f"{split}.json")
        with open(path, "w") as f:
            json.dump({
                "split": split,
                "num_classes": len(classes),
                "num_episodes": len(mine),
                "window_frames": sum(e["end"] - e["start"] + 1 for e in mine),
                "classes": classes,
                "episodes": [e["key"] for e in mine],
            }, f, indent=1)
        written[split] = path
    return written


def load_splits(path: Optional[str] = None,
                root: str = DEFAULT_ROOT) -> Dict[str, str]:
    """The frozen CLASS_SPLIT, or a json override if `path` names one.

    Nothing regenerates on its own: a fresh allocation is something you ask for
    with write_splits()/--build-splits, and then you own the consequences for
    anything already measured.
    """
    if path is None:
        return dict(CLASS_SPLIT)
    with open(path) as f:
        return json.load(f)["assign"]


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #

class Deform360Flow(Dataset):
    """Consecutive-frame point cloud pairs with exact per-point flow.

    Args:
        split: train | val | test | all.
        protocol: "object"   -- held-out object classes (default; see
                                build_class_splits for why).
                  "temporal" -- the dataset's own per-episode split.json: every
                                class is seen, train is the early part of each
                                interaction and test the last ~20%. Use it for a
                                seen-object comparison, not as the headline
                                number. val is carved from the tail of the train
                                range.
        num_points: points sampled per cloud. Clouds smaller than this are
            sampled with replacement.
        frame_gap: frames between the two clouds. 1 is ~1.7 mm of median motion;
            3-5 gives a harder, more KITTI-like displacement range.
        window: "interaction" keeps only metadata's start..end frames (the part
            where the object is being deformed); "full" uses the whole take.
        scale: multiply positions and flow by this. Keep 1.0 for metres; a model
            tuned on KITTI scale may prefer ~10.
        augment: random SO(3) rotation + per-cloud scale + jitter, train only.
        deterministic: seed sampling from the item index, so val/test are fixed.
    """

    def __init__(self,
                 split: str = "train",
                 root: str = DEFAULT_ROOT,
                 protocol: str = "object",
                 num_points: int = 2048,
                 num_points2: Optional[int] = None,
                 frame_gap: int = 1,
                 window: str = "interaction",
                 stride: int = 1,
                 scale: float = 1.0,
                 center: bool = True,
                 augment: Optional[bool] = None,
                 deterministic: Optional[bool] = None,
                 seed: int = 0,
                 split_file: Optional[str] = None,
                 index_file: str = INDEX_FILE,
                 episodes: Optional[List[Dict]] = None):
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"unknown split {split!r}")
        if protocol not in ("object", "temporal"):
            raise ValueError(f"unknown protocol {protocol!r}")
        check_root(root)
        self.root, self.split, self.protocol = root, split, protocol
        self.num_points, self.frame_gap, self.window = num_points, frame_gap, window
        self.num_points2 = num_points2 or num_points
        self.epoch = 0
        self.scale, self.center, self.seed = scale, center, seed
        self.augment = (split == "train") if augment is None else augment
        self.deterministic = (split != "train") if deterministic is None else deterministic

        eps = episodes if episodes is not None else cache_index(root, index_file)
        if protocol == "object":
            assign = load_splits(split_file, root)
            eps = [e for e in eps if split == "all" or assign.get(e["cls"]) == split]

        self.episodes = eps
        self.pairs: List[tuple] = []          # (episode idx, first frame t)
        for i, e in enumerate(eps):
            for t in range(*self._frame_range(e), stride):
                self.pairs.append((i, t))
        if not self.pairs:
            raise RuntimeError(f"no pairs for split={split} protocol={protocol}")
        self._rng = None

    def set_epoch(self, epoch: int) -> None:
        """Re-seed the training streams per epoch.

        Call it before each epoch: augmentation then differs between epochs but
        is identical across reruns of the same seed. Without it the workers are
        rebuilt from the same seed every epoch (persistent_workers=False) and
        would replay the same augmentations.
        """
        self.epoch, self._rng = epoch, None

    def _frame_range(self, e: Dict) -> tuple:
        """[lo, hi) over valid *first* frames of a pair, for this split."""
        if self.window == "full":
            lo, hi = 0, e["n_frames"]
        else:
            lo, hi = e["start"], e["end"] + 1
        if self.protocol == "temporal" and self.split != "all":
            tr_lo, tr_hi = e["train_range"]
            if self.split == "test":
                lo, hi = e["test_range"]
            else:
                # last 15% of the train range is validation
                cut = tr_hi - max(1, int(0.15 * (tr_hi - tr_lo)))
                lo, hi = (tr_lo, cut) if self.split == "train" else (cut, tr_hi)
        lo, hi = max(lo, 0), min(hi, e["n_frames"])
        return lo, max(lo, hi - self.frame_gap)

    def __len__(self) -> int:
        return len(self.pairs)

    def _frame(self, e: Dict, t: int) -> Dict[str, np.ndarray]:
        f = os.path.join(self.root, e["cls"], e["ep"], "pcd_clean", f"{t:06d}.npz")
        return np.load(f)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.deterministic:
            rng = np.random.default_rng([self.seed, idx])
        else:
            if self._rng is None:                     # one stream per worker
                info = torch.utils.data.get_worker_info()
                wid = info.id if info is not None else 0
                self._rng = np.random.default_rng([self.seed, self.epoch, wid])
            rng = self._rng

        ei, t = self.pairs[idx]
        e = self.episodes[ei]
        a, b = self._frame(e, t), self._frame(e, t + self.frame_gap)
        p1, p2 = a["pts"].astype(np.float32), b["pts"].astype(np.float32)

        # Row i is the same particle in both frames, so the flow of the points
        # we keep from cloud 1 is read straight off cloud 2 with the same rows.
        n = p1.shape[0]
        n2 = self.num_points2
        i1 = rng.choice(n, self.num_points, replace=n < self.num_points)
        i2 = rng.choice(n, n2, replace=n < n2)
        pc1, flow = p1[i1], p2[i1] - p1[i1]
        pc2 = p2[i2]                       # independent sample: no index shortcut

        if self.center:
            c = pc1.mean(0, keepdims=True)
            pc1, pc2 = pc1 - c, pc2 - c
        if self.augment:
            pc1, pc2, flow = self._augment(pc1, pc2, flow, rng)
        if self.scale != 1.0:
            pc1, pc2, flow = pc1 * self.scale, pc2 * self.scale, flow * self.scale

        return {
            "pc1": torch.from_numpy(np.ascontiguousarray(pc1, np.float32)),
            "pc2": torch.from_numpy(np.ascontiguousarray(pc2, np.float32)),
            "flow": torch.from_numpy(np.ascontiguousarray(flow, np.float32)),
            "cls": e["cls"], "episode": e["ep"], "frame": t,
        }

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
        # jitter the observations but not the target
        pc1 = pc1 + rng.normal(0, 0.001, pc1.shape).astype(np.float32)
        pc2 = pc2 + rng.normal(0, 0.001, pc2.shape).astype(np.float32)
        return pc1, pc2, flow


def set_seed(seed: int = 0, deterministic_torch: bool = False) -> None:
    """Seed python, numpy and torch (host + all CUDA devices).

    Call once at the start of a run. deterministic_torch also pins cuDNN, which
    costs throughput but removes the last source of run-to-run drift.
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _worker_init(worker_id: int, base_seed: int = 0) -> None:
    """Give each worker its own reproducible stream.

    torch seeds workers from the loader's generator, but numpy and python's
    `random` are forked unseeded, so every worker would otherwise draw the same
    augmentations. The dataset's own sampling RNG keys off (seed, epoch,
    worker_id) and does not depend on this.
    """
    s = (base_seed + worker_id) % (2 ** 31)
    np.random.seed(s)
    random.seed(s)


def make_dataloader(split: str = "train", batch_size: int = 8, num_workers: int = 8,
                    root: str = DEFAULT_ROOT, seed: int = 0,
                    shuffle: Optional[bool] = None, **kw) -> DataLoader:
    """DataLoader whose shuffling, worker streams and sampling all key off `seed`.

    Every split is shuffled by default: the index is ordered by episode, so an
    unshuffled batch is eight near-identical frames of one object. The order is
    still reproducible -- it comes from a generator seeded with `seed` -- and
    each item's own subsampling is keyed to its index, so val/test content does
    not change with the order. Pass shuffle=False to walk episodes in sequence.

    Same seed + same epoch -> byte-identical batches, whatever num_workers is.
    Call `loader.dataset.set_epoch(e)` each epoch to vary augmentation. Keep one
    loader and iterate it across epochs: its shuffle generator advances, so the
    sample order changes. If you rebuild the loader every epoch instead, pass
    `seed + epoch`, or the order repeats.
    """
    ds = Deform360Flow(split=split, root=root, seed=seed, **kw)
    train = split == "train"
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size,
        shuffle=True if shuffle is None else shuffle,
        drop_last=train, num_workers=num_workers, pin_memory=True,
        generator=gen,
        worker_init_fn=functools.partial(_worker_init, base_seed=seed),
        persistent_workers=num_workers > 0)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _report(root: str, split_file: Optional[str] = None):
    eps = cache_index(root)
    assign = load_splits(split_file, root)
    rows: Dict[str, List[int]] = {}
    for e in eps:
        r = rows.setdefault(assign[e["cls"]], [0, 0, 0])
        r[0] += 1
        r[1] += e["end"] - e["start"] + 1
        r[2] += e["n_frames"]
    ncls: Dict[str, int] = {}
    for c, s in assign.items():
        ncls[s] = ncls.get(s, 0) + 1
    tot = sum(r[1] for r in rows.values())
    print(f"{'split':6s} {'classes':>8s} {'episodes':>9s} {'window frames':>14s} "
          f"{'share':>7s} {'all frames':>11s}")
    for s in ("train", "val", "test"):
        r = rows.get(s, [0, 0, 0])
        print(f"{s:6s} {ncls.get(s,0):8d} {r[0]:9d} {r[1]:14,d} "
              f"{100*r[1]/tot:6.1f}% {r[2]:11,d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--build-splits", action="store_true",
                    help="propose a fresh allocation into "
                         "splits/deform360_classes.json and rebuild the index "
                         "(does NOT change what the loader uses -- CLASS_SPLIT does)")
    ap.add_argument("--write-split-files", action="store_true",
                    help="dump splits/{train,val,test}.json from CLASS_SPLIT")
    ap.add_argument("--protocol", default="object", choices=("object", "temporal"))
    ap.add_argument("--num-points", type=int, default=2048)
    ap.add_argument("--frame-gap", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.build_splits:
        cache_index(args.root, refresh=True)
        write_splits(args.root)
        print(f"wrote {INDEX_FILE}\nwrote {SPLIT_FILE}")

    if args.write_split_files:
        for split, path in write_split_files(args.root).items():
            print(f"wrote {path}")

    _report(args.root, SPLIT_FILE if args.build_splits else None)

    print(f"\nsmoke test (protocol={args.protocol}, gap={args.frame_gap}):")
    for split in ("train", "val", "test"):
        ds = Deform360Flow(split, root=args.root, protocol=args.protocol,
                           num_points=args.num_points, frame_gap=args.frame_gap)
        print(f"  {split:5s} {len(ds):8,d} pairs from {len(ds.episodes):5d} episodes")
    set_seed(args.seed)
    mk = lambda seed, workers=4: make_dataloader(
        "train", batch_size=args.batch_size, num_workers=workers, seed=seed,
        protocol=args.protocol, num_points=args.num_points,
        frame_gap=args.frame_gap)
    dl = mk(args.seed)
    b = next(iter(dl))
    f = torch.norm(b["flow"], dim=-1)
    print(f"  batch: pc1{tuple(b['pc1'].shape)} pc2{tuple(b['pc2'].shape)} "
          f"flow{tuple(b['flow'].shape)}")
    print(f"  |flow| m: mean={f.mean():.5f} p50={f.median():.5f} max={f.max():.5f}")
    print(f"  first items: {b['cls'][:3]} {b['episode'][:3]} {b['frame'][:3].tolist()}")

    same = next(iter(mk(args.seed)))
    other = next(iter(mk(args.seed + 1)))
    procs = next(iter(mk(args.seed, workers=2)))
    print(f"  seed {args.seed} reproducible: "
          f"{torch.equal(b['pc1'], same['pc1']) and b['cls'] == same['cls']}"
          f" | across num_workers: "
          f"{torch.equal(b['pc1'], procs['pc1']) and b['cls'] == procs['cls']}"
          f" | seed {args.seed+1} differs: {b['cls'] != other['cls']}")


if __name__ == "__main__":
    main()
