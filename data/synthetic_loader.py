"""Serve synthetic episodes through dataloader.py, plus the true stiffness.

    from data.synthetic_loader import make_synthetic_dataloader
    dl = make_synthetic_dataloader("data/synthetic_data", batch_size=8,
                                   num_points=2048, frame_gap=5)
    for b in dl:
        b["pc1"], b["pc2"], b["flow"]   # (B,N,3) metres, exactly as for Deform360
        b["stiffness"]                  # (B,N) Young's modulus in Pa, for pc1's points

Synthetic classes are not in CLASS_SPLIT, so they are served with split="all"
from their own episode scan, never from the cached Deform360 index.

__getitem__ repeats Deform360Flow.__getitem__ with one extra line (the
stiffness of the sampled points). If that method changes, change this too.

    python data/synthetic_loader.py                   # smoke test on data/synthetic_data/
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .dataloader import Deform360Flow, scan_episodes
except ImportError:                 # run directly: python data/synthetic_loader.py
    from dataloader import Deform360Flow, scan_episodes


class SyntheticFlow(Deform360Flow):
    def __init__(self, root, min_points=512, **kw):
        kw.setdefault("split", "all")
        kw.setdefault("augment", False)
        super().__init__(root=root, episodes=scan_episodes(root, min_points), **kw)
        self._E = {}

    def _stiffness(self, e):
        if e["key"] not in self._E:
            path = os.path.join(self.root, e["cls"], e["ep"], "stiffness.npz")
            self._E[e["key"]] = np.load(path)["E"].astype(np.float32)
        return self._E[e["key"]]

    def __getitem__(self, idx):
        if self.deterministic:
            rng = np.random.default_rng([self.seed, idx])
        else:
            if self._rng is None:
                info = torch.utils.data.get_worker_info()
                wid = info.id if info is not None else 0
                self._rng = np.random.default_rng([self.seed, self.epoch, wid])
            rng = self._rng

        ei, t = self.pairs[idx]
        e = self.episodes[ei]
        a, b = self._frame(e, t), self._frame(e, t + self.frame_gap)
        p1, p2 = a["pts"].astype(np.float32), b["pts"].astype(np.float32)

        n, n2 = p1.shape[0], self.num_points2
        i1 = rng.choice(n, self.num_points, replace=n < self.num_points)
        i2 = rng.choice(n, n2, replace=n < n2)
        pc1, flow, pc2 = p1[i1], p2[i1] - p1[i1], p2[i2]
        stiff = self._stiffness(e)[i1]                    # the one extra line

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
            "stiffness": torch.from_numpy(np.ascontiguousarray(stiff, np.float32)),
            "cls": e["cls"], "episode": e["ep"], "frame": t,
        }


def make_synthetic_dataloader(root, batch_size=8, num_workers=4, seed=0,
                              shuffle=True, **kw):
    ds = SyntheticFlow(root, seed=seed, **kw)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=gen)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_data")
    dl = make_synthetic_dataloader(root, batch_size=4, num_workers=0, frame_gap=5)
    print(f"{len(dl.dataset)} pairs from {len(dl.dataset.episodes)} episodes")
    b = next(iter(dl))
    print({k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)})
    print("classes:", b["cls"], " stiffness range (Pa):",
          float(b["stiffness"].min()), "-", float(b["stiffness"].max()))
