"""PointPWC-Net (Wu et al., ECCV 2020) in plain PyTorch, as a supervised baseline.

    W. Wu, Z. Y. Wang, Z. Li, W. Liu, L. Fuxin. "PointPWC-Net: Cost Volume on
    Point Clouds for (Self-)Supervised Scene Flow Estimation." ECCV 2020.

The official code (github.com/DylanWusee/PointPWC) needs PyTorch 1.5 and
compiled CUDA ops for sampling and grouping. This is a reimplementation that
follows the paper with plain torch ops (cdist/topk, a loop for furthest point
sampling), which is fast enough at the ~2k points used here and runs in any
recent PyTorch. Trained from scratch on Deform360 (no pretrained weights).

What follows the paper:
    4-level pyramid, each level downsampled x4 by furthest point sampling and
    a PointConv layer; coarser features upsampled and concatenated back in;
    patch-to-patch cost volume with 16 neighbours on both sides; inverse-
    distance upsampling of the flow; warping cloud 1 by the upsampled flow
    before the next cost volume; one flow predictor per level (PointConv
    layers then an MLP); multi-scale loss  sum_l alpha_l sum_p ||f_l(p) - gt_l(p)||_2
    with alpha = (0.02, 0.04, 0.08, 0.16) from finest to coarsest, not squared.

What is our choice (the paper leaves it open or it differs for this data):
    input is xyz only (no colour); channel widths 32/64/128/256; each level
    predicts a correction added to the upsampled flow from the level below;
    neighbour sums replaced by means. Batch norm after every layer, as in the
    official code: it standardises each channel across points, which is what
    keeps the features informative at Deform360's millimetre scale.

Units: the network works in whatever units it is given and returns flow in
the same units. Deform360 is fed at --scale 100 (centimetres), as in eval_flow.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHA = (0.02, 0.04, 0.08, 0.16)


# --------------------------------------------------------------------------- #
# point ops (plain torch)
# --------------------------------------------------------------------------- #

def knn(query: torch.Tensor, ref: torch.Tensor, k: int) -> torch.Tensor:
    """(B,M,3), (B,N,3) -> (B,M,k) indices into ref of each query's k nearest."""
    return torch.cdist(query, ref).topk(k, dim=-1, largest=False).indices


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x (B,N,C), idx (B,...) -> (B,...,C)."""
    B = x.shape[0]
    flat = idx.reshape(B, -1)
    out = x.gather(1, flat[..., None].expand(-1, -1, x.shape[-1]))
    return out.reshape(*idx.shape, x.shape[-1])


@torch.no_grad()
def furthest_point_sample(xyz: torch.Tensor, m: int) -> torch.Tensor:
    """(B,N,3) -> (B,m) indices. Starts from point 0 (the loader's sampling is
    already random, so the start point is too)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device, dtype=xyz.dtype)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    rows = torch.arange(B, device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        c = xyz[rows, far][:, None]
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def upsample(dst: torch.Tensor, src: torch.Tensor, x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Inverse-distance interpolation of x (on src points) onto dst points."""
    d, idx = torch.cdist(dst, src).topk(min(k, src.shape[1]), dim=-1, largest=False)
    w = 1.0 / (d + 1e-8)
    w = w / w.sum(-1, keepdim=True)
    return (gather(x, idx) * w[..., None]).sum(2)


class BN(nn.Module):
    """BatchNorm over the last (channel) dim of a (..., C) tensor: each channel
    is standardised across every point in the batch, as the official code does."""

    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.reshape(-1, x.shape[-1])).reshape(x.shape)


def mlp(sizes: List[int]) -> nn.Sequential:
    layers: List[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), BN(b), nn.LeakyReLU(0.1, inplace=True)]
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #

class WeightNet(nn.Module):
    """Learned weights from a relative position (the PointConv kernel)."""

    def __init__(self, out: int, hidden: Tuple[int, ...] = (8, 8)):
        super().__init__()
        sizes = [3, *hidden, out]
        layers: List[nn.Module] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), BN(b), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, rel: torch.Tensor) -> torch.Tensor:
        return self.net(rel)


class PointConv(nn.Module):
    """PointConv over each centre's k nearest points. cin may be 0 (xyz only)."""

    def __init__(self, cin: int, cout: int, k: int = 16, wout: int = 16):
        super().__init__()
        self.k = k
        self.wnet = WeightNet(wout)
        self.lin = nn.Linear((cin + 3) * wout, cout)
        self.norm = BN(cout)

    def forward(self, xyz: torch.Tensor, feat: Optional[torch.Tensor],
                centres: Optional[torch.Tensor] = None) -> torch.Tensor:
        centres = xyz if centres is None else centres
        idx = knn(centres, xyz, min(self.k, xyz.shape[1]))
        rel = gather(xyz, idx) - centres[:, :, None]                 # (B,M,K,3)
        f = rel if feat is None else torch.cat([rel, gather(feat, idx)], -1)
        w = self.wnet(rel)                                           # (B,M,K,W)
        out = torch.einsum("bmkc,bmkw->bmcw", f, w).flatten(2) / idx.shape[-1]
        return F.leaky_relu(self.norm(self.lin(out)), 0.1)


class CostVolume(nn.Module):
    """Patch-to-patch cost volume (the paper's Eq. 3).

    Point-to-patch: each point p_i of cloud 1 against its k nearest q_j in cloud 2,
    cost = MLP(f_i, g_j, q_j - p_i), weighted by W_Q(q_j - p_i) and summed.
    Patch-to-patch: each p_c then sums those over its own k nearest p_i in
    cloud 1, weighted by W_P(p_i - p_c).
    """

    def __init__(self, c1: int, c2: int, out: Tuple[int, ...] = (128, 64), k: int = 16):
        super().__init__()
        self.k = k
        self.mlp = mlp([c1 + c2 + 3, *out])
        self.w_q = WeightNet(out[-1])
        self.w_p = WeightNet(out[-1])

    def forward(self, xyz1, xyz2, f1, f2) -> torch.Tensor:
        k2 = min(self.k, xyz2.shape[1])
        idx = knn(xyz1, xyz2, k2)
        rel = gather(xyz2, idx) - xyz1[:, :, None]
        cost = self.mlp(torch.cat([f1[:, :, None].expand(-1, -1, k2, -1),
                                   gather(f2, idx), rel], -1))
        p2p = (self.w_q(rel) * cost).mean(2)                         # (B,N,D)
        k1 = min(self.k, xyz1.shape[1])
        idx = knn(xyz1, xyz1, k1)
        rel = gather(xyz1, idx) - xyz1[:, :, None]
        return (self.w_p(rel) * gather(p2p, idx)).mean(2)


class FlowPredictor(nn.Module):
    """PointConv layers to merge locally, then an MLP to a 3-vector per point."""

    def __init__(self, cin: int, k: int = 16, convs=(128, 128), head=(128, 64)):
        super().__init__()
        self.convs = nn.ModuleList()
        c = cin
        for h in convs:
            self.convs.append(PointConv(c, h, k))
            c = h
        self.head = mlp([c, *head])
        self.out = nn.Linear(head[-1], 3)
        self.out_channels = head[-1]

    def forward(self, xyz, x) -> Tuple[torch.Tensor, torch.Tensor]:
        for conv in self.convs:
            x = conv(xyz, x)
        x = self.head(x)
        return x, self.out(x)


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #

class PointPWC(nn.Module):
    def __init__(self, k: int = 16, ch=(32, 64, 128, 256), down: int = 4,
                 cost_out=(128, 64)):
        super().__init__()
        self.k, self.ch, self.down = k, ch, down
        L = len(ch)
        # feature pyramid: level 0 at full resolution, then x`down` per level
        self.enc = nn.ModuleList([PointConv(0, ch[0], k)] +
                                 [PointConv(ch[i - 1], ch[i], k) for i in range(1, L)])
        # coarser features upsampled back into each finer level
        self.dec = nn.ModuleList([nn.Linear(ch[i + 1], ch[i]) for i in range(L - 1)])
        cf = [2 * ch[i] for i in range(L - 1)] + [ch[-1]]           # concatenated widths
        self.cost = nn.ModuleList([CostVolume(cf[i], cf[i], cost_out, k) for i in range(L)])
        D = cost_out[-1]
        self.pred = nn.ModuleList()
        for i in range(L):
            extra = 0 if i == L - 1 else 3 + 64                     # up flow + up predictor feat
            self.pred.append(FlowPredictor(cf[i] + D + extra, k))

    def pyramid(self, xyz: torch.Tensor):
        """Points, features and indices (into the level above) at every level."""
        pts, feats, idxs = [xyz], [self.enc[0](xyz, None)], [None]
        for i in range(1, len(self.ch)):
            m = max(1, pts[-1].shape[1] // self.down)
            idx = furthest_point_sample(pts[-1], m)
            new = gather(pts[-1], idx)
            feats.append(self.enc[i](pts[-1], feats[-1], centres=new))
            pts.append(new)
            idxs.append(idx)
        # top-down: concatenate upsampled coarser features
        cfeat = [None] * len(self.ch)
        cfeat[-1] = feats[-1]
        for i in range(len(self.ch) - 2, -1, -1):
            up = self.dec[i](upsample(pts[i], pts[i + 1], feats[i + 1]))
            cfeat[i] = torch.cat([feats[i], up], -1)
        return pts, cfeat, idxs

    def forward(self, pc1: torch.Tensor, pc2: torch.Tensor) -> Dict:
        """pc1 (B,N,3), pc2 (B,M,3). Returns flows finest -> coarsest and the
        indices that take level-0 points to each level (for the loss)."""
        p1, f1, i1 = self.pyramid(pc1)
        p2, f2, _ = self.pyramid(pc2)
        L = len(self.ch)
        flows: List[torch.Tensor] = [None] * L
        flow, pfeat = None, None
        for l in range(L - 1, -1, -1):
            if flow is None:
                cost = self.cost[l](p1[l], p2[l], f1[l], f2[l])
                pfeat, flow = self.pred[l](p1[l], torch.cat([f1[l], cost], -1))
            else:
                up_flow = upsample(p1[l], p1[l + 1], flow)
                up_feat = upsample(p1[l], p1[l + 1], pfeat)
                cost = self.cost[l](p1[l] + up_flow, p2[l], f1[l], f2[l])   # warp cloud 1
                pfeat, delta = self.pred[l](p1[l], torch.cat([f1[l], cost, up_flow, up_feat], -1))
                flow = up_flow + delta
            flows[l] = flow
        # indices from level 0 to every level, composed
        to_level = [None]
        for l in range(1, L):
            prev = to_level[-1]
            to_level.append(i1[l] if prev is None else prev.gather(1, i1[l]))
        return {"flow": flows[0], "flows": flows, "to_level": to_level}


def multiscale_loss(out: Dict, gt: torch.Tensor, alpha=ALPHA) -> torch.Tensor:
    """sum_l alpha_l * sum over points of ||pred - gt||_2, averaged over the batch."""
    total = gt.new_zeros(())
    for a, f, idx in zip(alpha, out["flows"], out["to_level"]):
        g = gt if idx is None else gather(gt, idx)
        total = total + a * (f - g).norm(dim=-1).sum(-1).mean()
    return total


def save_ckpt(path: str, model: PointPWC, **extra) -> None:
    torch.save({"model": model.state_dict(),
                "config": {"k": model.k, "ch": list(model.ch), "down": model.down},
                **extra}, path)


def load_pointpwc(path: str, device="cpu") -> PointPWC:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = PointPWC(k=cfg.get("k", 16), ch=tuple(cfg.get("ch", (32, 64, 128, 256))),
                     down=cfg.get("down", 4)).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()
