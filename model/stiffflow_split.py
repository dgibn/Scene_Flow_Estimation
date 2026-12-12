"""
Stiffness-aware scene flow: two separate models, trained together with one combined loss.
Self-contained single file (no other project files needed).

  MotionModel     (shared PTv3, pc1 and pc2 encoded separately) : soft-match init flow -> flow^(0);
                                           refine(flow, log k, z): FiLM + residual update
                                           + stiffness-gated neighbourhood smoothing.
  StiffnessModel  (PTv3 over pc1+flow)   : PTv3 feats (+) kNN strain features -> log k (per point), z (global)
  JointModel                             : alternates   k,z = Stiffness(flow) ;  flow = Motion.refine(flow, k, z)

PTv3 backbone needs Pointcept (torch, spconv, torch_scatter, addict, timm; flash-attn optional).
With use_ptv3=False a tiny fallback backbone is used so everything else can be tested.
NOTE: not run end to end by the author; run the __main__ smoke test first, then check the PTv3
constructor kwargs against your Pointcept version.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import types
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
@dataclass
class SplitCfg:
    # geometry / backbone
    grid_size: float = 0.01          # voxel size in NORMALIZED units (clouds are scaled into the unit ball)
    use_ptv3: bool = True
    enable_flash: bool = True
    ptv3_in_pad: int = 8             # zero-pad PTv3 input channels to a multiple of this (0 = off)
    motion_size: str = "small"
    # "separate": pc1 and pc2 are encoded by the SAME PTv3 (shared weights) as independent clouds;
    #             soft_match is the only place they meet. Input = xyz only.
    # "concat":   (before 2026-12-09) one PTv3 pass over [pc1;pc2] with a 0/1 cloud flag. Its voxels
    #             merged pc1 with pc2 points (20% of pc1 points at grid 0.02). Kept only so older
    #             checkpoints still load: a cfg.json without this field means "concat".
    motion_encoder: str = "separate"
    stiff_size: str = "tiny"
    knn: int = 16
    # stiffness
    z_dim: int = 32
    logk_min: float = -3.0
    logk_max: float = 8.0
    detach_flow_for_stiffness: bool = False   # ablation: stiffness sees detached flow
    detach_stiff_for_motion: bool = False     # ablation: flow loss does not reach stiffness model
    # motion
    num_iters: int = 1               # outer (stiffness -> refine) iterations; each costs one stiffness PTv3 pass
    match_knn: int = 16
    match_sigma: float = 2e-3        # scale of squared-distance prior (normalized units^2)
    gate_max: float = 0.5            # max neighbourhood-smoothing weight
    stiff_start_step: int = 0        # motion-only warm-up before this step
    # loss weights
    w_arap: float = 0.05
    w_episode: float = 0.1
    w_family: float = 0.05
    w_chamfer: float = 0.0           # one-sided, optional
    # how ARAP acts on the flow (2026-12-11):
    #   "ratio": one term k*r/median(r) - log k (original). Its flow gradient is scaled by
    #            1/median(r) and grows as the flow gets more rigid; it collapsed sf_train to ~0 flow.
    #   "sqrt":  split. Stiffness side k*r/median(r) - log k with the flow detached (same k optimum);
    #            flow side k(detached)*sqrt(r), whose flow gradient stays bounded.
    arap_flow: str = "ratio"
    iter_gamma: float = 0.8          # deep-supervision decay (RAFT style)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def mlp(i: int, h: int, o: int, zero_last: bool = False) -> nn.Sequential:
    m = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero_last:
        nn.init.zeros_(m[-1].weight)
        nn.init.zeros_(m[-1].bias)
    return m


def symlog(x: torch.Tensor, gain: float = 1e3) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() * gain)


@torch.no_grad()
def knn_idx(x: torch.Tensor, k: int, chunk: int = 1024) -> torch.Tensor:
    """x: (B,N,3) -> (B,N,k) neighbour indices, self excluded."""
    out = []
    for s in range(0, x.shape[1], chunk):
        d = torch.cdist(x[:, s:s + chunk], x)
        out.append(d.topk(k + 1, dim=-1, largest=False).indices[..., 1:])
    return torch.cat(out, dim=1)


def _norm(x: torch.Tensor) -> torch.Tensor:
    """L2 norm over the last dim with a finite gradient at 0 (duplicate points give exact zeros)."""
    return (x.pow(2).sum(-1) + 1e-12).sqrt()


def gather_nbrs(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x: (B,N,C), idx: (B,N,K) -> (B,N,K,C)."""
    b = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[b, idx]


# ----------------------------------------------------------------------------
# Physical features on pc1
# ----------------------------------------------------------------------------
def strain_features(p: torch.Tensor, f: torch.Tensor, idx: torch.Tensor,
                    eps: float = 1e-6, min_edge: float = 1e-4) -> torch.Tensor:
    """
    Local deformation descriptors of flow f on points p (normalized units). Returns (B,N,8):
      mean|log edge-length ratio|, std of log ratio, mean |flow diff|, flow variance,
      divergence, curl norm, deviatoric (shear) norm, rigidity residual ||F^T F - I||.
    """
    with torch.autocast(device_type=p.device.type, enabled=False):
        p, f = p.float(), f.float()
        pn, fn = gather_nbrs(p, idx), gather_nbrs(f, idx)       # (B,N,K,3)
        dp = pn - p[:, :, None]
        df = fn - f[:, :, None]
        len_raw = _norm(dp)
        valid = (len_raw > min_edge).to(p.dtype)      # zero-length edges come from duplicated points
        cnt = valid.sum(-1).clamp_min(1.0)
        len_q = _norm(dp + df)
        logr = torch.log((len_q / len_raw.clamp_min(eps)).clamp_min(eps)) * valid
        mean_lr = logr.sum(-1) / cnt
        f1 = logr.abs().sum(-1) / cnt
        f2 = ((((logr - mean_lr[..., None]) * valid) ** 2).sum(-1) / cnt + 1e-12).sqrt()
        f3 = _norm(df).mean(-1)
        f4 = fn.var(dim=2, unbiased=False).sum(-1)

        # local least-squares Jacobian J: df ~ J dp (ridge-regularised; surfaces are near-planar)
        A = torch.einsum("bnki,bnkj->bnij", df, dp)
        Bm = torch.einsum("bnki,bnkj->bnij", dp, dp)
        lam = 1e-3 * Bm.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-12
        eye = torch.eye(3, device=p.device, dtype=p.dtype)
        J = torch.linalg.solve(Bm + lam * eye, A.transpose(-1, -2)).transpose(-1, -2)

        div = J.diagonal(dim1=-2, dim2=-1).sum(-1)
        skew = 0.5 * (J - J.transpose(-1, -2))
        sym = 0.5 * (J + J.transpose(-1, -2))
        curl = skew.flatten(-2).norm(dim=-1)
        shear = (sym - div[..., None, None] / 3.0 * eye).flatten(-2).norm(dim=-1)
        Fm = eye + J
        rigid = (Fm.transpose(-1, -2) @ Fm - eye).flatten(-2).norm(dim=-1)

        feats = torch.stack([f1, f2, f3, f4, div, curl, shear, rigid], dim=-1)
    return symlog(feats)


def arap_residual(p: torch.Tensor, f: torch.Tensor, idx: torch.Tensor,
                  eps: float = 1e-6, min_edge: float = 1e-4) -> torch.Tensor:
    """
    As-rigid-as-possible residual per point: (B,N), dimensionless.
    For each point, fit the rotation that best maps its neighbour offsets before the
    motion onto the offsets after it, and keep what that rotation cannot explain,
    relative to the neighbourhood size. Zero for any rigid motion; positive for bending
    as well as stretching (an edge-length test misses bending: cloth bends without
    stretching). Same quantity as go_nogo.py and the proposal.
    The rotation is fitted without gradients (the usual ARAP local step), so there is
    no SVD backward; gradients still reach the flow through the residual.
    """
    with torch.autocast(device_type=p.device.type, enabled=False):
        p, f = p.float(), f.float()
        pn, fn = gather_nbrs(p, idx), gather_nbrs(f, idx)
        dp = pn - p[:, :, None]                                    # (B,N,K,3) before
        dq = dp + (fn - f[:, :, None])                             # after
        valid = (_norm(dp) > min_edge).to(p.dtype)[..., None]      # skip duplicated points
        dp, dq = dp * valid, dq * valid
        with torch.no_grad():
            H = torch.einsum("bnki,bnkj->bnij", dp, dq)
            U, _, Vh = torch.linalg.svd(H)
            V, Ut = Vh.transpose(-1, -2), U.transpose(-1, -2)
            d = torch.sign(torch.linalg.det(V @ Ut))
            D = torch.ones_like(H[..., 0])                         # (B,N,3)
            D[..., 2] = torch.where(d == 0, torch.ones_like(d), d)
            R = V @ torch.diag_embed(D) @ Ut                       # maps dp -> dq
        res = dq - torch.einsum("bnij,bnkj->bnki", R, dp)
        return res.pow(2).sum((-1, -2)) / dp.pow(2).sum((-1, -2)).clamp_min(eps)


# ----------------------------------------------------------------------------
# Backbones
# ----------------------------------------------------------------------------
def voxelize(coord, feat, batch_idx, grid_size, R: int = 1024):
    """
    Mean-pool points that fall in the same voxel (spconv dislikes duplicate coords).
    coord: (T,3), all values >= 0. Returns voxel coord/feat/grid_coord, offset, and `inverse` (T,).
    """
    gc = torch.floor(coord / grid_size).long().clamp_(0, R - 1)
    key = ((batch_idx.long() * R + gc[:, 0]) * R + gc[:, 1]) * R + gc[:, 2]
    ukey, inverse = torch.unique(key, return_inverse=True)      # sorted -> grouped by batch
    V = ukey.numel()
    cnt = torch.zeros(V, device=coord.device).index_add_(0, inverse, torch.ones_like(key, dtype=coord.dtype))
    vcoord = torch.zeros(V, 3, device=coord.device, dtype=coord.dtype).index_add_(0, inverse, coord) / cnt[:, None]
    vfeat = torch.zeros(V, feat.shape[1], device=coord.device, dtype=feat.dtype).index_add_(0, inverse, feat) / cnt[:, None]
    vgrid = torch.zeros(V, 3, device=coord.device, dtype=torch.long).index_add_(0, inverse, gc) // cnt[:, None].long()
    vbatch = ukey // (R ** 3)
    offset = torch.bincount(vbatch, minlength=int(batch_idx.max()) + 1).cumsum(0)
    return vcoord, vfeat, vgrid.int(), offset, inverse


SIZES = {
    "small": dict(enc_depths=(1, 1, 1, 2, 1), enc_channels=(32, 64, 128, 256, 256),
                  enc_num_head=(2, 4, 8, 16, 16), dec_depths=(1, 1, 1, 1),
                  dec_channels=(64, 64, 128, 128), dec_num_head=(4, 4, 8, 8)),
    "tiny": dict(enc_depths=(1, 1, 1, 1, 1), enc_channels=(16, 32, 64, 128, 128),
                 enc_num_head=(1, 2, 4, 8, 8), dec_depths=(1, 1, 1, 1),
                 dec_channels=(32, 32, 64, 64), dec_num_head=(2, 2, 4, 4)),
}


def out_channels(size: str) -> int:
    return SIZES[size]["dec_channels"][0]


_OPTIONAL_PTV3_DEPS = ("pointops", "peft", "torch_cluster", "torch_sparse", "wandb")


def _stub_missing_optional_deps():
    """
    Pointcept files import a few packages that PTv3 never calls (pointops is compiled CUDA code,
    peft is for LoRA, ...). If one is not installed, register a stand-in so the import succeeds;
    using it for real raises a clear error.
    """
    import importlib.machinery
    for name in _OPTIONAL_PTV3_DEPS:
        try:
            importlib.import_module(name)
        except ImportError:
            m = types.ModuleType(name)
            m.__spec__ = importlib.machinery.ModuleSpec(name, None)

            def _getattr(attr, _name=name):
                if attr.startswith("__"):
                    raise AttributeError(attr)

                def _fn(*args, **kwargs):
                    raise ImportError(f"{_name}.{attr} was called, but '{_name}' is not installed")
                return _fn

            m.__getattr__ = _getattr
            sys.modules[name] = m


def _import_ptv3():
    """
    Import Pointcept's PointTransformerV3 without running Pointcept's package __init__ files.
    Those import every model in Pointcept, including ones that need compiled extensions (pointops) or
    extras (peft, torch_cluster, wandb) that this project does not use. With POINTCEPT_DIR set to a
    Pointcept clone, we register empty stand-ins for the parent packages and load only the base PTv3 file.
    """
    root = os.environ.get("POINTCEPT_DIR")
    if not root or not os.path.isdir(os.path.join(root, "pointcept")):
        try:
            from pointcept.models.point_transformer_v3 import PointTransformerV3
            return PointTransformerV3
        except ImportError as err:
            raise ImportError(
                f"Could not import Pointcept's PTv3 ({err}). Set POINTCEPT_DIR to your Pointcept clone, "
                f"or use --no_ptv3 for the fallback backbone.") from err

    models_dir = os.path.join(root, "pointcept", "models")
    for k in [m for m in sys.modules if m == "pointcept" or m.startswith("pointcept.")]:
        del sys.modules[k]                           # drop anything half-imported earlier

    def stub(name, path):
        m = types.ModuleType(name)
        m.__path__ = [path]                          # lets submodules be found without running __init__
        sys.modules[name] = m

    _stub_missing_optional_deps()
    stub("pointcept", os.path.join(root, "pointcept"))
    stub("pointcept.models", models_dir)
    pkg_dir = os.path.join(models_dir, "point_transformer_v3")
    if os.path.isdir(pkg_dir):                       # newer layout: models/point_transformer_v3/<variants>.py
        stub("pointcept.models.point_transformer_v3", pkg_dir)
        mod = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_base")
    else:                                            # older layout: models/point_transformer_v3m1_base.py
        mod = importlib.import_module("pointcept.models.point_transformer_v3m1_base")
    return mod.PointTransformerV3


class PTv3Trunk(nn.Module):
    """Small PTv3 (Pointcept) with voxel dedup; output is returned at the original points."""

    def __init__(self, in_ch: int, grid_size: float, size: str, enable_flash: bool = False, pad_to: int = 8):
        super().__init__()
        PointTransformerV3 = _import_ptv3()
        self.grid_size = grid_size
        # spconv's compiled kernels can crash (SIGFPE) on very narrow inputs (4 or 6 channels);
        # zero-padding the input to a multiple of `pad_to` is harmless to the model.
        self.pad = (-in_ch) % pad_to if pad_to else 0
        self.net = PointTransformerV3(
            in_channels=in_ch + self.pad, order=("z", "z-trans", "hilbert", "hilbert-trans"),
            stride=(2, 2, 2, 2), enc_patch_size=(128,) * 5, dec_patch_size=(128,) * 4,
            drop_path=0.1, enable_flash=enable_flash, **SIZES[size])

    def forward(self, coord, feat, batch_idx):
        vc, vf, vg, off, inv = voxelize(coord + 1.5, feat, batch_idx, self.grid_size)
        if self.pad:
            vf = F.pad(vf, (0, self.pad))
        out = self.net(dict(coord=vc - 1.5, feat=vf, grid_coord=vg, offset=off, grid_size=self.grid_size))
        return out.feat[inv]


class TinyBackbone(nn.Module):
    """Fallback: per-point MLP + global code. For smoke tests only (no real cross-cloud matching)."""

    def __init__(self, in_ch: int, out_ch: int = 64):
        super().__init__()
        self.a = mlp(in_ch, 64, 64)
        self.b = mlp(128, 64, out_ch)

    def forward(self, coord, feat, batch_idx):
        h = self.a(feat)
        g = torch.stack([h[batch_idx == i].max(0).values for i in range(int(batch_idx.max()) + 1)])
        return self.b(torch.cat([h, g[batch_idx]], dim=-1))


def make_trunk(cfg: SplitCfg, in_ch: int, size: str) -> nn.Module:
    if cfg.use_ptv3:
        return PTv3Trunk(in_ch, cfg.grid_size, size, cfg.enable_flash, cfg.ptv3_in_pad)
    return TinyBackbone(in_ch, out_channels(size))


# ----------------------------------------------------------------------------
# Soft correspondence (pc1 -> pc2), chunked to bound memory
# ----------------------------------------------------------------------------
def soft_match(p1, p2, F1, F2, q_proj, k_proj, knn, sigma, chunk=1024):
    """Returns init_flow (B,N,3) and confidence (B,N,1)."""
    q_all, k_all = q_proj(F1), k_proj(F2)
    d = q_all.shape[-1]
    inits, confs = [], []
    for s in range(0, p1.shape[1], chunk):
        pc = p1[:, s:s + chunk]
        with torch.no_grad():
            idx = torch.cdist(pc, p2).topk(knn, dim=-1, largest=False).indices
        kn, p2n = gather_nbrs(k_all, idx), gather_nbrs(p2, idx)
        q = q_all[:, s:s + chunk, None]
        logits = (q * kn).sum(-1) / math.sqrt(d) - (p2n - pc[:, :, None]).pow(2).sum(-1) / sigma
        w = logits.softmax(-1)
        inits.append((w[..., None] * p2n).sum(2) - pc)
        confs.append(w.max(-1).values[..., None])
    return torch.cat(inits, 1), torch.cat(confs, 1)


# ----------------------------------------------------------------------------
# Motion model
# ----------------------------------------------------------------------------
class MotionModel(nn.Module):
    def __init__(self, cfg: SplitCfg):
        super().__init__()
        self.cfg = cfg
        D, Z = out_channels(cfg.motion_size), cfg.z_dim
        if cfg.motion_encoder not in ("separate", "concat"):
            raise ValueError(f"motion_encoder must be 'separate' or 'concat', got {cfg.motion_encoder!r}")
        # separate: xyz only (a constant per-cloud flag would make the two encoders differ);
        # concat: xyz + source/target flag
        self.trunk = make_trunk(cfg, 3 if cfg.motion_encoder == "separate" else 4, cfg.motion_size)
        self.q, self.k = nn.Linear(D, D), nn.Linear(D, D)
        self.flow0 = mlp(D + 3 + 1, 128, 3)
        self.film = nn.Linear(1 + Z, 2 * D)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.refine_mlp = mlp(D + 3, 128, 3, zero_last=True)
        self.gate_a = nn.Parameter(torch.tensor(1.0))
        self.gate_b = nn.Parameter(torch.tensor(2.5))

    def encode(self, p1, p2):
        """p1:(B,N,3), p2:(B,M,3), normalized. Runs the backbone once."""
        B, N, _ = p1.shape
        M = p2.shape[1]
        dev = p1.device
        if self.cfg.motion_encoder == "separate":
            # One backbone call over a 2B batch: items 0..B-1 are the pc1s, B..2B-1 the pc2s.
            # The batch index is part of the voxel key, the serialization code, the attention
            # patches and the sparse-conv indices, so this is exactly two independent passes of
            # the same network: no pc1 point is ever voxelised or attended together with a pc2 point.
            coord = torch.cat([p1.reshape(-1, 3), p2.reshape(-1, 3)], dim=0)
            bidx = torch.cat([torch.arange(B, device=dev).repeat_interleave(N),
                              torch.arange(B, 2 * B, device=dev).repeat_interleave(M)])
            Fall = self.trunk(coord, coord, bidx)
            F1, F2 = Fall[:B * N].reshape(B, N, -1), Fall[B * N:].reshape(B, M, -1)
        else:
            both = torch.cat([p1, p2], dim=1)
            flag = torch.cat([torch.zeros(B, N, 1), torch.ones(B, M, 1)], dim=1).to(p1)
            feat = torch.cat([both, flag], dim=-1).reshape(-1, 4)
            bidx = torch.arange(B, device=dev).repeat_interleave(N + M)
            Fall = self.trunk(both.reshape(-1, 3), feat, bidx).reshape(B, N + M, -1)
            F1, F2 = Fall[:, :N], Fall[:, N:]
        init, conf = soft_match(p1, p2, F1, F2, self.q, self.k, self.cfg.match_knn, self.cfg.match_sigma)
        flow = self.flow0(torch.cat([F1, init, conf], dim=-1))
        return dict(F=F1, flow=flow)

    def refine(self, cache, flow, idx, logk, z):
        F1 = cache["F"]
        N = F1.shape[1]
        gamma, beta = self.film(torch.cat([(logk * 0.2)[..., None],
                                           z[:, None].expand(-1, N, -1)], dim=-1)).chunk(2, dim=-1)
        flow = flow + self.refine_mlp(torch.cat([F1 * (1 + gamma) + beta, flow], dim=-1))
        # stiffness-gated smoothing: stiff -> coherent with neighbours, soft -> keep local detail
        alpha = self.cfg.gate_max * torch.sigmoid(self.gate_a * (logk - self.gate_b))[..., None]
        return (1 - alpha) * flow + alpha * gather_nbrs(flow, idx).mean(2)


# ----------------------------------------------------------------------------
# Stiffness model
# ----------------------------------------------------------------------------
class StiffnessModel(nn.Module):
    def __init__(self, cfg: SplitCfg):
        super().__init__()
        self.cfg = cfg
        D, Z = out_channels(cfg.stiff_size), cfg.z_dim
        self.trunk = make_trunk(cfg, 6, cfg.stiff_size)           # xyz + flow
        self.s_trunk = mlp(D + 8, 128, 128)
        self.z_head = mlp(256, 128, Z)
        self.logk_head = mlp(128 + Z, 64, 1)

    def forward(self, p1, flow, idx):
        cfg = self.cfg
        B, N, _ = p1.shape
        if cfg.detach_flow_for_stiffness:
            flow = flow.detach()
        bidx = torch.arange(B, device=p1.device).repeat_interleave(N)
        Fs = self.trunk(p1.reshape(-1, 3), torch.cat([p1, flow], -1).reshape(-1, 6), bidx).reshape(B, N, -1)
        sf = strain_features(p1, flow, idx).to(Fs.dtype)
        h = self.s_trunk(torch.cat([Fs, sf], dim=-1))
        z = self.z_head(torch.cat([h.max(1).values, h.mean(1)], dim=-1))
        lk = self.logk_head(torch.cat([h, z[:, None].expand(-1, N, -1)], dim=-1)).squeeze(-1)
        return lk.clamp(cfg.logk_min, cfg.logk_max), z


# ----------------------------------------------------------------------------
# Joint wrapper
# ----------------------------------------------------------------------------
def normalize_pair(pc1, pc2):
    both = torch.cat([pc1, pc2], dim=1)
    center = both.mean(1, keepdim=True)
    scale = (both - center).norm(dim=-1).amax(1).clamp_min(1e-6)[:, None, None]
    return (pc1 - center) / scale, (pc2 - center) / scale, scale


class JointModel(nn.Module):
    def __init__(self, cfg: SplitCfg):
        super().__init__()
        self.cfg = cfg
        self.motion = MotionModel(cfg)
        self.stiffness = StiffnessModel(cfg)
        self.use_stiffness = True          # False = motion-only (warm-up / ablation)

    def forward(self, pc1, pc2):
        """pc1: (B,N,3), pc2: (B,M,3) in metric units. Returned flow is in metric units."""
        cfg = self.cfg
        p1, p2, scale = normalize_pair(pc1, pc2)
        idx = knn_idx(p1, cfg.knn)
        cache = self.motion.encode(p1, p2)
        flow = cache["flow"]
        flows = [flow]
        B, N, _ = p1.shape
        if self.use_stiffness:
            for _ in range(cfg.num_iters):
                lk, z = self.stiffness(p1, flow, idx)
                if cfg.detach_stiff_for_motion:
                    lk, z = lk.detach(), z.detach()
                flow = self.motion.refine(cache, flow, idx, lk, z)
                flows.append(flow)
            logk, z = self.stiffness(p1, flow, idx)
        else:
            logk, z = flow.new_zeros(B, N), flow.new_zeros(B, cfg.z_dim)
        return dict(flows_n=flows, flow_n=flow, flow=flow * scale, logk=logk, z=z,
                    p1_n=p1, p2_n=p2, scale=scale, knn=idx, stiff_on=self.use_stiffness)


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def epe(pred, gt):
    return ((pred - gt).pow(2).sum(-1) + 1e-8).sqrt().mean()


def episode_consistency(vec, episode):
    """Variance of `vec` (B,D) within groups of equal episode id. Needs >=2 samples/episode per batch."""
    tot, n = vec.new_zeros(()), 0
    for e in episode.unique():
        m = episode == e
        if int(m.sum()) > 1:
            v = vec[m]
            tot = tot + (v - v.mean(0, keepdim=True)).pow(2).sum(-1).mean()
            n += 1
    return tot / max(n, 1)


def supcon(z, fam, temp: float = 0.1):
    z = F.normalize(z, dim=-1)
    sim = z @ z.T / temp
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (fam[:, None] == fam[None, :]) & ~eye
    has = pos.any(1)
    if not has.any():
        return z.new_zeros(())
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return (-(logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def chamfer_one_sided(q, p2, trunc: float = 0.1):
    """pc1+flow -> pc2, truncated so occluded regions do not drag points around. O(N*M) memory."""
    return torch.cdist(q, p2).min(-1).values.clamp_max(trunc).mean()


def joint_loss(out, flow_gt, episode, family, cfg: SplitCfg):
    gt_n = flow_gt / out["scale"]
    T = len(out["flows_n"])
    l_flow = sum(cfg.iter_gamma ** (T - 1 - i) * epe(f, gt_n) for i, f in enumerate(out["flows_n"]))
    zero = out["z"].new_zeros(())
    l_arap = l_epi = l_fam = l_chf = zero
    if out["stiff_on"]:
        r = arap_residual(out["p1_n"], out["flow_n"], out["knn"])
        # k*r - log k is minimised at log k = -log r. Raw residuals at frame_gap 5 are
        # ~1e-7..1e-3, so that optimum sits at log k ~ 8..15, above logk_max: every point
        # would be pinned at the clamp. Dividing by each sample's median residual (no
        # gradient) puts the optimum at log k = -log(r / median), i.e. 0 for a typical
        # point, positive for stiffer-than-typical, negative for softer. Stiffness is
        # relative within each pair, as in the proposal.
        med = r.detach().median(dim=1, keepdim=True).values + 1e-12
        k = out["logk"].exp()
        if cfg.arap_flow == "sqrt":
            l_arap = ((k * (r.detach() / med) - out["logk"]).mean()           # stiffness side
                      + (k.detach() * r.clamp_min(1e-12).sqrt()).mean())     # flow side
        elif cfg.arap_flow == "ratio":
            l_arap = (k * (r / med) - out["logk"]).mean()      # k*r - log k (no collapse to k=0)
        else:
            raise ValueError(f"arap_flow must be 'ratio' or 'sqrt', got {cfg.arap_flow!r}")
        if episode is not None:
            summ = torch.cat([out["logk"].mean(1, keepdim=True) * 0.2, F.normalize(out["z"], dim=-1)], -1)
            l_epi = episode_consistency(summ, episode)
        if family is not None:
            l_fam = supcon(out["z"], family)
    if cfg.w_chamfer > 0:
        l_chf = chamfer_one_sided(out["p1_n"] + out["flow_n"], out["p2_n"])
    total = (l_flow + cfg.w_arap * l_arap + cfg.w_episode * l_epi
             + cfg.w_family * l_fam + cfg.w_chamfer * l_chf)
    logs = dict(loss=total.item(), flow=l_flow.item(), arap=float(l_arap), episode=float(l_epi),
                family=float(l_fam), chamfer=float(l_chf), epe_metric=epe(out["flow"], flow_gt).item())
    if out["stiff_on"]:
        logs.update(logk_mean=out["logk"].mean().item(), logk_std=out["logk"].std().item())
    return total, logs


# ----------------------------------------------------------------------------
# Training / eval glue
# ----------------------------------------------------------------------------
def to_id_tensor(x, device, mapping=None):
    """Tensor or list of str/int -> LongTensor of per-batch ids (optionally via `mapping`)."""
    if torch.is_tensor(x):
        return x.long().to(device)
    x = [mapping[s] for s in x] if mapping else list(x)
    ids = {s: i for i, s in enumerate(sorted(set(x), key=str))}
    return torch.tensor([ids[s] for s in x], device=device)


def build_optimizer(model: JointModel, lr_motion=2e-4, lr_stiff=2e-4, wd=1e-2):
    return torch.optim.AdamW([
        dict(params=model.motion.parameters(), lr=lr_motion),
        dict(params=model.stiffness.parameters(), lr=lr_stiff),
    ], weight_decay=wd)


def save_models(model: JointModel, prefix: str):
    torch.save(model.motion.state_dict(), f"{prefix}_motion.pt")
    torch.save(model.stiffness.state_dict(), f"{prefix}_stiffness.pt")


def load_models(model: JointModel, prefix: str, device="cpu"):
    model.motion.load_state_dict(torch.load(f"{prefix}_motion.pt", map_location=device))
    model.stiffness.load_state_dict(torch.load(f"{prefix}_stiffness.pt", map_location=device))


def train_step(model: JointModel, batch, opt, cfg: SplitCfg, step: int,
               class_to_family=None, device="cuda"):
    """batch keys: pc1 (B,N,3), pc2 (B,M,3), flow (B,N,3), cls, episode."""
    model.train()
    model.use_stiffness = step >= cfg.stiff_start_step            # motion-only warm-up
    pc1, pc2, flow = (batch[k].to(device).float() for k in ("pc1", "pc2", "flow"))
    episode = None
    if "episode" in batch:
        ep = batch["episode"]
        if "cls" in batch and not torch.is_tensor(ep):
            ep = [f"{c}/{e}" for c, e in zip(batch["cls"], ep)]   # 'episode_7' alone repeats across classes
        episode = to_id_tensor(ep, device)
    family = to_id_tensor(batch["cls"], device, class_to_family) if "cls" in batch else None
    out = model(pc1, pc2)
    loss, logs = joint_loss(out, flow, episode, family, cfg)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return logs


if __name__ == "__main__":
    # Smoke test with the fallback backbone (no Pointcept needed).
    cfg = SplitCfg(use_ptv3=False)
    model = JointModel(cfg)
    opt = build_optimizer(model)
    B, N, M = 4, 512, 512
    batch = dict(pc1=torch.randn(B, N, 3) * 0.1, pc2=torch.randn(B, M, 3) * 0.1,
                 flow=torch.randn(B, N, 3) * 0.01,
                 episode=torch.tensor([0, 0, 1, 1]), cls=torch.tensor([0, 0, 1, 2]))
    for step, on in enumerate([False, True]):
        cfg.stiff_start_step = 0 if on else 10 ** 9
        logs = train_step(model, batch, opt, cfg, step, device="cpu")
        print("stiffness", "on " if on else "off", {k: round(v, 4) for k, v in logs.items()})

    # strain features on a rigid translation should be ~0
    p = torch.randn(1, 256, 3)
    print("rigid translation feats:",
          strain_features(p, torch.ones_like(p) * 0.3, knn_idx(p, 16)).abs().max().item())