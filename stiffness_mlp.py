"""StiffnessMLP and the stiffness penalty that couples it to the motion network.

This file holds only the new components. The motion network, Chamfer loss and
early stopping come from the NSFP repo (see joint_nsfp.py).

    StiffnessMLP  g(x) -> log k(x), k > 0     per-point stiffness

    penalty = lam_arap   * mean_i( k_i * E_i )                 stiffness-weighted ARAP
            - lam_logk   * mean_i( log k_i )                   keeps k from collapsing
            + lam_smooth * mean_edges( (log k_i - log k_j)^2 ) neighbours share stiffness

E_i is the as-rigid-as-possible (ARAP) energy of point i: how far its local
neighbourhood has moved from a pure rotation + translation. Stiff points (large
k) pay heavily for deforming, soft points deform almost for free, and k is
pushed down wherever the flow deforms a lot. Per point, minimising
k*E - mu*log k gives k = mu / E.

Caveats: only relative stiffness is identifiable (scale set by lam_logk /
lam_arap); the lam_* values are untuned placeholders; the ARAP step needs
torch >= 1.8 (torch.linalg.svd).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


class StiffnessMLP(nn.Module):
    """Coordinate MLP: xyz -> log-stiffness. Smaller than the motion network.

    The output is squashed into [-log_range, log_range], so k lies in
    [exp(-log_range), exp(log_range)]. The last layer starts at zero, so every
    point starts at k = 1.
    """

    def __init__(self, in_dim: int = 3, hidden: int = 64, layers: int = 4,
                 log_range: float = 4.0, zero_init_head: bool = True):
        super().__init__()
        blocks, d = [], in_dim
        for _ in range(layers - 1):
            blocks += [nn.Linear(d, hidden), nn.ReLU(inplace=True)]
            d = hidden
        self.trunk = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)
        self.log_range = log_range
        if zero_init_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """(N,3) -> (N,) log stiffness."""
        raw = self.head(self.trunk(xyz)).squeeze(-1)
        return self.log_range * torch.tanh(raw / self.log_range)

    def stiffness(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.forward(xyz).exp()


def knn_graph(p: torch.Tensor, k: int = 16) -> torch.Tensor:
    """(N,3) -> (N,k) indices of each point's k nearest neighbours (self excluded)."""
    d = torch.cdist(p, p)
    d.fill_diagonal_(float("inf"))
    return d.topk(k, dim=1, largest=False).indices


def edge_norm(p: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
    """Mean squared neighbour spacing; divides E so it is unit-free."""
    with torch.no_grad():
        return ((p[nbr] - p[:, None]) ** 2).sum(-1).mean().clamp_min(1e-12)


def arap_energy(p: torch.Tensor, q: torch.Tensor, nbr: torch.Tensor,
                norm: torch.Tensor) -> torch.Tensor:
    """Per-point ARAP energy of the deformation p -> q. Returns (N,).

    For point i, take its edges to its neighbours before (p) and after (q).
    Find the best-fit rotation R_i taking old edges to new ones (Kabsch via
    SVD), then measure what is left:

        E_i = mean_j || (q_j - q_i) - R_i (p_j - p_i) ||^2 / norm

    E_i = 0 for a locally rigid motion. R_i is held constant in the backward
    pass (the usual ARAP local/global split), which avoids unstable SVD
    gradients; gradients reach the flow through q.
    """
    ep = p[nbr] - p[:, None]                         # (N,K,3) edges before
    eq = q[nbr] - q[:, None]                         # (N,K,3) edges after
    with torch.no_grad():
        H = ep.transpose(1, 2) @ eq                  # (N,3,3)
        U, _, Vh = torch.linalg.svd(H)
        V = Vh.transpose(1, 2)
        d = torch.sign(torch.det(V @ U.transpose(1, 2)))
        d = torch.where(d == 0, torch.ones_like(d), d)
        D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
        R = V @ D @ U.transpose(1, 2)                # proper rotation, det = +1
    resid = eq - ep @ R.transpose(1, 2)
    return (resid ** 2).sum(-1).mean(-1) / norm


def stiffness_penalty(pc1: torch.Tensor, q: torch.Tensor, logk: torch.Tensor,
                      nbr: torch.Tensor, norm: torch.Tensor,
                      lam_arap: float, lam_logk: float, lam_smooth: float
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The term that couples the two networks. pc1, q: (N,3); logk: (N,)."""
    E = arap_energy(pc1, q, nbr, norm)
    k = logk.exp()
    l_arap = (k * E).mean()                                  # stiff + deformed = costly
    l_logk = -logk.mean()                                    # stops k -> 0
    l_smooth = ((logk[:, None] - logk[nbr]) ** 2).mean()     # neighbours share stiffness
    pen = lam_arap * l_arap + lam_logk * l_logk + lam_smooth * l_smooth
    return pen, {"arap": E.mean().item(), "k_mean": k.mean().item()}
