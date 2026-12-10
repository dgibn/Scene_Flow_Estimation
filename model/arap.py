"""ARAP (as-rigid-as-possible) energy on a kNN graph, for the stiffness formula k = mu / E_arap.

eval_flow.py uses these to score the trained model's stiffness against the formula
evaluated on the exact ground-truth flow. (They were split out of the old
stiffness_mlp.py when the per-pair NSFP + StiffnessMLP method was removed.)
The trained model has its own batched version, model.stiffflow_split.arap_residual.
"""

from __future__ import annotations

import torch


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
