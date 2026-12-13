"""SOLID objective (Section 3.2 of the paper): semantic ordinal alignment (SOA, Eq. 3), ordinal linearity consistency
(OLC, Eqs. 4-6) and ordinal anchor dispersion (ROD, Eq. 7), summed with equal weights (Eq. 8).

All terms take L2-normalised slide embeddings v [B, d], L2-normalised class anchors r [C, d] (ordered by rank) and
integer labels y [B].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rank_distance(y, C):
    """Normalised ordinal distance d_ij = |y_j - y_i| / (C - 1) of every sample i to every class j -> [B, C]."""
    d = (torch.arange(C, device=y.device)[None, :] - y[:, None]).abs().float()
    return d / max(C - 1, 1)


def soa_loss(v, r, y, tau=0.07):
    """Semantic ordinal alignment (Eq. 3): l_align + l_ord, averaged over the batch.

    l_align = -log softmax_k(v^T r_k / tau)[y]        asymmetric image-to-anchor contrastive loss
    l_ord   = (1 / tau) * sum_{j != y} d_ij v^T r_j   repulsion from the other anchors in proportion to rank distance
    """
    sim = v @ r.T
    align = F.cross_entropy(sim / tau, y, reduction='none')        # computed with a stabilised log-sum-exp
    ordinal = (rank_distance(y, r.shape[0]) * sim).sum(1) / tau    # d_ii = 0, so the matching anchor drops out
    return (align + ordinal).mean()


def olc_loss(v, r, y, tau=0.07):
    """Ordinal linearity consistency (Eqs. 4-6): cross-entropy over the candidate labels z with scores
        S_z = sum_{h != z} (v - r_h)^T (r_z - r_h) / tau
            = (C v^T r_z - sum_h v^T r_h - sum_h r_h^T r_z + sum_h ||r_h||^2) / tau.
    The terms that do not depend on z cancel in the softmax, so this equals a cross-entropy with logits
    (C / tau) (v - mean_h r_h)^T r_z (checked in tests/test_losses.py)."""
    C = r.shape[0]
    vr, rr = v @ r.T, r @ r.T
    score = C * vr - vr.sum(1, keepdim=True) - rr.sum(0)[None, :] + rr.diagonal().sum()
    return F.cross_entropy(score / tau, y)


def rod_loss(r, margin=1.0):
    """Ordinal anchor dispersion (Eq. 7): hinge max(0, m - ||r_i - r_j||_2) averaged over all C(C-1)/2 anchor pairs.
    The same margin m applies to every pair, whatever its rank difference."""
    C = r.shape[0]
    i, j = torch.triu_indices(C, C, 1, device=r.device)
    return F.relu(margin - (r[i] - r[j]).norm(dim=-1)).mean()


class SOLIDLoss(nn.Module):
    """L_SOLID = L_SOA + L_OLC + L_ROD (Eq. 8). Set a weight to 0 to drop that term (loss-component ablation)."""

    def __init__(self, tau=0.07, margin=1.0, w_soa=1.0, w_olc=1.0, w_rod=1.0):
        super().__init__()
        self.tau, self.margin = tau, margin
        self.w = dict(soa=w_soa, olc=w_olc, rod=w_rod)

    def forward(self, v, r, y):
        parts = {}
        if self.w['soa']:
            parts['soa'] = soa_loss(v, r, y, self.tau)
        if self.w['olc']:
            parts['olc'] = olc_loss(v, r, y, self.tau)
        if self.w['rod']:
            parts['rod'] = rod_loss(r, self.margin)
        total = sum(self.w[k] * val for k, val in parts.items())
        return total, {k: float(val.detach()) for k, val in parts.items()}
