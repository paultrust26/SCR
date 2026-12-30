"""Data-free edits of a stage update, compared with SCR in the paper (Section 5.2, Appendix C "Stage edits").

Both act on the same matrices as SCR and take the weights before fine-tuning from `repair.snapshot`. The third
alternative edit, one common scale, is `scr_repair(..., init="one_scale")`.
"""

import torch

from .repair import TARGETS, target_matrices


def gavish_donoho_omega(beta):
    """Approximate optimal hard-threshold coefficient for an unknown noise level (Gavish and Donoho, 2014)."""
    return 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43


@torch.no_grad()
def hard_threshold(model, previous, targets=TARGETS):
    """Threshold baseline (Spectral Unforgetting): keep only the singular values of each stage update above
    omega(beta) times the median singular value, where beta is the shorter dimension over the longer one."""
    total = removed = 0.0
    kept = []
    for name, mod in target_matrices(model, targets):
        w0 = previous[name].to(mod.weight.device).float()
        U, S, Vh = torch.linalg.svd(mod.weight.float() - w0, full_matrices=False)
        beta = min(mod.weight.shape) / max(mod.weight.shape)
        keep = S > gavish_donoho_omega(beta) * S.median()
        total += float(S.pow(2).sum())
        removed += float(S[~keep].pow(2).sum())
        kept.append(float(keep.float().mean()))
        mod.weight.copy_((w0 + (U[:, keep] * S[keep]) @ Vh[keep]).to(mod.weight.dtype))
    return {"edit_ratio": removed / max(total, 1e-20), "kept": sum(kept) / max(len(kept), 1)}


@torch.no_grad()
def remove_top_component(model, previous, targets=TARGETS):
    """Top removal baseline (Palit et al., 2026): subtract the largest singular component of each stage update."""
    shares = []
    for name, mod in target_matrices(model, targets):
        w0 = previous[name].to(mod.weight.device).float()
        delta = mod.weight.float() - w0
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        mod.weight.copy_((w0 + delta - S[0] * torch.outer(U[:, 0], Vh[0])).to(mod.weight.dtype))
        shares.append(float(S[0] ** 2 / S.pow(2).sum().clamp_min(1e-20)))
    return {"edit_ratio": sum(shares) / max(len(shares), 1)}
