"""4-Class CORN Ordinal Segmentation Loss, Eave-Weighted Dice/Boundary Loss, and Ordinal Roof MIL Loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import IGNORE_INDEX


def corn_logits_to_probs(corn_logits: torch.Tensor) -> torch.Tensor:
    """Convert `(B, 3, H, W)` CORN conditional logits to `(B, 4, H, W)` class probabilities.

    CORN (Shi, Cao & Raschka):
      - `q0 = sigmoid(z0) = P(y >= 1)` (is roof)
      - `q1 = sigmoid(z1) = P(y >= 2 | y >= 1)` (has frost or snow given roof)
      - `q2 = sigmoid(z2) = P(y >= 3 | y >= 2)` (is heavy >=5cm snow given frost/snow)
    Cumulative probabilities:
      - `c1 = q0`, `c2 = q0 * q1`, `c3 = q0 * q1 * q2`
    Class probabilities (strictly normalized & monotonically ordered):
      - `p0 (bg) = 1 - c1`
      - `p1 (bare_roof) = c1 - c2`
      - `p2 (thin_frost_<5cm) = c2 - c3`
      - `p3 (heavy_snow_>=5cm) = c3`
    """
    q = torch.sigmoid(corn_logits.float())
    c1 = q[:, 0]
    c2 = c1 * q[:, 1]
    c3 = c2 * q[:, 2]
    p0 = (1.0 - c1).clamp(0.0, 1.0)
    p1 = (c1 - c2).clamp(0.0, 1.0)
    p2 = (c2 - c3).clamp(0.0, 1.0)
    p3 = c3.clamp(0.0, 1.0)
    probs = torch.stack([p0, p1, p2, p3], dim=1)
    return probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-6)


def corn_ordinal_seg_loss(
    corn_logits: torch.Tensor,
    target: torch.Tensor,
    eave_band: torch.Tensor | None = None,
    eave_boost: float = 2.5,
    rank_weights: tuple[float, float, float] = (1.0, 1.25, 1.50),
) -> torch.Tensor:
    """Exact Conditional Ordinal Regression (CORN) pixel loss with eave-rim spatial upweighting.

    Each conditional binary task `k` trains ONLY on pixels satisfying `target >= k`:
      - Rank 0 (`target >= 0`, all valid pixels): `y >= 1` (roof vs non-roof winter ground snow)
      - Rank 1 (`target >= 1`, roof pixels):      `y >= 2` (frost/snow vs bare metal)
      - Rank 2 (`target >= 2`, snowy pixels):     `y >= 3` (heavy >=5cm snow vs legal <5cm frost)
    """
    valid = target != IGNORE_INDEX
    if not valid.any():
        return corn_logits.sum() * 0.0

    pix_w = torch.ones_like(target, dtype=torch.float32)
    if eave_band is not None and eave_boost > 1.0:
        pix_w = pix_w + (eave_boost - 1.0) * (eave_band > 0.5).float()

    losses = []
    for k in range(3):
        cond_mask = valid & (target >= k)
        if not cond_mask.any():
            continue
        t_bin = (target[cond_mask] >= (k + 1)).float()
        logits_k = corn_logits[:, k][cond_mask].float()
        w_k = pix_w[cond_mask]
        bce = F.binary_cross_entropy_with_logits(logits_k, t_bin, reduction="none")
        losses.append(rank_weights[k] * (bce * w_k).sum() / w_k.sum().clamp(min=1.0))

    if not losses:
        return corn_logits.sum() * 0.0
    return torch.stack(losses).mean()


def _sobel_edge_map(x_bhw: torch.Tensor) -> torch.Tensor:
    dx = x_bhw[:, :, 1:] - x_bhw[:, :, :-1]
    dy = x_bhw[:, 1:, :] - x_bhw[:, :-1, :]
    dx_p = F.pad(dx.abs(), (0, 1, 0, 0))
    dy_p = F.pad(dy.abs(), (0, 0, 0, 1))
    return (dx_p + dy_p).clamp(0.0, 2.0)


def eave_weighted_dice_boundary_loss(
    corn_logits: torch.Tensor,
    target: torch.Tensor,
    eave_band: torch.Tensor | None = None,
    eave_boost: float = 2.0,
) -> torch.Tensor:
    """Soft Dice across all 4 classes + roof-edge boundary gradient sharpening loss."""
    valid = target != IGNORE_INDEX
    if not valid.any():
        return corn_logits.sum() * 0.0

    probs = corn_logits_to_probs(corn_logits)
    pix_w = torch.ones_like(target, dtype=torch.float32)
    if eave_band is not None and eave_boost > 1.0:
        pix_w = pix_w + (eave_boost - 1.0) * (eave_band > 0.5).float()

    w_v = pix_w[valid]
    dice_terms = []
    for c in range(4):
        p_c = probs[:, c][valid]
        t_c = (target[valid] == c).float()
        if t_c.sum() > 0 or p_c.sum() > 1.0:
            inter = (w_v * p_c * t_c).sum()
            denom = (w_v * p_c).sum() + (w_v * t_c).sum()
            dice_terms.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))

    dice_loss = torch.stack(dice_terms).mean() if dice_terms else (corn_logits.sum() * 0.0)

    # Boundary alignment loss on P(roof) = 1 - P(bg) to sharpen roof-vs-sidewalk eave cutoffs
    p_roof = 1.0 - probs[:, 0]
    t_roof = (target >= 1).float() * valid.float()
    b_loss = F.smooth_l1_loss(_sobel_edge_map(p_roof) * valid.float(), _sobel_edge_map(t_roof) * valid.float())
    return 0.80 * dice_loss + 0.20 * b_loss


def roof_ordinal_mil_loss(
    corn_logits: torch.Tensor,
    roof_masks: torch.Tensor,
    tier4_labels: torch.Tensor,
    top_frac: float = 0.14,
) -> torch.Tensor:
    """Weakly-supervised ordinal MIL loss inside the roof footprint.

    - `tier4 == 0` (bare):        both `P(frost|roof)` and `P(heavy|roof)` -> 0
    - `tier4 == 1` (legal frost): `P(heavy|roof)` -> 0 (prevents frost false violations!)
    - `tier4 == 3` (heavy snow):  top-k `P(heavy|roof)` -> 1
    - `tier4 in (-1, 2)`:         skipped (unlabeled or borderline 4-6cm)
    """
    probs = corn_logits_to_probs(corn_logits)
    p_roof = (probs[:, 1] + probs[:, 2] + probs[:, 3]).clamp(min=1e-5)
    p_heavy_cond = (probs[:, 3] / p_roof).clamp(1e-5, 1.0 - 1e-5)
    p_any_snow_cond = ((probs[:, 2] + probs[:, 3]) / p_roof).clamp(1e-5, 1.0 - 1e-5)

    losses = []
    for b in range(corn_logits.shape[0]):
        t4 = int(tier4_labels[b].item())
        if t4 not in (0, 1, 3):
            continue
        rm = roof_masks[b] > 0.5
        n_px = int(rm.sum().item())
        if n_px < 48:
            continue
        k = max(12, int(round(n_px * top_frac)))

        vals_h = p_heavy_cond[b][rm]
        bag_h = (0.70 * torch.topk(vals_h, k=min(k, n_px)).values.mean() + 0.30 * vals_h.mean()).float()
        y_heavy = torch.tensor(1.0 if t4 == 3 else 0.0, dtype=torch.float32, device=corn_logits.device)
        losses.append(F.binary_cross_entropy_with_logits(torch.logit(bag_h, eps=1e-5), y_heavy))

        if t4 == 0:
            vals_any = p_any_snow_cond[b][rm]
            bag_any = (0.70 * torch.topk(vals_any, k=min(k, n_px)).values.mean() + 0.30 * vals_any.mean()).float()
            losses.append(0.5 * F.binary_cross_entropy_with_logits(torch.logit(bag_any, eps=1e-5), torch.zeros_like(bag_any)))

    if not losses:
        return corn_logits.sum() * 0.0
    return torch.stack(losses).mean()


def logit_adjusted_asym_focal_corn_loss(
    corn_logits: torch.Tensor,
    target: torch.Tensor,
    eave_band: torch.Tensor | None = None,
    eave_boost: float = 2.5,
    rank_weights: tuple[float, float, float] = (1.0, 1.35, 1.25),
    z2_log_prior_ratio: float = 1.015,
    z2_tau: float = 0.75,
    z2_gamma_pos: float = 0.0,
    z2_gamma_neg: float = 1.0,
    z2_pos_weight: float = 1.5,
) -> torch.Tensor:
    """CORN ordinal loss with Logit-Adjusted + Asymmetric Focal Rank 2 (`S2`).

    - Ranks 0 and 1 (`y >= 1`, `y >= 2 | y >= 1`) use exact eave-weighted CORN BCE so roof
      localization (`p0`) and bare-vs-snow separation (`p1`) remain unchanged.
    - Rank 2 (`y >= 3 | y >= 2`, heavy snow vs. legal <5 cm frost) applies:
        1) Logit adjustment `z2_tilde = z2 - tau * ln(rho_2)` (Menon et al., 2021) to undo
           sampler-induced prior suppression of heavy snow inside `S2`.
        2) Asymmetric Focal weighting (Ridnik et al., 2021) with `z2_gamma_pos <= z2_gamma_neg`
           (`gamma_pos=0.0`, `gamma_neg=1.0`, `z2_pos_weight=1.5`): because `(1 - p_t) in [0, 1]`,
           keeping `gamma_pos=0.0` preserves full gradient on missed heavy-snow pixels while
           `gamma_neg=1.0` gently attenuates easy legal-frost negatives without crushing borderline
           frost gradients.
    """
    valid = target != IGNORE_INDEX
    if not valid.any():
        return corn_logits.sum() * 0.0

    pix_w = torch.ones_like(target, dtype=torch.float32)
    if eave_band is not None and eave_boost > 1.0:
        pix_w = pix_w + (eave_boost - 1.0) * (eave_band > 0.5).float()

    losses = []
    for k in range(3):
        cond_mask = valid & (target >= k)
        if not cond_mask.any():
            continue
        t_bin = (target[cond_mask] >= (k + 1)).float()
        logits_k = corn_logits[:, k][cond_mask].float()
        w_k = pix_w[cond_mask]
        if k < 2:
            bce = F.binary_cross_entropy_with_logits(logits_k, t_bin, reduction="none")
            losses.append(rank_weights[k] * (bce * w_k).sum() / w_k.sum().clamp(min=1.0))
        else:
            z2_tilde = logits_k - float(z2_tau) * float(z2_log_prior_ratio)
            bce = F.binary_cross_entropy_with_logits(z2_tilde, t_bin, reduction="none")
            if z2_gamma_pos > 0.0 or z2_gamma_neg > 0.0:
                p_tilde = torch.sigmoid(z2_tilde)
                pt = torch.where(t_bin > 0.5, p_tilde, 1.0 - p_tilde)
                gamma = torch.where(
                    t_bin > 0.5,
                    torch.full_like(pt, float(z2_gamma_pos)),
                    torch.full_like(pt, float(z2_gamma_neg)),
                )
                focal_w = (1.0 - pt).clamp(min=0.0).pow(gamma)
                bce = focal_w * bce
            if z2_pos_weight != 1.0:
                pos_w = torch.where(t_bin > 0.5, torch.full_like(bce, float(z2_pos_weight)), torch.ones_like(bce))
                bce = pos_w * bce
            losses.append(rank_weights[2] * (bce * w_k).sum() / w_k.sum().clamp(min=1.0))

    if not losses:
        return corn_logits.sum() * 0.0
    return torch.stack(losses).mean()


def dual_teacher_kl_anchor_loss(
    student_corn_logits: torch.Tensor,
    teacher_v82_probs4: torch.Tensor,
    teacher_v93_probs4: torch.Tensor,
    target: torch.Tensor,
    tier4_labels: torch.Tensor,
    seam_visible: torch.Tensor | None = None,
    lambda_bare: float = 0.22,
    lambda_frost: float = 0.40,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual KL distillation anchor preventing precision regression during `v9_v4` recall recovery.

    - Bare-roof KL anchor to frozen `v8.2` on verified bare pixels (`tier_4 == 0 & target == 1`).
    - Cleared-frost KL anchor to frozen `v9_v3` on legal frost pixels (`tier_4 == 1 & target == 2`),
      restricted to confirmed standing-seam frames when `seam_visible` is provided.
    Returns `(weighted_total, kl_bare, kl_frost)`.
    """
    s_p4 = corn_logits_to_probs(student_corn_logits).clamp(1e-5, 1.0)
    t82 = teacher_v82_probs4.clamp(1e-5, 1.0)
    t93 = teacher_v93_probs4.clamp(1e-5, 1.0)

    bare_mask = ((tier4_labels[:, None, None] == 0) & (target == 1)).float()
    kl_bare_px = (t82 * (t82.log() - s_p4.log())).sum(dim=1)
    kl_bare = (kl_bare_px * bare_mask).sum() / bare_mask.sum().clamp_min(1.0)

    frost_cond = (tier4_labels[:, None, None] == 1) & (target == 2)
    if seam_visible is not None:
        frost_cond = frost_cond & (seam_visible[:, None, None] > 0.5)
    frost_mask = frost_cond.float()
    kl_frost_px = (t93 * (t93.log() - s_p4.log())).sum(dim=1)
    kl_frost = (kl_frost_px * frost_mask).sum() / frost_mask.sum().clamp_min(1.0)

    total = float(lambda_bare) * kl_bare + float(lambda_frost) * kl_frost
    return total, kl_bare, kl_frost

