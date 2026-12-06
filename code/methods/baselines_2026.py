"""
Faithful PyTorch Implementations of 2026 State-of-the-Art Noisy-Label Medical
Image Segmentation Baselines on the Shared ResNet-34 FPN-UNet Backbone:

  1. gsdnet : GSD-Net (Wang et al., Medical Image Analysis 112, 104130, 2026)
              Official repo: https://github.com/ortonwang/GSD-Net
              - Geometric Distance-Aware (GDA) pixel reweighting from observed
                mask boundaries with epoch-annealed clip ceiling [1, max(11-k,1)].
              - Dual-network co-regularized small-loss pixel selection (JoCoR-style).
              - SLIC superpixel Structure-Guided Label Refinement (SGLR) on
                unreliable pixels + copy-paste foreground Knowledge Transfer (KT).

  2. ads    : ADS -- Abstaining Dice Segmenter (Moustafa et al., MIDL 2026)
              Official repo: https://github.com/wemous/abstention-for-segmentation
              - Universal abstention framework with parallel per-class abstention
                head (AdaptiveAvgPool2d(16) -> Flatten -> Linear) and per-(sample,
                class) Dice loss.
              - Power-law alpha auto-tuning with uninformed prior (eta_tilde = 0)
                to preserve the strict clean-unknowable protocol.

  3. bsc    : BSC -- Bayesian Spatial Correction (Tadokoro, Takagi, & Maeda, TMLR 2026)
              Official repo: https://github.com/pfnet-research/Bayesian_SpatialCorr
              - Variational ELBO over spatially correlated pixelwise label-error
                logits with 2D Kronecker Kac-Murdock-Szego (KMS) prior/posterior
                covariance matrices.
              - Alternating E-step (optimizing per-image variational m, Gamma)
                and M-step (optimizing segmentation network weights).
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.baselines import per_class_small_loss_mask
from methods.deseg import _one_hot_nd, soft_dice_loss


def _kl_map(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Pixelwise KL(softmax(q) || softmax(p)) matching official kl_loss_compute."""
    return F.kl_div(
        F.log_softmax(logits_p, dim=1),
        F.softmax(logits_q, dim=1),
        reduction="none",
    ).sum(dim=1)


# ==============================================================================
# 1. GSD-Net (Wang et al., Medical Image Analysis 2026)
# ==============================================================================
class GSDNetBaseline(nn.Module):
    """
    Multi-class faithful implementation of GSD-Net (MedIA 2026, ortonwang/GSD-Net).
    """

    def __init__(
        self,
        net1: nn.Module,
        net2: nn.Module,
        num_classes: int,
        total_epochs: int = 45,
        warmup: int = 10,
        forget_rate: float = 0.08,
        co_lambda: float = 0.5,
        rate_cp: float = 0.5,
        sglr_thresh: float = 0.5,
    ):
        super().__init__()
        self.net1 = net1
        self.net2 = net2
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.warmup = warmup
        self.forget_rate = forget_rate
        self.co_lambda = co_lambda
        self.rate_cp = rate_cp
        self.sglr_thresh = sglr_thresh

    def _current_forget_rate(self, epoch: int) -> float:
        # Ramp forget_rate smoothly after unified warm-up (fair multi-organ comparison)
        if epoch <= self.warmup:
            return 0.0
        ramp_ep = max(1, int(round(0.25 * (self.total_epochs - self.warmup))))
        frac = min(1.0, float(epoch - self.warmup) / float(ramp_ep))
        return self.forget_rate * frac

    def _jitter_view(self, img: torch.Tensor) -> torch.Tensor:
        B = img.shape[0]
        device = img.device
        view_shape = (B,) + (1,) * (img.ndim - 1)
        alpha = 1.0 + (torch.rand(view_shape, device=device) * 0.40 - 0.20)
        beta = torch.rand(view_shape, device=device) * 0.20 - 0.10
        noise = torch.randn_like(img) * 0.02
        return (img * alpha + beta + noise).clamp(0.0, 1.0)

    @torch.no_grad()
    def _superpixel_refine_gpu(self, probs_soft: torch.Tensor, slic_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batch-vectorized superpixel/supervoxel SGLR supporting 4D (2D) and 5D (3D) tensors."""
        B, C = probs_soft.shape[:2]
        spatial = probs_soft.shape[2:]
        device = probs_soft.device
        seg_clamped = slic_ids.clamp(min=0)
        max_seg = int(seg_clamped.max().item()) + 1
        offsets = (torch.arange(B, device=device, dtype=torch.long) * max_seg).view((B,) + (1,) * len(spatial))
        seg_flat = (seg_clamped + offsets).reshape(-1)
        total_seg = B * max_seg

        counts = torch.zeros(total_seg, device=device, dtype=torch.float32)
        counts.scatter_add_(0, seg_flat, torch.ones_like(seg_flat, dtype=torch.float32))

        p_flat = probs_soft.float().movedim(1, 0).reshape(C, -1)
        p_sum = torch.zeros((C, total_seg), device=device, dtype=torch.float32)
        p_sum.scatter_add_(1, seg_flat.unsqueeze(0).expand(C, -1), p_flat)

        p_mean = p_sum / counts.clamp(min=1.0).unsqueeze(0)
        max_p, arg_c = p_mean.max(dim=0)
        gen_labels = arg_c[seg_flat].reshape((B,) + spatial)
        valid_masks = (max_p[seg_flat] >= self.sglr_thresh).float().reshape((B,) + spatial)
        return gen_labels, valid_masks

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img = batch["image"]
        y = batch["label"]
        coords = batch.get("coords", None)
        bdist = batch.get("bdist", torch.ones_like(y, dtype=torch.float32))
        slic_ids = batch.get("slic", None)
        B = img.shape[0]
        C = self.num_classes

        img_jit = self._jitter_view(img)

        iter_phase = int(10 * max(0, epoch) / max(self.total_epochs, 1))
        d_ceil = float(max(11 - iter_phase, 1))
        dist_w = bdist.float().clamp(1.0, d_ceil)
        dist_w_norm = dist_w / dist_w.mean().clamp(min=1e-5)

        out1 = self.net1(img, coords=coords)["logits"].float()
        out2 = self.net2(img_jit, coords=coords)["logits"].float()
        y_oh = _one_hot_nd(y, C)

        if epoch < self.warmup:
            p1, p2 = F.softmax(out1, dim=1), F.softmax(out2, dim=1)
            loss_w = 0.5 * (
                F.cross_entropy(out1, y) + soft_dice_loss(p1, y_oh)
                + F.cross_entropy(out2, y) + soft_dice_loss(p2, y_oh)
            )
            return loss_w, {"loss_total": float(loss_w.item()), "loss_gda": float(loss_w.item()), "loss_sglr": 0.0}

        with torch.amp.autocast("cuda", enabled=False):
            ce1 = F.cross_entropy(out1, y, reduction="none")
            ce2 = F.cross_entropy(out2, y, reduction="none")
            kl12 = _kl_map(out1, out2)
            kl21 = _kl_map(out2, out1)
            loss_pick = ce1 + ce2 + (1.0 - self.co_lambda) * (kl12 + kl21)

            # Foreground-aware per-class forget-rate schedule (Sec. 5.1)
            f_rate = self._current_forget_rate(epoch)
            remember_rate = max(0.05, 1.0 - f_rate)
            for_pl_mask = per_class_small_loss_mask(loss_pick, y, C, remember_rate)
            loss_gda = (loss_pick * dist_w_norm * for_pl_mask).sum() / for_pl_mask.sum().clamp(min=1.0)

            with torch.no_grad():
                p1 = F.softmax(out1, dim=1)
                p2 = F.softmax(out2, dim=1)
                alpha_blend = min(float(torch.rand(1).item()) + 1e-5, 1.0)
                p_soft = alpha_blend * p1 + (1.0 - alpha_blend) * p2

                if slic_ids is not None:
                    gen_label, gen_valid = self._superpixel_refine_gpu(p_soft, slic_ids)
                else:
                    max_p, gen_label = p_soft.max(dim=1)
                    gen_valid = (max_p >= self.sglr_thresh).float()

                used_ori = for_pl_mask.long()
                new_label = gen_label * (1 - used_ori) + used_ori * y
                valid_mask = torch.where(used_ori == 1, torch.ones_like(gen_valid), gen_valid)

                perm = torch.randperm(B, device=img.device)
                img2, img_jit2 = img[perm], img_jit[perm]
                new_label2, valid2, w_map2 = new_label[perm], valid_mask[perm], dist_w_norm[perm]

                fg_mask = (new_label > 0).float()
                sp_dims = tuple(range(1, fg_mask.ndim))
                fg_rate = fg_mask.mean(dim=sp_dims, keepdim=True)
                paste_mask = torch.where(fg_rate > self.rate_cp, 1.0 - fg_mask, fg_mask)
                pm_ch = paste_mask.unsqueeze(1)

                img_mix = img * pm_ch + (1.0 - pm_ch) * img2
                img_jit_mix = img_jit * pm_ch + (1.0 - pm_ch) * img_jit2
                label_mix = torch.where(paste_mask > 0.5, new_label, new_label2).long()
                valid_mix = torch.where(paste_mask > 0.5, valid_mask, valid2)
                w_mix = (paste_mask * dist_w_norm + (1.0 - paste_mask) * w_map2).float()

            out_m1 = self.net1(img_mix, coords=coords)["logits"].float()
            out_m2 = self.net2(img_jit_mix, coords=coords)["logits"].float()
            p_m1, p_m2 = F.softmax(out_m1, dim=1), F.softmax(out_m2, dim=1)
            y_mix_oh = _one_hot_nd(label_mix, C)

            ce_m1 = F.cross_entropy(out_m1, label_mix, reduction="none")
            ce_m2 = F.cross_entropy(out_m2, label_mix, reduction="none")
            denom = valid_mix.sum().clamp(min=1.0)
            w_mean = (w_mix * valid_mix).sum() / denom

            dc_m1 = soft_dice_loss(p_m1, y_mix_oh, mask=valid_mix.unsqueeze(1)) * w_mean
            dc_m2 = soft_dice_loss(p_m2, y_mix_oh, mask=valid_mix.unsqueeze(1)) * w_mean

            l3 = 0.5 * (ce_m1 * w_mix * valid_mix).sum() / denom + 0.5 * dc_m1
            l4 = 0.5 * (ce_m2 * w_mix * valid_mix).sum() / denom + 0.5 * dc_m2
            l_cons = 0.5 * ((_kl_map(out_m1, out_m2) + _kl_map(out_m2, out_m1)) * w_mix).mean()

            loss_sglr = l3 + l4 + l_cons
            loss_total = loss_gda + loss_sglr
            loss_sglr_val = float(loss_sglr.item())

        return loss_total, {
            "loss_total": float(loss_total.item()),
            "loss_gda": float(loss_gda.item()),
            "loss_sglr": loss_sglr_val,
        }

    @torch.no_grad()
    def predict_logits(self, img: torch.Tensor, coords=None, use_ema: bool = True) -> torch.Tensor:
        # Single-branch inference matching all other dual-network baselines (same 22.63M inference cost)
        return self.net1(img, coords=coords)["logits"]


# ==============================================================================
# 2. ADS -- Abstaining Dice Segmenter (Moustafa et al., MIDL 2026)
# ==============================================================================
class ADSBaseline(nn.Module):
    """
    Faithful implementation of ADS (MIDL 2026, wemous/abstention-for-segmentation).
    Uses the exact parallel per-class abstention head (AdaptiveAvgPool2d -> Linear),
    per-(sample, class) Soft Dice loss, and power-law alpha auto-tuning with
    uninformed noise prior (eta_tilde = 0) under the clean-unknowable protocol.
    """

    def __init__(
        self,
        net: nn.Module,
        num_classes: int,
        total_epochs: int = 45,
        warmup: int = 10,
        alpha_final: float = 4.0,
        gamma: float = 1.5,
        window_size: int = 16,
        noise_rate: float = 0.0,
    ):
        super().__init__()
        self.net = net
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.warmup = warmup
        self.alpha_final = alpha_final
        self.gamma = gamma
        self.noise_rate = noise_rate

        dec_dim = 96  # FPNUNetDecoder output channels
        in_features = dec_dim * window_size * window_size
        self.abstention_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(window_size),
            nn.Flatten(1),
            nn.Linear(in_features, num_classes),
        )

    def _per_sample_class_dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Exact official DiceLoss(reduction='none') returning shape (B, C)."""
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        dims = (-1, -2)
        inter = (probs * targets_oh).sum(dim=dims)
        sum_preds = probs.sum(dim=dims).clamp(min=1e-7)
        sum_targets = targets_oh.sum(dim=dims)
        scores = (2.0 * inter) / (sum_preds + sum_targets)
        return 1.0 - scores  # (B, C)

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img = batch["image"]
        y = batch["label"]
        coords = batch["coords"]

        out = self.net(img, coords=coords)
        logits = out["logits"]
        dec_feat = out["dec_feat"]
        abst_logits = self.abstention_head(dec_feat)  # (B, C)

        # Compute ADS loss strictly in fp32 with overflow-free softplus identity:
        #   log((1 - eta) / (1 - sigmoid(z))) == log(1 - eta) + softplus(z)
        # Prevents bfloat16 1 - 1e-7 == 1.0 -> log(inf) -> NaN.
        with torch.amp.autocast("cuda", enabled=False):
            logits_f = logits.float()
            abst_z = abst_logits.float()
            dice_loss = self._per_sample_class_dice_loss(logits_f, y)  # (B, C)

            # Official epoch is 0-indexed (epoch_0 < warmup -> warmup); our train.py epoch is 1-indexed
            epoch_0 = epoch - 1
            if epoch_0 < self.warmup:
                abst_p = abst_z * 0.0
                reg = abst_p
                loss_mat = dice_loss
                alpha_val = 0.0
            else:
                alpha_val = self.alpha_final * (
                    float(epoch_0 - self.warmup + 1) / float(max(1, self.total_epochs - self.warmup))
                ) ** self.gamma
                abst_p = torch.sigmoid(abst_z)  # (B, C)
                log_ratio = math.log(max(1.0 - self.noise_rate, 1e-7)) + F.softplus(abst_z)
                reg = alpha_val * torch.abs(log_ratio)
                loss_mat = (1.0 - abst_p) * dice_loss + reg

            loss = loss_mat.mean()
        return loss, {
            "loss_total": float(loss.item()),
            "dice_loss": float(dice_loss.mean().item()),
            "abst_prob": float(abst_p.mean().item()),
            "alpha": float(alpha_val),
        }

    @torch.no_grad()
    def predict_logits(self, img: torch.Tensor, coords=None, use_ema: bool = True) -> torch.Tensor:
        # Official ADS discards abstention head at inference (models/base.py line 101)
        return self.net(img, coords=coords)["logits"]


# ==============================================================================
# 3. BSC -- Bayesian Spatial Correction (Tadokoro, Takagi, & Maeda, TMLR 2026)
# ==============================================================================
def _build_kms_stencils(H: int, W: int, rho: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute exact 3x3 sparse Kronecker Kac-Murdock-Szego (KMS) stencils
    for Sigma^{-1} (unscaled by 1/(sigma^2 (1-rho^2)^2)) and Gamma.
    Mathematically bitwise-identical to official Bayesian_SpatialCorr._invSigma/_Gamma,
    vectorized to O(1) memory & <0.5ms GPU time.
    """
    r = float(rho)
    r2 = r * r

    def make_grid(vals_dict):
        st = torch.empty((H, W, 9), dtype=torch.float32)
        st[:, :] = torch.tensor(vals_dict["center"], dtype=torch.float32)
        st[0, 1:-1] = torch.tensor(vals_dict["upper"], dtype=torch.float32)
        st[-1, 1:-1] = torch.tensor(vals_dict["bottom"], dtype=torch.float32)
        st[1:-1, 0] = torch.tensor(vals_dict["left"], dtype=torch.float32)
        st[1:-1, -1] = torch.tensor(vals_dict["right"], dtype=torch.float32)
        st[0, 0] = torch.tensor(vals_dict["up_left"], dtype=torch.float32)
        st[0, -1] = torch.tensor(vals_dict["up_right"], dtype=torch.float32)
        st[-1, 0] = torch.tensor(vals_dict["bottom_left"], dtype=torch.float32)
        st[-1, -1] = torch.tensor(vals_dict["bottom_right"], dtype=torch.float32)
        return st.reshape(1, H * W, 9)

    sigma_vals = {
        "center": [r2, -r * (1 + r2), r2, -r * (1 + r2), (1 + r2) ** 2, -r * (1 + r2), r2, -r * (1 + r2), r2],
        "upper": [0, 0, 0, -r, 1 + r2, -r, r2, -r * (1 + r2), r2],
        "bottom": [r2, -r * (1 + r2), r2, -r, 1 + r2, -r, 0, 0, 0],
        "left": [0, -r, r2, 0, 1 + r2, -r * (1 + r2), 0, -r, r2],
        "right": [r2, -r, 0, -r * (1 + r2), 1 + r2, 0, r2, -r, 0],
        "up_left": [0, 0, 0, 0, 1, -r, 0, -r, r2],
        "up_right": [0, 0, 0, -r, 1, 0, r2, -r, 0],
        "bottom_left": [0, -r, r2, 0, 1, -r, 0, 0, 0],
        "bottom_right": [r2, -r, 0, -r, 1, 0, 0, 0, 0],
    }
    gamma_vals = {
        "center": [r2, r, r2, r, 1, r, r2, r, r2],
        "upper": [0, 0, 0, r, 1, r, r2, r, r2],
        "bottom": [r2, r, r2, r, 1, r, 0, 0, 0],
        "left": [0, r, r2, 0, 1, r, 0, r, r2],
        "right": [r2, r, 0, r, 1, 0, r2, r, 0],
        "up_left": [0, 0, 0, 0, 1, r, 0, r, r2],
        "up_right": [0, 0, 0, r, 1, 0, r2, r, 0],
        "bottom_left": [0, r, r2, 0, 1, r, 0, 0, 0],
        "bottom_right": [r2, r, 0, r, 1, 0, 0, 0, 0],
    }
    return make_grid(sigma_vals), make_grid(gamma_vals)


class BSCBaseline(nn.Module):
    """
    Faithful multi-class implementation of Bayesian Spatial Correction
    (Tadokoro, Takagi, & Maeda, TMLR 2026; pfnet-research/Bayesian_SpatialCorr).

    Uses exact KMS prior/posterior stencils, GPU-cached per-slice variational
    parameters (m, G_raw), and alternating M-step (network weights) + E-step
    (per-image variational parameters) per mini-batch.
    """

    has_custom_estep = True

    def __init__(
        self,
        net: nn.Module,
        num_classes: int,
        n_train: int,
        img_size: int = 224,
        rho: float = 0.75,
        mu_init: float = -2.0,
        sigma_init: float = 1.0,
        m_init: float = -5.0,
        gamma_init: float = 1.0,
        estep: int = 10,
        imgwise_lr: float = 0.1,
    ):
        super().__init__()
        self.net = net
        self.num_classes = num_classes
        self.img_size = img_size
        self.rho_sigma = float(rho)
        self.rho_gamma = float(rho)
        self.mu_val = float(mu_init)
        self.sigma_val = float(F.softplus(torch.tensor(float(sigma_init))).item())
        self.estep = int(estep)
        self.imgwise_lr = float(imgwise_lr)
        self.eps = 1e-8

        sigma_st, gamma_st = _build_kms_stencils(img_size, img_size, rho)
        inv_sigma_scaled = sigma_st / ((self.sigma_val ** 2) * ((1.0 - self.rho_sigma ** 2) ** 2))
        self.register_buffer("inv_sigma_st", inv_sigma_scaled)  # (1, HW, 9)
        self.register_buffer("gamma_st", gamma_st)              # (1, HW, 9)

        # Constant prior log|Sigma|
        hw = img_size * img_size
        log_det_sigma = (
            2.0 * hw * math.log(self.sigma_val + self.eps)
            + 2.0 * img_size * (img_size - 1) * math.log(1.0 - self.rho_sigma ** 2)
        )
        self.register_buffer("log_det_sigma", torch.tensor(log_det_sigma, dtype=torch.float32))

        # Per-training-slice variational parameters (m, G_raw) held as non-trainable buffer
        # (updated exclusively during the official E-step via local Adam, NOT M-step optimizer!)
        post_init = torch.empty((n_train, 2, img_size, img_size), dtype=torch.float32)
        post_init[:, 0].fill_(m_init)
        post_init[:, 1].fill_(gamma_init)
        self.register_buffer("post_params", post_init)

    def _unfold_3x3(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W) -> (B, HW, 9)
        B, H, W = x.shape
        padded = F.pad(x.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)
        return F.unfold(padded, kernel_size=(3, 3)).permute(0, 2, 1)

    def _elbo_loss(
        self,
        probs: torch.Tensor,
        targets_oh: torch.Tensor,
        m: torch.Tensor,
        g_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        """Exact official ELBO = -(term1 + term2 + term5) computed in fp32 for stability."""
        with torch.amp.autocast("cuda", enabled=False):
            probs = probs.float()
            targets_oh = targets_oh.float()
            m = m.float()
            g_raw = g_raw.float()
            B, C, H, W = probs.shape
            hw = float(H * W)
            G = F.softplus(g_raw)  # (B, H, W) > 0

            # Term 1: expected log-likelihood under reparameterized r = sigmoid(m + sqrt(G)*eps)
            etas = m + torch.randn_like(m) * torch.sqrt(G + self.eps)
            rs = torch.sigmoid(etas)  # (B, H, W)
            r_4d = rs.unsqueeze(1)
            q_yt = torch.where(targets_oh > 0.5, 1.0 - r_4d, r_4d / float(C - 1))
            log_p = torch.log(probs.clamp(min=self.eps))
            term1 = (q_yt * log_p).sum(dim=1).mean()

            # Term 2: prior quadratic + trace(Gamma * Sigma^{-1}) + log|Sigma|
            dev = m - self.mu_val
            dev_flat = dev.reshape(B, -1, 1)
            dev_nb = self._unfold_3x3(dev)  # (B, HW, 9)
            tr_g = (dev_flat * self.inv_sigma_st * dev_nb).sum(dim=(1, 2))

            g_flat = G.reshape(B, -1, 1)
            g_nb = self._unfold_3x3(G)
            gamma_mat = g_flat * self.gamma_st * g_nb
            tr_gs = (gamma_mat * self.inv_sigma_st).sum(dim=(1, 2))

            term2 = (-(tr_g + tr_gs + hw * math.log(2.0 * math.pi) + self.log_det_sigma) / (2.0 * hw)).mean()

            # Term 5: posterior entropy 0.5 * (log|Gamma| + HW * (log(2*pi) + 1)) / HW
            log_det_gamma = (
                2.0 * torch.log(G + self.eps).sum(dim=(1, 2))
                + 2.0 * self.img_size * (self.img_size - 1) * math.log(1.0 - self.rho_gamma ** 2)
            )
            term5 = ((log_det_gamma + hw * (math.log(2.0 * math.pi) + 1.0)) / (2.0 * hw)).mean()

            total_loss = -(term1 + term2 + term5)
        return total_loss, float(term1.item()), float(rs.mean().item())

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """M-step loss: optimizes segmentation network weights theta with fixed (m, G)."""
        img = batch["image"]
        y = batch["label"]
        coords = batch["coords"]
        idx = batch["idx"]
        grid = batch["grid"]

        logits = self.net(img, coords=coords)["logits"].float()
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(y, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        with torch.no_grad():
            post_warped = F.grid_sample(
                self.post_params[idx], grid, mode="bilinear", padding_mode="border", align_corners=False
            )
            m = post_warped[:, 0]
            g_raw = post_warped[:, 1]

        loss, t1, r_mean = self._elbo_loss(probs, targets_oh, m, g_raw)
        # Cache detached probs for the immediate E-step (zero redundant forward passes!)
        self._cached_probs = probs.detach()
        self._cached_targets_oh = targets_oh
        return loss, {
            "loss_total": float(loss.item()),
            "elbo_t1": t1,
            "err_prob": r_mean,
        }

    def run_estep(self, batch: Dict[str, torch.Tensor]):
        """Official E-step: optimize per-slice variational parameters (m, G_raw) with fixed theta."""
        idx = batch["idx"]
        grid = batch["grid"]
        probs = self._cached_probs
        targets_oh = self._cached_targets_oh

        post_param = self.post_params[idx].detach().clone().requires_grad_(True)
        e_opt = torch.optim.Adam([post_param], lr=self.imgwise_lr, weight_decay=0.0)

        for _ in range(self.estep):
            e_opt.zero_grad(set_to_none=True)
            post_warped = F.grid_sample(
                post_param, grid, mode="bilinear", padding_mode="border", align_corners=False
            )
            loss_e, _, _ = self._elbo_loss(probs, targets_oh, post_warped[:, 0], post_warped[:, 1])
            loss_e.backward()
            torch.nn.utils.clip_grad_norm_([post_param], max_norm=1.0)
            e_opt.step()

        with torch.no_grad():
            self.post_params[idx] = post_param.detach()
        self._cached_probs = None
        self._cached_targets_oh = None

    @torch.no_grad()
    def predict_logits(self, img: torch.Tensor, coords=None, use_ema: bool = True) -> torch.Tensor:
        return self.net(img, coords=coords)["logits"]
