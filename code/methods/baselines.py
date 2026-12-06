"""
Unified Implementations of Noisy-Label Medical Segmentation Baselines
Aligned with the paper (Secs. 5.1, 5.5, 5.6; Tabs. 1-8):

Single-network baselines (SingleNetBaseline):
  - clean / baseline : Standard CE + Soft Dice (2D, 2.5D, 3D)
  - forward_t        : Global Transition Matrix Forward Correction (Patrini et al., CVPR'17)
  - jca_lc           : Joint Class-Affinity Global Transition Correction (Guo et al., MICCAI'22; 2D & 3D)
  - seamal           : EMA Memory-Assisted Label Correction (Ye et al., IEEE TMI'24; 2D & 3D)
  - rue              : Region Uncertainty Estimation (Han et al., IEEE TMI'25)
  - mrnet            : Single-Rater MRNet with constant uniform expertise prior, soft-agreement
                       attention branch, and uncertainty-weighted loss (Ji et al., CVPR'21)
  - sce / alc        : Optional legacy baselines

Dual-network baselines (DualNetBaseline):
  - coteaching       : Co-Teaching with foreground-aware per-class forget-rate schedule
  - jocor            : JoCoR with foreground-aware per-class forget-rate schedule
  - rmd              : Reliable Mutual Distillation (Fang et al., IEEE TMI'23)
  - clcs (alias rnl) : Class-Balanced Curriculum Label Selection (Guo et al., IEEE TMI'25)
"""

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.deseg import _one_hot_nd, soft_dice_loss


def pixel_ce_rce(logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ce = F.cross_entropy(logits, target, reduction="none")
    probs = F.softmax(logits, dim=1).clamp(1e-6, 1.0)
    oh = _one_hot_nd(target, logits.shape[1]).clamp(1e-4, 1.0)
    rce = -(probs * torch.log(oh)).sum(dim=1)
    return ce, rce


@torch.no_grad()
def per_class_small_loss_mask(
    loss_map: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    keep_ratio: float,
) -> torch.Tensor:
    """
    Foreground-aware per-class small-loss selection (Sec. 5.1):
    applies keep_ratio separately within each class present in the batch so
    dominant background pixels cannot silently discard rare small organs.
    Supports both 3D (B, H, W) and 4D (B, D, H, W) loss maps.
    """
    keep_ratio = float(max(0.05, min(1.0, keep_ratio)))
    mask = torch.zeros_like(loss_map, dtype=torch.float32)
    flat_l = loss_map.detach().float().reshape(-1)
    flat_y = target.reshape(-1)
    flat_m = mask.reshape(-1)

    for c in range(num_classes):
        idx = torch.nonzero(flat_y == c, as_tuple=False).squeeze(1)
        n_c = idx.numel()
        if n_c == 0:
            continue
        k = max(1, int(round(keep_ratio * n_c)))
        if k >= n_c:
            flat_m[idx] = 1.0
        else:
            vals = flat_l[idx]
            thr = torch.kthvalue(vals, k).values
            flat_m[idx[vals <= thr]] = 1.0
    return mask


class SingleNetBaseline(nn.Module):
    """Handles: clean, baseline, forward_t, jca_lc, seamal, rue, mrnet, sce, alc (2D & 3D)."""

    def __init__(
        self,
        net: nn.Module,
        method: str,
        num_classes: int,
        total_epochs: int = 45,
        warmup: int = 10,
    ):
        super().__init__()
        self.net = net
        self.method = method
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.warmup = warmup

        self.use_ema = method in ("seamal", "rue", "alc", "forward_t", "jca_lc")
        if self.use_ema:
            self.ema_net = copy.deepcopy(net)
            for p in self.ema_net.parameters():
                p.requires_grad_(False)
            self.ema_net.eval()
        else:
            self.ema_net = None

        if method in ("forward_t", "jca_lc"):
            self.register_buffer("T_est", torch.eye(num_classes))

        if method == "mrnet":
            # Soft-agreement attention branch conditioned on a constant uniform prior (Sec. 5.5)
            dec_dim = getattr(net, "decoder", None)
            in_ch = 96 if dec_dim is not None else 32
            conv_cls = nn.Conv3d if getattr(net, "is_3d", False) else nn.Conv2d
            self.mr_prior = nn.Parameter(torch.full((1, num_classes), 1.0 / num_classes), requires_grad=False)
            self.mr_attn = nn.Sequential(
                conv_cls(in_ch + num_classes, in_ch // 2, kernel_size=1),
                nn.GELU(),
                conv_cls(in_ch // 2, 1, kernel_size=1),
                nn.Sigmoid(),
            )

    @torch.no_grad()
    def _update_ema(self, step: int, decay: float = 0.99):
        if self.ema_net is None:
            return
        alpha = min(1.0 - 1.0 / (step + 1.0), decay)
        for tp, sp in zip(self.ema_net.parameters(), self.net.parameters()):
            tp.data.mul_(alpha).add_(sp.data, alpha=1.0 - alpha)
        for tb, sb in zip(self.ema_net.buffers(), self.net.buffers()):
            if tb.is_floating_point():
                tb.data.mul_(alpha).add_(sb.data, alpha=1.0 - alpha)
            else:
                tb.data.copy_(sb.data)

    @torch.no_grad()
    def _update_global_transition(self, ema_probs: torch.Tensor, y: torch.Tensor, momentum: float = 0.95):
        """Global (unshielded) transition estimation used by Forward-T and JCA-LC."""
        C = self.num_classes
        p_flat = ema_probs.movedim(1, -1).reshape(-1, C)
        y_flat = y.reshape(-1).clamp(0, C - 1)
        y_oh = F.one_hot(y_flat, num_classes=C).float()
        joint = torch.matmul(p_flat.T, y_oh)  # (C, C)
        mass = p_flat.sum(dim=0)
        T_new = self.T_est.clone()
        for c in range(C):
            if mass[c] < 1e-4:
                continue
            row = momentum * self.T_est[c] + (1.0 - momentum) * (joint[c] / mass[c])
            row = row.clamp(min=1e-4)
            T_new[c] = row / row.sum()
        self.T_est.copy_(T_new)

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img = batch["image"]
        y = batch["label"]
        coords = batch.get("coords", None)
        C = self.num_classes
        y_oh = _one_hot_nd(y, C)

        out = self.net(img, coords=coords)
        logits = out["logits"]
        probs = F.softmax(logits, dim=1)

        if self.method in ("clean", "baseline"):
            loss = F.cross_entropy(logits, y) + soft_dice_loss(probs, y_oh)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "sce":
            ce, rce = pixel_ce_rce(logits, y)
            loss = (0.7 * ce + 0.3 * rce).mean() + soft_dice_loss(probs, y_oh)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "mrnet":
            dec = out["dec_feat"]
            prior_shape = (dec.shape[0], C) + tuple(dec.shape[2:])
            prior_map = self.mr_prior.to(dec.device).view((1, C) + (1,) * (dec.ndim - 2)).expand(prior_shape)
            attn_low = self.mr_attn(torch.cat([dec, prior_map], dim=1))
            imode = "trilinear" if logits.ndim == 5 else "bilinear"
            attn = F.interpolate(attn_low, size=logits.shape[2:], mode=imode, align_corners=False)
            w_unc = (0.5 + 0.5 * attn).clamp(0.25, 1.0)
            ce_map = F.cross_entropy(logits, y, reduction="none").unsqueeze(1)
            loss_ce = (ce_map * w_unc).sum() / (w_unc.sum() + 1e-5)
            loss_dice = soft_dice_loss(probs, y_oh, mask=w_unc)
            # Soft-agreement calibration target
            agree_target = (probs.max(dim=1, keepdim=True)[0].detach() > 0.7).float()
            loss_attn = F.binary_cross_entropy(attn.clamp(1e-5, 1.0 - 1e-5), agree_target)
            loss = loss_ce + loss_dice + 0.1 * loss_attn
            return loss, {"loss_total": float(loss.item())}

        # EMA-based baselines (Forward-T, JCA-LC, SEAMAL, RUE, ALC)
        if epoch < self.warmup - 1:
            if self.ema_net is not None:
                for tp, sp in zip(self.ema_net.parameters(), self.net.parameters()):
                    tp.data.copy_(sp.data)
                for tb, sb in zip(self.ema_net.buffers(), self.net.buffers()):
                    tb.data.copy_(sb.data)
        else:
            self._update_ema(max(1, global_step))

        if epoch < self.warmup:
            loss = F.cross_entropy(logits, y) + soft_dice_loss(probs, y_oh)
            return loss, {"loss_total": float(loss.item())}

        with torch.no_grad():
            ema_logits = self.ema_net(img, coords=coords)["logits"]
            ema_probs = F.softmax(ema_logits, dim=1)
            ema_conf, ema_pred = ema_probs.max(dim=1)
            ent = -(ema_probs * torch.log(ema_probs.clamp(1e-7, 1.0))).sum(dim=1)
            norm_ent = ent / math.log(float(C))

        if self.method == "forward_t":
            self._update_global_transition(ema_probs, y, momentum=0.95)
            ramp = min(1.0, (epoch - self.warmup + 1) / 10.0)
            T_eff = (1.0 - ramp) * torch.eye(C, device=img.device) + ramp * self.T_est
            p_proj = torch.matmul(probs.movedim(1, -1), T_eff).movedim(-1, 1).clamp(min=1e-6)
            loss_ce = -(y_oh * torch.log(p_proj)).sum(dim=1).mean()
            loss = loss_ce + soft_dice_loss(p_proj, y_oh)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "jca_lc":
            self._update_global_transition(ema_probs, y, momentum=0.95)
            ramp = min(1.0, (epoch - self.warmup + 1) / 10.0)
            T_eff = (1.0 - ramp) * torch.eye(C, device=img.device) + ramp * self.T_est
            p_proj = torch.matmul(probs.movedim(1, -1), T_eff).movedim(-1, 1).clamp(min=1e-6)
            loss_fwd = -(y_oh * torch.log(p_proj)).sum(dim=1).mean() + soft_dice_loss(p_proj, y_oh)
            # Global Bayes-inverted soft label correction
            with torch.no_grad():
                t_col = T_eff[:, y.clamp(0, C - 1)].movedim(0, 1)  # (B, C, ...)
                post = (ema_probs * t_col).clamp(min=1e-7)
                post = post / post.sum(dim=1, keepdim=True)
            loss_lc = -(post * F.log_softmax(logits, dim=1)).sum(dim=1).mean() + soft_dice_loss(probs, post)
            loss = 0.5 * loss_fwd + 0.5 * loss_lc
            return loss, {"loss_total": float(loss.item())}

        if self.method == "seamal":
            ramp = min(1.0, (epoch - self.warmup + 1) / 15.0)
            beta_corr = 0.55 * ramp
            soft_y = (1.0 - beta_corr) * y_oh + beta_corr * ema_probs
            w_pix = (1.0 - 0.6 * norm_ent).clamp(0.2, 1.0).unsqueeze(1)
            ce_soft = -(soft_y * F.log_softmax(logits, dim=1)).sum(dim=1, keepdim=True)
            loss = (ce_soft * w_pix).sum() / (w_pix.sum() + 1e-5) + soft_dice_loss(probs, soft_y, mask=w_pix)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "rue":
            u_pix = norm_ent.unsqueeze(1)
            pool_fn = F.avg_pool3d if logits.ndim == 5 else F.avg_pool2d
            u_reg = pool_fn(u_pix, kernel_size=15, stride=1, padding=7)
            rel_w = torch.exp(-2.0 * (0.5 * u_pix + 0.5 * u_reg)).clamp(0.1, 1.0)
            ce_map = F.cross_entropy(logits, y, reduction="none").unsqueeze(1)
            loss_sup = (ce_map * rel_w).sum() / (rel_w.sum() + 1e-5)
            unrel_w = (1.0 - rel_w).clamp(0.0, 1.0)
            kl_map = F.kl_div(F.log_softmax(logits, dim=1), ema_probs, reduction="none").sum(dim=1, keepdim=True)
            loss_cons = (kl_map * unrel_w).sum() / (unrel_w.sum() + 1e-5)
            loss = loss_sup + 0.5 * loss_cons + soft_dice_loss(probs, y_oh, mask=rel_w)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "alc":
            ramp = min(1.0, (epoch - self.warmup + 1) / 15.0)
            tau_corr = 0.85 - 0.10 * ramp
            replace = (ema_conf > tau_corr) & (ema_pred != y)
            y_corr = torch.where(replace, ema_pred, y)
            y_corr_oh = _one_hot_nd(y_corr, C)
            w_u = (1.0 - norm_ent).clamp(0.2, 1.0).unsqueeze(1)
            ce_map = F.cross_entropy(logits, y_corr, reduction="none").unsqueeze(1)
            loss = (ce_map * w_u).sum() / (w_u.sum() + 1e-5) + soft_dice_loss(probs, y_corr_oh, mask=w_u)
            return loss, {"loss_total": float(loss.item())}

        raise ValueError(f"Unknown single-net baseline: {self.method}")

    @torch.no_grad()
    def predict_logits(self, img: torch.Tensor, coords=None, use_ema: bool = True) -> torch.Tensor:
        if use_ema and self.ema_net is not None:
            return self.ema_net(img, coords=coords)["logits"]
        return self.net(img, coords=coords)["logits"]


class DualNetBaseline(nn.Module):
    """Handles dual-network LNL baselines: coteaching, jocor, rmd, clcs (alias rnl)."""

    def __init__(
        self,
        net1: nn.Module,
        net2: nn.Module,
        method: str,
        num_classes: int,
        total_epochs: int = 45,
        warmup: int = 10,
    ):
        super().__init__()
        self.net1 = net1
        self.net2 = net2
        self.method = "clcs" if method == "rnl" else method
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.warmup = warmup

        if self.method == "clcs":
            dim = net1.bottleneck_dim
            conv_cls = nn.Conv3d if getattr(net1, "is_3d", False) else nn.Conv2d
            self.cdl_map = conv_cls(dim, dim, kernel_size=1, bias=False)
            self.register_buffer("class_sigma", torch.ones(num_classes, dtype=torch.float32))
            self.tau_clcs = 0.90

    def _forget_rate(self, epoch: int, max_forget: float = 0.25) -> float:
        if epoch < self.warmup:
            return 0.0
        return max_forget * min(1.0, (epoch - self.warmup + 1) / 20.0)

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img = batch["image"]
        y = batch["label"]
        coords = batch.get("coords", None)
        C = self.num_classes
        y_oh = _one_hot_nd(y, C)

        out1 = self.net1(img, coords=coords)
        out2 = self.net2(img, coords=coords)
        l1, l2 = out1["logits"], out2["logits"]
        p1, p2 = F.softmax(l1, dim=1), F.softmax(l2, dim=1)

        ce1 = F.cross_entropy(l1, y, reduction="none")
        ce2 = F.cross_entropy(l2, y, reduction="none")

        if self.method == "coteaching":
            r_forget = self._forget_rate(epoch, max_forget=0.25)
            if r_forget <= 0.0:
                loss = 0.5 * (ce1.mean() + ce2.mean() + soft_dice_loss(p1, y_oh) + soft_dice_loss(p2, y_oh))
            else:
                keep_ratio = 1.0 - r_forget
                # Foreground-aware per-class small-loss selection (Sec. 5.1)
                m1 = per_class_small_loss_mask(ce1, y, C, keep_ratio)
                m2 = per_class_small_loss_mask(ce2, y, C, keep_ratio)
                loss1 = (ce1 * m2).sum() / (m2.sum() + 1e-5) + soft_dice_loss(p1, y_oh, mask=m2.unsqueeze(1))
                loss2 = (ce2 * m1).sum() / (m1.sum() + 1e-5) + soft_dice_loss(p2, y_oh, mask=m1.unsqueeze(1))
                loss = 0.5 * (loss1 + loss2)
            return loss, {"loss_total": float(loss.item())}

        if self.method == "jocor":
            r_forget = self._forget_rate(epoch, max_forget=0.25)
            kl12 = F.kl_div(F.log_softmax(l1, dim=1), p2.detach(), reduction="none").sum(dim=1)
            kl21 = F.kl_div(F.log_softmax(l2, dim=1), p1.detach(), reduction="none").sum(dim=1)
            co_reg = 0.5 * (kl12 + kl21)
            joint_loss = 0.65 * (ce1 + ce2) + 0.35 * co_reg
            if r_forget <= 0.0:
                loss = joint_loss.mean() + 0.5 * (soft_dice_loss(p1, y_oh) + soft_dice_loss(p2, y_oh))
            else:
                keep_ratio = 1.0 - r_forget
                m = per_class_small_loss_mask(joint_loss, y, C, keep_ratio)
                loss = (joint_loss * m).sum() / (m.sum() + 1e-5) + 0.5 * (
                    soft_dice_loss(p1, y_oh, mask=m.unsqueeze(1)) + soft_dice_loss(p2, y_oh, mask=m.unsqueeze(1))
                )
            return loss, {"loss_total": float(loss.item())}

        if self.method == "rmd":
            if epoch < self.warmup:
                loss = 0.5 * (ce1.mean() + ce2.mean() + soft_dice_loss(p1, y_oh) + soft_dice_loss(p2, y_oh))
                return loss, {"loss_total": float(loss.item())}
            with torch.no_grad():
                pm = 0.5 * (p1 + p2).clamp(1e-6, 1.0)
                js = 0.5 * (
                    (p1 * torch.log(p1.clamp(1e-6) / pm)).sum(dim=1)
                    + (p2 * torch.log(p2.clamp(1e-6) / pm)).sum(dim=1)
                )
                rel = torch.exp(-3.0 * js).clamp(0.1, 1.0)
            loss_sup = 0.5 * ((ce1 * rel).sum() + (ce2 * rel).sum()) / (rel.sum() + 1e-5)
            unrel = (1.0 - rel).clamp(0.05, 1.0)
            dist1 = F.kl_div(F.log_softmax(l1, dim=1), p2.detach(), reduction="none").sum(dim=1)
            dist2 = F.kl_div(F.log_softmax(l2, dim=1), p1.detach(), reduction="none").sum(dim=1)
            loss_dist = 0.5 * ((dist1 * unrel).sum() + (dist2 * unrel).sum()) / (unrel.sum() + 1e-5)
            loss_dice = 0.5 * (
                soft_dice_loss(p1, y_oh, mask=rel.unsqueeze(1)) + soft_dice_loss(p2, y_oh, mask=rel.unsqueeze(1))
            )
            loss = loss_sup + 0.6 * loss_dist + loss_dice
            return loss, {"loss_total": float(loss.item())}

        if self.method == "clcs":
            f1 = out1["bottleneck"]
            f2_map = self.cdl_map(out2["bottleneck"])
            loss_dis = F.cosine_similarity(f1, f2_map, dim=1).mean()

            if epoch < self.warmup:
                loss_re = 0.5 * (ce1.mean() + ce2.mean() + soft_dice_loss(p1, y_oh) + soft_dice_loss(p2, y_oh))
                loss = loss_re + 0.1 * loss_dis
                return loss, {"loss_total": float(loss.item())}

            with torch.no_grad():
                conf1, pred1 = p1.max(dim=1)
                conf2, pred2 = p2.max(dim=1)
                sigma_batch = torch.zeros(C, device=img.device)
                for c in range(C):
                    c1 = ((conf1 > self.tau_clcs) & (pred1 == c)).float().sum()
                    c2 = ((conf2 > self.tau_clcs) & (pred2 == c)).float().sum()
                    sigma_batch[c] = 0.5 * (c1 + c2)
                self.class_sigma.mul_(0.9).add_(sigma_batch, alpha=0.1)
                t_c = (self.class_sigma / self.class_sigma.max().clamp(min=1.0)) * self.tau_clcs
                t_c = t_c.clamp(min=0.35, max=self.tau_clcs)
                thr_map = t_c[y]
                gamma = ((conf1 > thr_map) & (conf2 > thr_map) & (pred1 == y) & (pred2 == y)).float()

            _, rce1 = pixel_ce_rce(l1, y)
            _, rce2 = pixel_ce_rce(l2, y)
            c1_d, c2_d = p1.detach().max(dim=1).values, p2.detach().max(dim=1).values

            loss_re = 0.5 * ((ce1 * gamma).mean() + (ce2 * gamma).mean())
            loss_unre = 0.5 * (
                ((c1_d * ce1 + (1.0 - c1_d) * rce1) * (1.0 - gamma)).mean()
                + ((c2_d * ce2 + (1.0 - c2_d) * rce2) * (1.0 - gamma)).mean()
            )
            loss_dice = 0.5 * (
                soft_dice_loss(p1, y_oh, mask=gamma.unsqueeze(1).clamp(min=0.25))
                + soft_dice_loss(p2, y_oh, mask=gamma.unsqueeze(1).clamp(min=0.25))
            )
            loss = loss_re + 1.0 * loss_unre + 0.1 * loss_dis + 0.5 * loss_dice
            return loss, {"loss_total": float(loss.item())}

        raise ValueError(f"Unknown dual-net baseline: {self.method}")

    @torch.no_grad()
    def predict_logits(self, img: torch.Tensor, coords=None, use_ema: bool = True) -> torch.Tensor:
        return self.net1(img, coords=coords)["logits"]
