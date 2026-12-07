"""
DeSeG: Decoupling Interior Semantic Confusion from Boundary Perturbation for Noisy-Label Multi-Organ Segmentation.

Strictly aligned with the paper (Secs. 4, 5.1--5.9, Alg. 1) & Supplementary Sections S1--S3:
  1. Scale-Adaptive SDF Spatial Decoupling:
     - Tracks EMA equivalent organ radii r_k^(t) (m_r=0.99) and normalizes raw SDT^obs
       on-the-fly with d_max,k = min(d_0, 0.5 * r_k^(t)).
     - Partitions pixels into boundary band m_bnd = exp(-d^2 / (2*sigma_b^2)) and
       interior core m_core = max(eps_c, 1 - m_bnd).
  2. APNTE (Interior Channel M-Step):
     - Unified core set I_core = {m_core >= 0.50, max p^ema >= 0.60}.
     - Stage-1 end prototype init + EMA m_mu=0.95; detached q^cal (beta=0.35, tau_cal=0.15).
     - Uniform C x C transition update (m_T=0.95) with entrywise eps=1e-4 floor prior
       to row normalization, plus empty-class (<1e-4) freeze and empty-core batch skip.
  3. CB-OTR (Full-Grid Posterior E-Step):
     - Exact dual-potential log-domain Chizat KL-relaxed OT (5 scaling steps + final
       row-potential update) over minority-boosted prior hat_pi (eta=0.95).
     - Selective spatial-semantic gate g_i and reliable interior contrastive set S.
  4. Geo-SDF (Closed-Loop Distance Supervision):
     - Omission-muted class-aware Huber + occupancy BCE + bidirectional L1 consistency
       (lambda_cons=0.50) weighted by lambda_geo=0.40; canonical lambda_edge=0.00.
  5. Full 2D/2.5D (4D) & Native 3D (5D) tensor support plus all 11 Tab. 4 controls.
"""

import copy
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeSeGConfig:
    num_classes: int = 9
    warmup_epochs: int = 10
    ramp_epochs: int = 10
    ema_decay: float = 0.992
    radius_ema: float = 0.99
    d0: float = 15.0
    core_floor: float = 0.05
    bnd_sigma: float = 0.22
    proto_momentum: float = 0.95
    t_momentum: float = 0.95        # EMA decay m_T=0.95 (update weight 0.05)
    t_floor: float = 1e-4           # Entrywise floor before row normalization
    proto_temp: float = 0.15        # tau_cal = 0.15
    proto_fusion_w: float = 0.35    # beta = 0.35
    core_thresh: float = 0.50
    conf_thresh: float = 0.60
    rel_thresh: float = 0.70
    ot_eps: float = 1.0
    ot_iters: int = 5
    ot_tau: float = 0.25            # KL relaxation tau_ot = lambda_KL / (1 + lambda_KL)
    ot_prior_power: float = 0.95    # eta = 0.95
    ot_gamma_proto: float = 0.45    # gamma_s = 0.45
    ot_gamma_t: float = 1.0
    sdf_kappa: float = 6.0
    edge_sigma_i: float = 0.10      # App. B Eq. (20)
    # Loss weights
    w_ot: float = 1.0
    w_proto: float = 0.12           # lambda_proto = 0.12
    w_geo: float = 0.40             # lambda_geo = 0.40
    lambda_cons: float = 0.50       # Folded inside L_sdf (Eq. 8)
    w_edge: float = 0.00            # Canonical DeSeG = 0.00; DeSeG (+ Edge) = 0.02
    # Component & mechanism-specificity ablation switches (Tab. 4)
    use_apnte: bool = True
    use_anat_pos: bool = True
    use_cbotr: bool = True
    use_geosdf: bool = True
    use_edge_loss: bool = False
    use_proto_con: bool = True
    use_selective_gate: bool = True
    fixed_dmax: bool = False
    core_mode: str = "sdf"          # {"sdf", "global", "obs_dist", "conf_matched", "entropy"}
    ot_mode: str = "relaxed"        # {"relaxed", "softmax", "balanced"}


def _interp_mode(ndim: int) -> str:
    return "trilinear" if ndim == 5 else "bilinear"


def _one_hot_nd(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    oh = F.one_hot(target.clamp(0, num_classes - 1), num_classes=num_classes)
    if target.ndim == 3:  # (B, H, W)
        return oh.permute(0, 3, 1, 2).float()
    return oh.permute(0, 4, 1, 2, 3).float()  # (B, D, H, W)


def soft_dice_loss(
    probs: torch.Tensor,
    target_onehot: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Multi-class foreground Soft Dice Loss supporting 4D (2D/2.5D) and 5D (3D) tensors."""
    p = probs[:, 1:]
    t = target_onehot[:, 1:]
    if mask is not None:
        p = p * mask
        t = t * mask
    dims = (0,) + tuple(range(2, p.ndim))
    inter = (p * t).sum(dim=dims)
    denom = p.sum(dim=dims) + t.sum(dim=dims)
    valid = t.sum(dim=dims) > 1.0
    dice = (2.0 * inter + eps) / (denom + eps)
    if valid.any():
        return 1.0 - dice[valid].mean()
    return 1.0 - dice.mean()


def unbalanced_sinkhorn_ot(
    cost: torch.Tensor,
    target_prior: torch.Tensor,
    eps: float = 1.0,
    n_iters: int = 5,
    tau_ot: float = 0.25,
) -> torch.Tensor:
    """
    Exact dual-potential log-domain one-sided KL-relaxed entropic OT (Chizat et al. 2018;
    Appendix A Eq. 14):
      f^(s) = -logsumexp(g^(s-1) - C/eps, dim=1)
      g^(s) = tau_ot * (log(M * pi_hat) - logsumexp(f^(s) - C/eps, dim=0))
    followed by a final row-potential update f^final so every row sums strictly to 1.
    - tau_ot = 0.0 -> g = 0 -> exact independent per-pixel softmax decoding.
    - tau_ot = 1.0 -> exact balanced Sinkhorn-Knopp scaling.
    """
    M, C = cost.shape
    neg_cost = (-cost / max(eps, 1e-4)).float()
    if tau_ot <= 0.0:
        return F.softmax(neg_cost, dim=1)

    log_c_mass = (
        torch.log(target_prior.clamp(min=1e-7).float())
        + math.log(float(M))
    ).unsqueeze(0)  # (1, C)

    g = torch.zeros((1, C), device=cost.device, dtype=torch.float32)
    for _ in range(n_iters):
        f = -torch.logsumexp(neg_cost + g, dim=1, keepdim=True)
        g = tau_ot * (log_c_mass - torch.logsumexp(neg_cost + f, dim=0, keepdim=True))

    f_final = -torch.logsumexp(neg_cost + g, dim=1, keepdim=True)
    return torch.exp(f_final + g + neg_cost)


def geodesic_boundary_loss(
    gray: torch.Tensor,
    probs: torch.Tensor,
    geo_sdf: Optional[torch.Tensor],
    bnd_mask: torch.Tensor,
    sigma_i: float = 0.10,
) -> torch.Tensor:
    """Optional pairwise intensity-weighted smoothness loss L_edge (App. B Eq. 20; 2D & 3D)."""
    denom = 2.0 * (sigma_i ** 2) + 1e-8
    spatial_axes = list(range(2, probs.ndim))
    prob_terms = []
    sdf_terms = []

    for ax in spatial_axes:
        sl_a = [slice(None)] * probs.ndim
        sl_b = [slice(None)] * probs.ndim
        sl_a[ax] = slice(None, -1)
        sl_b[ax] = slice(1, None)
        sa, sb = tuple(sl_a), tuple(sl_b)

        w_int = torch.exp(-((gray[sa] - gray[sb]) ** 2) / denom)
        w_pair = 0.5 * (bnd_mask[sa] + bnd_mask[sb]) * w_int
        w_sum = w_pair.sum() + 1e-5
        diff_p = (probs[sa] - probs[sb]).abs().mean(dim=1, keepdim=True)
        prob_terms.append((w_pair * diff_p).sum() / w_sum)
        if geo_sdf is not None:
            diff_s = (geo_sdf[sa] - geo_sdf[sb]).abs().mean(dim=1, keepdim=True)
            sdf_terms.append((w_pair * diff_s).sum() / w_sum)

    loss = sum(prob_terms) / len(prob_terms)
    if sdf_terms:
        loss = loss + 0.5 * (sum(sdf_terms) / len(sdf_terms))
    return loss


class DeSeGTrainer(nn.Module):
    """Manages student/EMA teacher, running radii r_k^(t), prototypes mu_c, and T_hat."""

    def __init__(self, student: nn.Module, cfg: DeSeGConfig):
        super().__init__()
        self.cfg = cfg
        self.student = student
        self.teacher = copy.deepcopy(student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        C = cfg.num_classes
        K = C - 1
        anat_dim = student.anat_dim if cfg.use_anat_pos else student.emb_dim
        self.register_buffer("prototypes", torch.zeros(C, anat_dim))
        self.register_buffer("proto_initialized", torch.zeros(C, dtype=torch.bool))
        self.register_buffer("T_est", torch.eye(C))
        self.register_buffer("running_radius", torch.full((K,), float(cfg.d0) * 2.0))
        self.register_buffer("radius_initialized", torch.zeros(K, dtype=torch.bool))
        self._last_active_classes = torch.zeros(C, dtype=torch.bool)

    @torch.no_grad()
    def update_ema(self, step: int, epoch: Optional[int] = None):
        """Main Alg. 1: copy teacher weights for t < E_w - 1, then EMA update for t >= E_w - 1."""
        if epoch is not None and epoch < self.cfg.warmup_epochs - 1:
            for pt, ps in zip(self.teacher.parameters(), self.student.parameters()):
                pt.data.copy_(ps.data)
            for bt, bs in zip(self.teacher.buffers(), self.student.buffers()):
                bt.data.copy_(bs.data)
            return
        alpha = self.cfg.ema_decay if epoch is not None else min(1.0 - 1.0 / (step + 1.0), self.cfg.ema_decay)
        for pt, ps in zip(self.teacher.parameters(), self.student.parameters()):
            pt.data.mul_(alpha).add_(ps.data, alpha=1.0 - alpha)
        for bt, bs in zip(self.teacher.buffers(), self.student.buffers()):
            bt.data.copy_(bs.data)

    @torch.no_grad()
    def _update_running_radius_and_norm_sdt(
        self,
        batch: Dict[str, torch.Tensor],
        p_ema: torch.Tensor,
        epoch: int,
    ) -> Optional[torch.Tensor]:
        """
        App. B Eq. (16): Track r_k^(t) via EMA (m_r=0.99) from active foreground area/volume
        of warm-up masks (Stage 1) or EMA teacher (Stage 2), and normalize raw SDT^obs
        on-the-fly with d_max,k = min(d_0, 0.5 * r_k^(t)).
        """
        K = self.cfg.num_classes - 1
        is_3d = p_ema.ndim == 5
        spatial_dims = tuple(range(2, p_ema.ndim))
        y_noisy = batch["label"]

        if epoch <= self.cfg.warmup_epochs:
            src_oh = _one_hot_nd(y_noisy, self.cfg.num_classes)[:, 1:]
        else:
            src_oh = _one_hot_nd(p_ema.argmax(dim=1), self.cfg.num_classes)[:, 1:]

        # Active foreground area/volume per sample -> mean over slices/volumes containing class k
        counts = src_oh.sum(dim=spatial_dims)  # (B, K)
        voxel_vol = batch.get("voxel_vol", None)  # Optional physical mm^3 scaling for 3D
        for k in range(K):
            pos = counts[:, k] > 0
            if not pos.any():
                continue
            mean_cnt = counts[pos, k].mean()
            if is_3d:
                if voxel_vol is not None:
                    vol_mm3 = mean_cnt * float(voxel_vol.mean().item())
                else:
                    vol_mm3 = mean_cnt
                eq_rad = torch.pow((3.0 * vol_mm3) / (4.0 * math.pi), 1.0 / 3.0)
            else:
                eq_rad = torch.sqrt(mean_cnt / math.pi)
            if not self.radius_initialized[k]:
                self.running_radius[k] = eq_rad.clamp(min=2.0)
                self.radius_initialized[k] = True
            else:
                mr = self.cfg.radius_ema
                self.running_radius[k] = (
                    mr * self.running_radius[k] + (1.0 - mr) * eq_rad.clamp(min=2.0)
                )

        if "sdt_raw" in batch and batch["sdt_raw"] is not None:
            sdt_raw = batch["sdt_raw"].float()
            if self.cfg.fixed_dmax:
                d_max = torch.full_like(self.running_radius, float(self.cfg.d0))
            else:
                d_max = torch.clamp(0.5 * self.running_radius, min=1.0, max=float(self.cfg.d0))
            view_shape = (1, K) + (1,) * (sdt_raw.ndim - 2)
            d_max_v = d_max.view(view_shape)
            return torch.clamp(sdt_raw, -d_max_v, d_max_v) / d_max_v

        if "tsdm" in batch and batch["tsdm"] is not None:
            return batch["tsdm"].float()
        return None

    @torch.no_grad()
    def _compute_core_boundary_masks(
        self,
        t_out: Dict[str, torch.Tensor],
        p_ema: torch.Tensor,
        phi_obs: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Eq. (3) spatial decoupling plus Tab. 4 mechanism-specificity controls:
        Returns (m_core_for_ot, m_bnd, m_core_for_apnte).
        """
        C = self.cfg.num_classes
        eps_c = self.cfg.core_floor
        mode = self.cfg.core_mode

        if mode == "entropy" or not self.cfg.use_geosdf or "geo_sdf" not in t_out:
            ent = -(p_ema * torch.log(p_ema.clamp(min=1e-7))).sum(dim=1, keepdim=True) / math.log(C)
            bnd = ent.clamp(0.0, 1.0)
            core = (1.0 - bnd).clamp(min=eps_c, max=1.0)
            return core, bnd, core

        geo_sdf = t_out["geo_sdf"]
        min_abs_d = geo_sdf.abs().min(dim=1, keepdim=True)[0]
        bnd = torch.exp(-(min_abs_d ** 2) / (2.0 * (self.cfg.bnd_sigma ** 2)))
        core = torch.clamp(1.0 - bnd, min=eps_c, max=1.0)

        if mode == "global":
            return core, bnd, torch.ones_like(core)

        if mode == "obs_dist" and phi_obs is not None:
            obs_d = phi_obs.abs().min(dim=1, keepdim=True)[0]
            obs_bnd = torch.exp(-(obs_d ** 2) / (2.0 * (self.cfg.bnd_sigma ** 2)))
            apnte_core = torch.clamp(1.0 - obs_bnd, min=eps_c, max=1.0)
            return core, bnd, apnte_core

        if mode == "conf_matched":
            # Pixel-budget-matched confidence mask matching SDF core pixel count (Tab. 4)
            conf = p_ema.max(dim=1, keepdim=True)[0]
            sdf_count = int((core >= self.cfg.core_thresh).sum().item())
            flat_conf = conf.reshape(-1)
            if 0 < sdf_count < flat_conf.numel():
                thresh = torch.topk(flat_conf, k=sdf_count, largest=True).values[-1]
                apnte_core = torch.where(conf >= thresh, torch.ones_like(core), torch.full_like(core, eps_c))
            else:
                apnte_core = torch.ones_like(core)
            return core, bnd, apnte_core

        return core, bnd, core

    @torch.no_grad()
    def _update_prototypes_and_transition(
        self,
        t_out: Dict[str, torch.Tensor],
        y_noisy: torch.Tensor,
        apnte_core: torch.Tensor,
        epoch: int,
    ):
        """
        APNTE detached interior channel M-step (Eq. 5, App. B L1071-1080):
          - Unified I_core = {m_core >= 0.50, max p^ema >= 0.60}.
          - Stage-1 end prototype init (random unit fallback if class absent).
          - Uniform C x C transition update with m_T=0.95 and entrywise eps=1e-4 floor.
          - Empty-class (<1e-4 core mass) freezes mu_c and T_est[c,:] and excludes c from C_mu.
          - Empty I_core skips the entire APNTE update for the batch.
        """
        C = self.cfg.num_classes
        emb_map = t_out["anat_emb"] if self.cfg.use_anat_pos else t_out["emb"]
        spatial_emb = emb_map.shape[2:]
        imode = _interp_mode(emb_map.ndim)

        p_ema = F.softmax(t_out["logits"], dim=1)
        p_low = F.interpolate(p_ema, size=spatial_emb, mode=imode, align_corners=False)
        core_low = F.interpolate(apnte_core, size=spatial_emb, mode=imode, align_corners=False)
        y_low = F.interpolate(y_noisy.unsqueeze(1).float(), size=spatial_emb, mode="nearest").long().squeeze(1)

        D = emb_map.shape[1]
        p_flat = p_low.movedim(1, -1).reshape(-1, C)
        emb_flat = emb_map.movedim(1, -1).reshape(-1, D)
        core_flat = core_low.reshape(-1)
        y_flat = y_low.reshape(-1)

        conf_flat, pred_flat = p_flat.max(dim=1)
        if self.cfg.core_mode == "global":
            i_core = conf_flat >= self.cfg.conf_thresh
        else:
            i_core = (core_flat >= self.cfg.core_thresh) & (conf_flat >= self.cfg.conf_thresh)

        active_classes = torch.zeros(C, dtype=torch.bool, device=y_noisy.device)
        if not i_core.any():
            if epoch == self.cfg.warmup_epochs:
                for c in range(C):
                    if not self.proto_initialized[c]:
                        self.prototypes[c] = F.normalize(torch.randn(D, device=y_noisy.device), dim=0, eps=1e-6)
                        self.proto_initialized[c] = True
            self._last_active_classes = active_classes
            return

        p_core = p_flat[i_core]
        emb_core = emb_flat[i_core]
        w_core = core_flat[i_core]
        y_core = y_flat[i_core]
        pred_core = pred_flat[i_core]

        # Main Alg. 1: passive warm-start activates at t >= E_w - 1 (final two warm-up epochs)
        if epoch < self.cfg.warmup_epochs - 1:
            return

        # Stage-1 end prototype initialization (t == E_w) or lazy init for unseen classes
        if epoch == self.cfg.warmup_epochs:
            for c in range(C):
                sel = pred_core == c
                if sel.any():
                    w_c = w_core[sel].unsqueeze(1)
                    mu_c = F.normalize((emb_core[sel] * w_c).sum(dim=0), dim=0, eps=1e-6)
                    self.prototypes[c] = mu_c
                    self.proto_initialized[c] = True
                elif not self.proto_initialized[c]:
                    self.prototypes[c] = F.normalize(torch.randn(D, device=y_noisy.device), dim=0, eps=1e-6)
                    self.proto_initialized[c] = True

        # Calibrated detached responsibilities q^cal (App. B Eq. 17)
        if self.proto_initialized.any():
            sim = torch.matmul(emb_core, self.prototypes.T)  # (N_core, C)
            s_tilde = F.softmax(sim / self.cfg.proto_temp, dim=1)
            beta = self.cfg.proto_fusion_w
            unnorm = (p_core.clamp(min=1e-7) ** (1.0 - beta)) * (s_tilde.clamp(min=1e-7) ** beta)
            q_cal = unnorm / unnorm.sum(dim=1, keepdim=True).clamp(min=1e-7)
        else:
            q_cal = p_core

        # Core responsibility mass per class (empty-class rule: < 1e-4 freezes row & prototype)
        w_q = q_cal * w_core.unsqueeze(1)  # (N_core, C)
        row_mass = w_q.sum(dim=0)          # (C,)
        active_classes = row_mass >= 1e-4
        self._last_active_classes = active_classes

        # 1. Prototype EMA update (m_mu = 0.95)
        m_mu = self.cfg.proto_momentum
        for c in range(C):
            if not active_classes[c]:
                continue
            a_bar = F.normalize(torch.matmul(w_q[:, c], emb_core), dim=0, eps=1e-6)
            if not self.proto_initialized[c]:
                self.prototypes[c] = a_bar
                self.proto_initialized[c] = True
            else:
                self.prototypes[c] = F.normalize(m_mu * self.prototypes[c] + (1.0 - m_mu) * a_bar, dim=0, eps=1e-6)

        # 2. Uniform C x C transition update (passive warm-start t >= E_w - 1 & Stage 2, Main Eq. 5 & Alg. 1)
        if epoch >= self.cfg.warmup_epochs - 1 and self.cfg.use_apnte:
            y_oh = F.one_hot(y_core.clamp(0, C - 1), num_classes=C).float()
            joint = torch.matmul(w_q.T, y_oh)  # (C, C)
            m_t = self.cfg.t_momentum
            T_new = self.T_est.clone()
            for c in range(C):
                if not active_classes[c]:
                    continue
                t_tilde = joint[c] / row_mass[c]
                row_upd = m_t * self.T_est[c] + (1.0 - m_t) * t_tilde
                row_upd = row_upd.clamp(min=self.cfg.t_floor)
                T_new[c] = row_upd / row_upd.sum()
            self.T_est.copy_(T_new)


    @torch.no_grad()
    def _compute_ot_refurbished_targets(
        self,
        t_out: Dict[str, torch.Tensor],
        y_noisy: torch.Tensor,
        core_mask: torch.Tensor,
        ramp: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        CB-OTR full-grid posterior E-step (Eqs. 6-7, App. A Eq. 14, App. B Eq. 18).
        Returns (q_full, r_full) at full spatial resolution (4D or 5D).
        """
        C = self.cfg.num_classes
        emb_map = t_out["anat_emb"] if self.cfg.use_anat_pos else t_out["emb"]
        full_spatial = t_out["logits"].shape[2:]
        low_spatial = emb_map.shape[2:]
        imode = _interp_mode(emb_map.ndim)
        B = y_noisy.shape[0]
        D = emb_map.shape[1]

        p_ema = F.softmax(t_out["logits"], dim=1)
        p_low = F.interpolate(p_ema, size=low_spatial, mode=imode, align_corners=False)
        core_low = F.interpolate(core_mask, size=low_spatial, mode=imode, align_corners=False)
        y_low = F.interpolate(y_noisy.unsqueeze(1).float(), size=low_spatial, mode="nearest").long().squeeze(1)

        p_flat = p_low.movedim(1, -1).reshape(-1, C)
        emb_flat = emb_map.movedim(1, -1).reshape(-1, D)
        core_flat = core_low.reshape(-1, 1)
        y_flat = y_low.reshape(-1).clamp(0, C - 1)

        # Term 1: EMA teacher negative log-probability
        cost_ema = -torch.log(p_flat.clamp(min=1e-6))

        # Term 2: Prototype alignment energy -gamma_s * s_ic (Main Eq. 6, Supp Eq. S2)
        if self.proto_initialized.any():
            sim = torch.matmul(emb_flat, self.prototypes.T)
            cost_proto = -self.cfg.ot_gamma_proto * sim
        else:
            cost_proto = torch.zeros_like(cost_ema)

        # Term 3: Geometry-modulated noisy observation likelihood -m_core * log((T_t)_{c, y_tilde})
        eye = torch.eye(C, device=y_noisy.device)
        if self.cfg.use_apnte:
            T_eff = (1.0 - ramp) * eye + ramp * self.T_est
        else:
            # Tab. 4 control: DeSeG (w/o APNTE, T == I) with entrywise floor before row-norm
            T_eff = eye
        T_eff = T_eff.clamp(min=self.cfg.t_floor)
        T_eff = T_eff / T_eff.sum(dim=1, keepdim=True)
        t_like = T_eff[:, y_flat].T.clamp(min=self.cfg.t_floor)
        cost_t = -self.cfg.ot_gamma_t * core_flat * torch.log(t_like)

        total_cost = cost_ema + cost_proto + cost_t

        # Minority-boosted batch prior over all classes 0..K (App. B Eq. 18)
        bar_p = p_flat.mean(dim=0)
        hat_pi = (bar_p + 1e-6).pow(self.cfg.ot_prior_power)
        hat_pi = hat_pi / hat_pi.sum().clamp(min=1e-7)

        if not self.cfg.use_cbotr or self.cfg.ot_mode == "softmax":
            tau_eff = 0.0
        elif self.cfg.ot_mode == "balanced":
            tau_eff = 1.0
        else:
            tau_eff = float(self.cfg.ot_tau)

        q_flat = unbalanced_sinkhorn_ot(
            total_cost,
            hat_pi,
            eps=self.cfg.ot_eps,
            n_iters=self.cfg.ot_iters,
            tau_ot=tau_eff,
        )

        # Reliability r_i = 1 - H(q_i) / log(C) in [0, 1]
        ent = -(q_flat * torch.log(q_flat.clamp(min=1e-7))).sum(dim=1, keepdim=True)
        rel_flat = (1.0 - ent / math.log(C)).clamp(0.0, 1.0)

        q_low = q_flat.reshape((B,) + low_spatial + (C,)).movedim(-1, 1)
        rel_low = rel_flat.reshape((B,) + low_spatial + (1,)).movedim(-1, 1)

        q_full = F.interpolate(q_low, size=full_spatial, mode=imode, align_corners=False)
        q_full = q_full / q_full.sum(dim=1, keepdim=True).clamp(min=1e-7)
        rel_full = F.interpolate(rel_low, size=full_spatial, mode=imode, align_corners=False).clamp(0.0, 1.0)
        return q_full, rel_full

    @torch.no_grad()
    def infer_refurbished_targets(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
    ) -> torch.Tensor:
        """Offline fixed-corpus diagnostic helper returning gated CB-OTR target probs y_hat."""
        self.teacher.eval()
        img = batch["image"]
        coords = batch.get("coords", None)
        y_noisy = batch["label"]
        t_out = self.teacher(img, coords)
        p_ema = F.softmax(t_out["logits"], dim=1)
        phi_obs = self._update_running_radius_and_norm_sdt(batch, p_ema, epoch)
        core_mask, bnd_mask, _ = self._compute_core_boundary_masks(t_out, p_ema, phi_obs)

        ramp = min(1.0, max(0.0, (epoch - self.cfg.warmup_epochs) / float(max(1, self.cfg.ramp_epochs))))
        q_refurb, rel_w = self._compute_ot_refurbished_targets(t_out, y_noisy, core_mask, ramp)
        y_oh = _one_hot_nd(y_noisy, self.cfg.num_classes)
        disagree = (q_refurb.argmax(dim=1, keepdim=True) != y_noisy.unsqueeze(1)).float()
        if self.cfg.use_selective_gate:
            g_i = (bnd_mask + (1.0 - bnd_mask) * disagree * rel_w).clamp(0.0, 1.0)
        else:
            g_i = torch.ones_like(bnd_mask)
        return (1.0 - g_i) * y_oh + g_i * q_refurb

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        epoch: int,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img_w = batch["image"]
        img_s = batch.get("image_strong", img_w)
        gray = batch.get("gray", img_w[:, :1])
        coords = batch.get("coords", None)
        y_noisy = batch["label"]
        C = self.cfg.num_classes
        K = C - 1

        # 1. EMA teacher forward on weakly augmented input
        with torch.no_grad():
            self.teacher.eval()
            t_out = self.teacher(img_w, coords)
            p_ema = F.softmax(t_out["logits"], dim=1)
            phi_obs = self._update_running_radius_and_norm_sdt(batch, p_ema, epoch)
            if epoch >= self.cfg.warmup_epochs - 1:
                core_mask, bnd_mask, apnte_core = self._compute_core_boundary_masks(t_out, p_ema, phi_obs)
                self._update_prototypes_and_transition(t_out, y_noisy, apnte_core, epoch)
            else:
                core_mask, bnd_mask = None, None

        # 2. Student forward on strongly augmented input
        s_out = self.student(img_s, coords)
        s_logits = s_out["logits"]
        s_probs = F.softmax(s_logits, dim=1)
        y_oh = _one_hot_nd(y_noisy, C)

        stats: Dict[str, float] = {}
        is_warmup = epoch <= self.cfg.warmup_epochs

        if is_warmup:
            loss_sem = F.cross_entropy(s_logits, y_noisy) + soft_dice_loss(s_probs, y_oh)
            loss_geo = s_logits.new_tensor(0.0)
            if self.cfg.use_geosdf and "geo_sdf" in s_out and phi_obs is not None:
                s_sdf = s_out["geo_sdf"]
                loss_huber = F.smooth_l1_loss(s_sdf, phi_obs, beta=0.2)
                sdf_occ = torch.sigmoid(self.cfg.sdf_kappa * s_sdf)
                loss_bce = F.binary_cross_entropy(sdf_occ.clamp(1e-5, 1.0 - 1e-5), y_oh[:, 1:])
                loss_geo = loss_huber + loss_bce
            total = loss_sem + self.cfg.w_geo * loss_geo
            stats["loss_total"] = float(total.item())
            stats["loss_sem"] = float(loss_sem.item())
            stats["loss_geo"] = float(loss_geo.item())
            stats["phase"] = 0.0
            return total, stats

        # Stage 2 (t > E_w): Decoupled Semantic-Geometric Refinement
        ramp = min(1.0, (epoch - self.cfg.warmup_epochs) / float(max(1, self.cfg.ramp_epochs)))

        with torch.no_grad():
            q_refurb, rel_w = self._compute_ot_refurbished_targets(t_out, y_noisy, core_mask, ramp)

        disagree = (q_refurb.argmax(dim=1, keepdim=True) != y_noisy.unsqueeze(1)).float()
        if self.cfg.use_selective_gate:
            g_i = (bnd_mask + (1.0 - bnd_mask) * disagree * rel_w).clamp(0.0, 1.0)
        else:
            g_i = torch.ones_like(bnd_mask)
        y_hat = (1.0 - g_i) * y_oh + g_i * q_refurb

        # (A) Reliability-weighted CE + Soft Dice on gated targets y_hat
        log_p = F.log_softmax(s_logits, dim=1)
        ce_map = -(y_hat * log_p).sum(dim=1, keepdim=True)
        loss_ce = (ce_map * rel_w).sum() / (rel_w.sum() + 1e-5)
        loss_dice = soft_dice_loss(s_probs, y_hat, mask=rel_w)
        loss_ot = loss_ce + loss_dice

        # (B) Core-weighted Forward Alignment Loss L_fwd (App. B Eq. 17a)
        loss_fwd = s_logits.new_tensor(0.0)
        if self.cfg.use_apnte:
            eye = torch.eye(C, device=y_noisy.device)
            T_eff = (1.0 - ramp) * eye + ramp * self.T_est
            p_moved = s_probs.movedim(1, -1)
            p_proj = torch.matmul(p_moved, T_eff).movedim(-1, 1).clamp(min=1e-6)
            fwd_ce_map = -(y_oh * torch.log(p_proj)).sum(dim=1, keepdim=True)
            loss_fwd_ce = (fwd_ce_map * core_mask).sum() / (core_mask.sum() + 1e-5)
            loss_fwd_dice = soft_dice_loss(p_proj, y_oh, mask=core_mask)
            loss_fwd = loss_fwd_ce + loss_fwd_dice

        lam_fwd = 0.40 * (1.0 - 0.5 * ramp)
        loss_sem = self.cfg.w_ot * loss_ot + lam_fwd * loss_fwd

        # (C) Reliable Interior Prototype Contrastive Alignment L_proto (Eq. 9)
        loss_proto = s_logits.new_tensor(0.0)
        active_mask = self._last_active_classes.to(y_noisy.device) & self.proto_initialized
        if self.cfg.use_proto_con and int(active_mask.sum().item()) >= 2:
            s_emb = s_out["anat_emb"] if self.cfg.use_anat_pos else s_out["emb"]
            low_sp = s_emb.shape[2:]
            imode = _interp_mode(s_emb.ndim)
            D = s_emb.shape[1]
            c_low = F.interpolate(core_mask, size=low_sp, mode=imode, align_corners=False).reshape(-1)
            r_low = F.interpolate(rel_w, size=low_sp, mode=imode, align_corners=False).reshape(-1)
            p_low = F.interpolate(p_ema, size=low_sp, mode=imode, align_corners=False).max(dim=1)[0].reshape(-1)
            q_low = F.interpolate(q_refurb, size=low_sp, mode=imode, align_corners=False)
            c_star = q_low.argmax(dim=1).reshape(-1)

            sel = (
                (c_low >= self.cfg.core_thresh)
                & (p_low >= self.cfg.conf_thresh)
                & (r_low >= self.cfg.rel_thresh)
                & active_mask[c_star]
            )
            if sel.any():
                idx = torch.nonzero(sel, as_tuple=False).squeeze(1)
                if idx.numel() > 2048:
                    perm = torch.randperm(idx.numel(), device=idx.device)[:2048]
                    idx = idx[perm]
                e_sub = s_emb.movedim(1, -1).reshape(-1, D)[idx]
                t_sub = c_star[idx]
                active_ids = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
                protos_act = self.prototypes[active_ids].detach()
                remap = torch.full((C,), -1, dtype=torch.long, device=y_noisy.device)
                remap[active_ids] = torch.arange(active_ids.numel(), device=y_noisy.device)
                logits_p = torch.matmul(e_sub, protos_act.T) / self.cfg.proto_temp
                loss_proto = F.cross_entropy(logits_p, remap[t_sub])

        # (D) Closed-loop Geo-SDF Supervision L_sdf (Eq. 8, App. B L1104)
        loss_geo = s_logits.new_tensor(0.0)
        if self.cfg.use_geosdf and "geo_sdf" in s_out:
            s_sdf = s_out["geo_sdf"]
            sdf_occ = torch.sigmoid(self.cfg.sdf_kappa * s_sdf)
            loss_bce = F.binary_cross_entropy(
                sdf_occ.clamp(1e-5, 1.0 - 1e-5),
                y_hat[:, 1:].detach().clamp(0.0, 1.0),
            )
            # Bidirectional semantic-occupancy L1 consistency (Main Eq. 9, Supp Tab. S3: lambda_cons=0.50)
            loss_cons = F.l1_loss(s_probs[:, 1:], sdf_occ.detach()) + F.l1_loss(sdf_occ, s_probs[:, 1:].detach())

            loss_huber = s_logits.new_tensor(0.0)
            if phi_obs is not None:
                spatial_dims = tuple(range(2, y_oh.ndim))
                q_oh = _one_hot_nd(q_refurb.argmax(dim=1), C)[:, 1:]
                obs_absent = y_oh[:, 1:].sum(dim=spatial_dims) == 0
                rec_present = q_oh.sum(dim=spatial_dims) > 0
                v_k = (1.0 - (obs_absent & rec_present).float()).view((y_oh.shape[0], K) + (1,) * (y_oh.ndim - 2))
                w_sdf = v_k * core_mask * (1.0 - g_i * disagree)
                huber_map = F.smooth_l1_loss(s_sdf, phi_obs, reduction="none", beta=0.2)
                loss_huber = (huber_map * w_sdf).sum() / (w_sdf.sum() + 1e-5)

            loss_geo = loss_huber + loss_bce + self.cfg.lambda_cons * loss_cons

        # (E) Optional pairwise intensity smoothing L_edge (disabled in canonical DeSeG: w_edge=0.00)
        loss_edge = s_logits.new_tensor(0.0)
        if self.cfg.use_edge_loss and self.cfg.w_edge > 0.0:
            loss_edge = geodesic_boundary_loss(
                gray, s_probs, s_out.get("geo_sdf", None), bnd_mask, sigma_i=self.cfg.edge_sigma_i
            )

        # Main Eq. (10): L_DeSeG = L_sem + lambda_geo * L_sdf + rho_t * lambda_proto * L_proto + rho_t * lambda_edge * L_edge
        total = loss_sem + self.cfg.w_geo * loss_geo + ramp * self.cfg.w_proto * loss_proto + ramp * self.cfg.w_edge * loss_edge

        stats["loss_total"] = float(total.item())
        stats["loss_sem"] = float(loss_sem.item())
        stats["loss_ot"] = float(loss_ot.item())
        stats["loss_fwd"] = float(loss_fwd.item())
        stats["loss_proto"] = float(loss_proto.item())
        stats["loss_geo"] = float(loss_geo.item())
        stats["loss_edge"] = float(loss_edge.item())
        stats["phase"] = 1.0
        return total, stats
