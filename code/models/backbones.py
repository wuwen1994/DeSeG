"""
Multi-Scale 2D/2.5D and Native 3D Segmentation Backbones with Dual Semantic/Geometric Heads
for DeSeG and Noisy-Label Medical Segmentation Baselines.

Aligned with the paper (Secs. 4, 5.1, 5.4, 5.6, and Appendix B):
  - 2D / 2.5D FPN-UNet (96-ch decoder) with timm encoders:
      ResNet-34, ConvNeXt-Tiny, Swin-Tiny, 2.5D 3-slice ResNet-34 (+ PureResEncoder fallback).
  - Native 3D U-Net (DeSeGNet3D) for 96x160x160 volumetric patches.
  - Multi-frequency Fourier positional encoder: L=6 dyadic bands {2^0 pi, ..., 2^5 pi}
    (24-D in 2D, 36-D in 3D), linear projections phi_v / phi_p to D=64 on S^63,
    plus pos_mode in {"fourier", "raw", "none"} for Tab. 4 ablations.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


BACKBONE_ALIASES = {
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "resnet34_25d": "resnet34",
}


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvGNAct3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AnatomicalPositionalEncoder(nn.Module):
    """
    2D chirality-preserving positional encoder (Eq. 4, Appendix B).
    - pos_mode="fourier": L=6 dyadic Fourier bands {2^0 pi, ..., 2^5 pi} -> 24-D [sin, cos]
      projected via linear 1x1 head phi_p to D=64 and normalized onto S^{D-1}.
    - pos_mode="raw": 2-D raw coordinates (u, v) projected via linear 1x1 head to D=64.
    """

    def __init__(self, num_freqs: int = 6, out_dim: int = 64, pos_mode: str = "fourier"):
        super().__init__()
        self.num_freqs = num_freqs
        self.pos_mode = pos_mode
        freqs = [2.0 ** i * math.pi for i in range(num_freqs)]
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
        in_dim = (4 * num_freqs) if pos_mode == "fourier" else 2
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=True)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if self.pos_mode == "fourier":
            feats = []
            for f in self.freqs:
                feats.append(torch.sin(coords * f))
                feats.append(torch.cos(coords * f))
            x = torch.cat(feats, dim=1)
        else:
            x = coords
        return F.normalize(self.proj(x), dim=1, eps=1e-6)


class AnatomicalPositionalEncoder3D(nn.Module):
    """
    3D chirality-preserving positional encoder (Sec. 5.6, Appendix B).
    - pos_mode="fourier": L=6 dyadic Fourier bands -> 36-D [sin, cos] -> linear 1x1x1 to D=64.
    - pos_mode="raw": 3-D raw coordinates (z, y, x) -> linear 1x1x1 to D=64.
    """

    def __init__(self, num_freqs: int = 6, out_dim: int = 64, pos_mode: str = "fourier"):
        super().__init__()
        self.num_freqs = num_freqs
        self.pos_mode = pos_mode
        freqs = [2.0 ** i * math.pi for i in range(num_freqs)]
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
        in_dim = (6 * num_freqs) if pos_mode == "fourier" else 3
        self.proj = nn.Conv3d(in_dim, out_dim, kernel_size=1, bias=True)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if self.pos_mode == "fourier":
            feats = []
            for f in self.freqs:
                feats.append(torch.sin(coords * f))
                feats.append(torch.cos(coords * f))
            x = torch.cat(feats, dim=1)
        else:
            x = coords
        return F.normalize(self.proj(x), dim=1, eps=1e-6)


class FPNUNetDecoder(nn.Module):
    """Multi-scale 96-channel FPN-UNet decoder fusing 4 encoder stages."""

    def __init__(self, enc_channels, dec_dim: int = 96):
        super().__init__()
        c1, c2, c3, c4 = enc_channels[-4:]
        self.lat4 = ConvGNAct(c4, dec_dim, k=1, p=0)
        self.lat3 = ConvGNAct(c3, dec_dim, k=1, p=0)
        self.lat2 = ConvGNAct(c2, dec_dim, k=1, p=0)
        self.lat1 = ConvGNAct(c1, dec_dim, k=1, p=0)

        self.smooth3 = ConvGNAct(dec_dim, dec_dim)
        self.smooth2 = ConvGNAct(dec_dim, dec_dim)
        self.smooth1 = ConvGNAct(dec_dim, dec_dim)

        self.fuse = nn.Sequential(
            ConvGNAct(dec_dim * 4, dec_dim * 2),
            ConvGNAct(dec_dim * 2, dec_dim),
        )

    def forward(self, feats, target_hw):
        f1, f2, f3, f4 = feats[-4:]
        p4 = self.lat4(f4)
        p3 = self.smooth3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False))

        h1, w1 = f1.shape[-2:]
        cat = torch.cat([
            p1,
            F.interpolate(p2, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p3, size=(h1, w1), mode="bilinear", align_corners=False),
            F.interpolate(p4, size=(h1, w1), mode="bilinear", align_corners=False),
        ], dim=1)
        dec = self.fuse(cat)
        h_dec, w_dec = target_hw[0] // 2, target_hw[1] // 2
        if dec.shape[-2:] != (h_dec, w_dec):
            dec = F.interpolate(dec, size=(h_dec, w_dec), mode="bilinear", align_corners=False)
        return dec


class PureResEncoder(nn.Module):
    """Self-contained ResNet-like encoder fallback (zero external weights needed)."""

    def __init__(self, in_ch: int = 3):
        super().__init__()
        self.s1 = nn.Sequential(ConvGNAct(in_ch, 64), ConvGNAct(64, 64))
        self.s2 = nn.Sequential(nn.MaxPool2d(2), ConvGNAct(64, 128), ConvGNAct(128, 128))
        self.s3 = nn.Sequential(nn.MaxPool2d(2), ConvGNAct(128, 256), ConvGNAct(256, 256))
        self.s4 = nn.Sequential(nn.MaxPool2d(2), ConvGNAct(256, 512), ConvGNAct(512, 512))
        self.out_channels = [64, 128, 256, 512]

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return [f1, f2, f3, f4]


class DeSeGNet(nn.Module):
    """
    Unified 2D/2.5D Segmentation Network for DeSeG and Noisy-Label Baselines.
    At inference, auxiliary heads (emb_head, pos_enc, geo_head) are discarded,
    so only encoder + decoder + sem_head run (zero parameter/latency overhead).
    """

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet34",
        pretrained: bool = True,
        dec_dim: int = 96,
        emb_dim: int = 64,
        pos_dim: int = 64,
        pos_weight: float = 0.55,
        pos_mode: str = "fourier",
        num_freqs: int = 6,
        use_geo_head: bool = True,
        use_anat_pos: bool = True,
        in_chans: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_fg = num_classes - 1
        self.backbone_name = backbone
        self.emb_dim = emb_dim
        self.pos_dim = pos_dim
        self.pos_weight = pos_weight
        self.pos_mode = pos_mode if use_anat_pos else "none"
        self.use_geo_head = use_geo_head
        self.use_anat_pos = bool(use_anat_pos and self.pos_mode != "none")
        self.anat_dim = emb_dim + (pos_dim if self.use_anat_pos else 0)
        self.is_3d = False

        resolved_backbone = BACKBONE_ALIASES.get(backbone, backbone)
        if HAS_TIMM and resolved_backbone != "pure_resunet":
            try:
                kwargs = {"features_only": True, "pretrained": pretrained, "in_chans": in_chans}
                if "swin" in resolved_backbone:
                    kwargs["img_size"] = 224
                self.encoder = timm.create_model(resolved_backbone, **kwargs)
                enc_channels = list(self.encoder.feature_info.channels())
                self.is_timm = True
            except Exception as e:
                print(
                    f"[Warn] Failed loading timm backbone {resolved_backbone} "
                    f"(pretrained={pretrained}): {e}. Falling back to pure_resunet."
                )
                self.encoder = PureResEncoder(in_chans)
                enc_channels = self.encoder.out_channels
                self.is_timm = False
        else:
            self.encoder = PureResEncoder(in_chans)
            enc_channels = self.encoder.out_channels
            self.is_timm = False

        self.bottleneck_dim = enc_channels[-1]
        self.decoder = FPNUNetDecoder(enc_channels, dec_dim=dec_dim)

        # Inference branch: semantic segmentation head
        self.sem_head = nn.Sequential(
            ConvGNAct(dec_dim, dec_dim),
            nn.Conv2d(dec_dim, num_classes, kernel_size=1),
        )

        # Auxiliary training-only linear visual projection phi_v -> D=64
        self.emb_head = nn.Conv2d(dec_dim, emb_dim, kernel_size=1, bias=True)

        # Auxiliary training-only positional encoder phi_p -> D=64
        if self.use_anat_pos:
            self.pos_enc = AnatomicalPositionalEncoder(
                num_freqs=num_freqs, out_dim=pos_dim, pos_mode=self.pos_mode
            )
        else:
            self.pos_enc = None

        # Auxiliary training-only continuous Geo-SDF head
        if use_geo_head:
            self.geo_head = nn.Sequential(
                ConvGNAct(dec_dim, dec_dim),
                ConvGNAct(dec_dim, dec_dim // 2),
                nn.Conv2d(dec_dim // 2, self.num_fg, kernel_size=1),
            )
        else:
            self.geo_head = None

    def count_train_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_infer_params(self) -> int:
        mods = [self.encoder, self.decoder, self.sem_head]
        return sum(p.numel() for m in mods for p in m.parameters())

    def _to_nchw(self, f: torch.Tensor, expected_c: int) -> torch.Tensor:
        if f.ndim == 4 and f.shape[1] != expected_c and f.shape[-1] == expected_c:
            return f.permute(0, 3, 1, 2).contiguous()
        return f

    def forward(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        infer_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        feats = self.encoder(x)
        if self.is_timm:
            chans = list(self.encoder.feature_info.channels())
            feats = [self._to_nchw(f, c) for f, c in zip(feats, chans)]

        dec = self.decoder(feats, (H, W))
        logits_low = self.sem_head(dec)
        logits = F.interpolate(logits_low, size=(H, W), mode="bilinear", align_corners=False)
        if infer_only:
            return {"logits": logits}

        emb = F.normalize(self.emb_head(dec), dim=1, eps=1e-6)
        if self.use_anat_pos and self.pos_enc is not None and coords is not None:
            coords_dec = F.interpolate(coords, size=dec.shape[-2:], mode="bilinear", align_corners=False)
            pos_feat = self.pos_enc(coords_dec)
            anat_emb = F.normalize(torch.cat([emb, self.pos_weight * pos_feat], dim=1), dim=1, eps=1e-6)
        else:
            anat_emb = emb

        out = {
            "logits": logits,
            "emb": emb,
            "anat_emb": anat_emb,
            "dec_feat": dec,
            "bottleneck": feats[-1],
        }
        if self.geo_head is not None:
            sdf_low = torch.tanh(self.geo_head(dec))
            out["geo_sdf"] = F.interpolate(sdf_low, size=(H, W), mode="bilinear", align_corners=False)
        return out


class DeSeGNet3D(nn.Module):
    """
    Native 3D U-Net (Cicek et al., MICCAI'16) with 3D Fourier positional encoding
    and spacing-normalized 3D Geo-SDF head for 96x160x160 volumetric patches (Sec. 5.6, Tab. 7).
    """

    def __init__(
        self,
        num_classes: int,
        in_chans: int = 1,
        base_ch: int = 32,
        emb_dim: int = 64,
        pos_dim: int = 64,
        pos_weight: float = 0.55,
        pos_mode: str = "fourier",
        num_freqs: int = 6,
        use_geo_head: bool = True,
        use_anat_pos: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_fg = num_classes - 1
        self.backbone_name = "unet3d"
        self.emb_dim = emb_dim
        self.pos_dim = pos_dim
        self.pos_weight = pos_weight
        self.pos_mode = pos_mode if use_anat_pos else "none"
        self.use_geo_head = use_geo_head
        self.use_anat_pos = bool(use_anat_pos and self.pos_mode != "none")
        self.anat_dim = emb_dim + (pos_dim if self.use_anat_pos else 0)
        self.is_3d = True

        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.bottleneck_dim = c4

        self.enc1 = nn.Sequential(ConvGNAct3D(in_chans, c1), ConvGNAct3D(c1, c1))
        self.enc2 = nn.Sequential(nn.MaxPool3d(2), ConvGNAct3D(c1, c2), ConvGNAct3D(c2, c2))
        self.enc3 = nn.Sequential(nn.MaxPool3d(2), ConvGNAct3D(c2, c3), ConvGNAct3D(c3, c3))
        self.enc4 = nn.Sequential(nn.MaxPool3d(2), ConvGNAct3D(c3, c4), ConvGNAct3D(c4, c4))

        self.dec3 = nn.Sequential(ConvGNAct3D(c4 + c3, c3), ConvGNAct3D(c3, c3))
        self.dec2 = nn.Sequential(ConvGNAct3D(c3 + c2, c2), ConvGNAct3D(c2, c2))
        self.dec1 = nn.Sequential(ConvGNAct3D(c2 + c1, c1), ConvGNAct3D(c1, c1))

        self.sem_head = nn.Conv3d(c1, num_classes, kernel_size=1)
        self.emb_head = nn.Conv3d(c1, emb_dim, kernel_size=1, bias=True)

        if self.use_anat_pos:
            self.pos_enc = AnatomicalPositionalEncoder3D(
                num_freqs=num_freqs, out_dim=pos_dim, pos_mode=self.pos_mode
            )
        else:
            self.pos_enc = None

        if use_geo_head:
            self.geo_head = nn.Sequential(
                ConvGNAct3D(c1, c1),
                nn.Conv3d(c1, self.num_fg, kernel_size=1),
            )
        else:
            self.geo_head = None

    def count_train_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_infer_params(self) -> int:
        mods = [self.enc1, self.enc2, self.enc3, self.enc4, self.dec3, self.dec2, self.dec1, self.sem_head]
        return sum(p.numel() for m in mods for p in m.parameters())

    def forward(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        infer_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        u3 = F.interpolate(e4, size=e3.shape[-3:], mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        logits = self.sem_head(d1)
        if infer_only:
            return {"logits": logits}

        # Downsample aux embedding map by 2x along spatial axes for memory-efficient 3D OT/prototypes
        emb_spatial = tuple(max(1, s // 2) for s in d1.shape[-3:])
        d_sub = F.interpolate(d1, size=emb_spatial, mode="trilinear", align_corners=False)
        emb = F.normalize(self.emb_head(d_sub), dim=1, eps=1e-6)

        if self.use_anat_pos and self.pos_enc is not None and coords is not None:
            coords_sub = F.interpolate(coords, size=emb_spatial, mode="trilinear", align_corners=False)
            pos_feat = self.pos_enc(coords_sub)
            anat_emb = F.normalize(torch.cat([emb, self.pos_weight * pos_feat], dim=1), dim=1, eps=1e-6)
        else:
            anat_emb = emb

        out = {
            "logits": logits,
            "emb": emb,
            "anat_emb": anat_emb,
            "dec_feat": d1,
            "bottleneck": e4,
        }
        if self.geo_head is not None:
            out["geo_sdf"] = torch.tanh(self.geo_head(d1))
        return out
