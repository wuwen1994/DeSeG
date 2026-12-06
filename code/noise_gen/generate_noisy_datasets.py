"""
Reproducible Coupled Semantic-Geometric Noisy Label Generator
for Synapse-N (2D/2.5D/3D CT) and ACDC-N (MRI).

Strictly aligned with the paper (Secs. 3.2-3.3, Eq. 1-2, Table B.1):
  Stage 1 (Object-level channel T_G):
    (1) Mutually exclusive draw per connected component:
        - Directed anatomical swap at rate eta_swap with weights W_cj
        - Size-dependent whole-organ omission to background at rate eta_omit,c
        - Clean retention at 1 - eta_swap - eta_omit,c
    (2) Non-overlapping localized background FP blob insertion onto Z == 0
        at total rate sum_k eps_fp,k (Synapse 0.004/0.008/0.012; ACDC 0.003/0.006/0.010).
  Stage 2 (Contour channel D_partial):
    (3) Independent zero-mean perturbation (scale morph, elastic drift, coarse polygon)
        at probability p_spa in ascending organ-area order where later (larger) deformations
        write only onto background or their own collar, preserving smaller-organ priority.

Guarantees:
  - High and Semantic-Only reuse the exact pre-spatial semantic mask Z (verified with
    0-pixel difference before D_partial).
  - Supports multi-realization seeds (e.g. --realization 0/1/2) and 3D component-level
    volumetric corruption (--mode 3d) for Native 3D U-Net evaluation (Tab. 7).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    gaussian_filter,
    label as cc_label,
    map_coordinates,
)


SYNAPSE_CLASSES = {
    0: "Background",
    1: "Aorta",
    2: "Gallbladder",
    3: "Kidney(L)",
    4: "Kidney(R)",
    5: "Liver",
    6: "Pancreas",
    7: "Spleen",
    8: "Stomach",
}

ACDC_CLASSES = {
    0: "Background",
    1: "RV",
    2: "Myo",
    3: "LV",
}

# Table B.1 directed swap targets W_cj (row-normalized)
SYNAPSE_TRANSITIONS: Dict[int, Dict[int, float]] = {
    1: {3: 0.30, 4: 0.30, 6: 0.40},
    2: {5: 0.50, 6: 0.30, 8: 0.20},
    3: {4: 0.75, 7: 0.25},
    4: {3: 0.75, 5: 0.25},
    5: {2: 0.20, 7: 0.35, 8: 0.45},
    6: {1: 0.25, 2: 0.25, 8: 0.50},
    7: {3: 0.35, 5: 0.45, 8: 0.20},
    8: {5: 0.35, 6: 0.45, 7: 0.20},
}

ACDC_TRANSITIONS: Dict[int, Dict[int, float]] = {
    1: {2: 0.35, 3: 0.65},
    2: {1: 0.30, 3: 0.70},
    3: {1: 0.55, 2: 0.45},
}

# Table B.1 High-tier per-organ whole-organ omission rates eta_omit,c
SYNAPSE_OMIT_HIGH: Dict[int, float] = {
    1: 0.16, 2: 0.26, 3: 0.09, 4: 0.09, 5: 0.03, 6: 0.22, 7: 0.05, 8: 0.06,
}  # mean = 0.120

ACDC_OMIT_HIGH: Dict[int, float] = {
    1: 0.14, 2: 0.20, 3: 0.06,
}  # mean = 0.1333

# Exact Supplementary Tab. S2 & Tab. S4 presets per dataset & noise tier
DATASET_PRESETS = {
    "Synapse": {
        "low":            {"eta_swap": 0.08, "omit_scale": 0.375,     "bg_fp_rate": 0.004, "p_spatial": 0.25, "severity": "low"},
        "mid":            {"eta_swap": 0.16, "omit_scale": 0.7083333, "bg_fp_rate": 0.008, "p_spatial": 0.50, "severity": "mid"},
        "high":           {"eta_swap": 0.24, "omit_scale": 1.000,     "bg_fp_rate": 0.012, "p_spatial": 0.75, "severity": "high"},
        "sem_only":       {"eta_swap": 0.24, "omit_scale": 1.000,     "bg_fp_rate": 0.012, "p_spatial": 0.00, "severity": "none"},
        "spa_only":       {"eta_swap": 0.00, "omit_scale": 0.000,     "bg_fp_rate": 0.000, "p_spatial": 0.85, "severity": "high"},
        "clinical_cal":   {"eta_swap": 0.00, "omit_scale": 0.125,     "bg_fp_rate": 0.001, "p_spatial": 0.20, "severity": "clinical"},
        "rand_swap_high": {"eta_swap": 0.24, "omit_scale": 1.000,     "bg_fp_rate": 0.012, "p_spatial": 0.75, "severity": "high", "uniform_swap": True},
    },
    "ACDC": {
        "low":  {"eta_swap": 0.08, "omit_scale": 0.375,  "bg_fp_rate": 0.003, "p_spatial": 0.25, "severity": "low"},
        "mid":  {"eta_swap": 0.16, "omit_scale": 0.7125, "bg_fp_rate": 0.006, "p_spatial": 0.50, "severity": "mid"},
        "high": {"eta_swap": 0.24, "omit_scale": 1.000,  "bg_fp_rate": 0.010, "p_spatial": 0.75, "severity": "high"},
    },
}

# Supplementary Tab. S2 & Tab. S4 contour perturbation kernels/amplitudes
SPATIAL_PARAMS = {
    "none":     {"kernel": 3,  "elastic_sigma": 6.0, "elastic_amp": 0.0, "poly_eps": 0.0},
    "clinical": {"kernel": 3,  "elastic_sigma": 6.0, "elastic_amp": 1.6, "poly_eps": 0.014},
    "low":      {"kernel": 5,  "elastic_sigma": 6.0, "elastic_amp": 2.4, "poly_eps": 0.022},
    "mid":      {"kernel": 7,  "elastic_sigma": 6.0, "elastic_amp": 4.2, "poly_eps": 0.036},
    "high":     {"kernel": 11, "elastic_sigma": 6.0, "elastic_amp": 6.4, "poly_eps": 0.056},
}


def build_uniform_transitions(num_classes: int) -> Dict[int, Dict[int, float]]:
    """Uniform off-diagonal foreground swap weights W_rand (Main Sec. 5.3, Supp Tab. S4)."""
    K = num_classes - 1
    w = 1.0 / max(K - 1, 1)
    return {c: {j: w for j in range(1, num_classes) if j != c} for c in range(1, num_classes)}

SYNAPSE_COLORS = {
    0: (0, 0, 0), 1: (66, 133, 244), 2: (52, 168, 83), 3: (234, 67, 53),
    4: (0, 188, 212), 5: (171, 71, 188), 6: (251, 188, 5), 7: (100, 181, 246), 8: (255, 112, 67),
}
ACDC_COLORS = {0: (0, 0, 0), 1: (234, 67, 53), 2: (52, 168, 83), 3: (66, 133, 244)}


def build_analytical_transition_matrix(
    num_classes: int,
    transitions: Dict[int, Dict[int, float]],
    eta_swap: float,
    omit_rates: Dict[int, float],
    bg_fp_rate: float,
) -> np.ndarray:
    """Construct exact full (K+1)x(K+1) analytical channel matrix T* (Eq. 2)."""
    K = num_classes - 1
    T = np.zeros((num_classes, num_classes), dtype=np.float64)
    # Row 0: background retention & localized FP rates
    T[0, 0] = 1.0 - bg_fp_rate
    if bg_fp_rate > 0 and K > 0:
        per_fg = bg_fp_rate / K
        T[0, 1:] = per_fg
    # Rows 1..K: foreground retention, directed swaps, whole-organ omission
    for c in range(1, num_classes):
        om = float(omit_rates.get(c, 0.0))
        T[c, 0] = om
        T[c, c] = max(0.0, 1.0 - eta_swap - om)
        for j, w in transitions.get(c, {}).items():
            T[c, j] = eta_swap * w
        T[c] /= T[c].sum()
    return T


def apply_scale_noise_2d(mask: np.ndarray, kernel_size: int, rng: np.random.Generator) -> np.ndarray:
    area = int(mask.sum())
    if area < 15:
        return mask.copy()
    k = min(kernel_size, max(3, int(np.sqrt(area) // 2) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m_u8 = mask.astype(np.uint8)
    out = cv2.dilate(m_u8, kernel, iterations=1) if rng.random() < 0.5 else cv2.erode(m_u8, kernel, iterations=1)
    return out.astype(bool) if out.any() else mask.copy()


def apply_elastic_noise_2d(mask: np.ndarray, sigma: float, amp: float, rng: np.random.Generator) -> np.ndarray:
    if amp <= 0 or not mask.any():
        return mask.copy()
    H, W = mask.shape
    dy = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=sigma)
    dx = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=sigma)
    dy = dy / (np.std(dy) + 1e-6) * (amp * 0.5)
    dx = dx / (np.std(dx) + 1e-6) * (amp * 0.5)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    warped = cv2.remap(
        mask.astype(np.float32), xx + dx, yy + dy,
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    out = warped > 0.5
    return out if out.any() else mask.copy()


def apply_polygon_noise_2d(mask: np.ndarray, poly_eps: float) -> np.ndarray:
    if poly_eps <= 0 or int(mask.sum()) < 25:
        return mask.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask, dtype=np.uint8)
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, poly_eps * peri), True)
        cv2.drawContours(out, [approx], -1, 1, thickness=-1)
    return out.astype(bool) if out.any() else mask.copy()


def insert_bg_fp_blobs_2d(
    sem_mask: np.ndarray,
    num_classes: int,
    bg_fp_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """Step 2 of T_G: insert localized non-overlapping FP blobs strictly onto Z == 0."""
    if bg_fp_rate <= 0.0:
        return sem_mask, 0
    out = sem_mask.copy()
    bg_pixels = int((out == 0).sum())
    target_px = int(round(bg_pixels * bg_fp_rate))
    added = 0
    if target_px < 12 or num_classes <= 1:
        return out, 0
    H, W = out.shape
    max_attempts = max(6, target_px // 25 + 4)
    for _ in range(max_attempts):
        if added >= target_px:
            break
        cls = int(rng.integers(1, num_classes))
        ry = int(rng.integers(3, 9))
        rx = int(rng.integers(3, 9))
        cy = int(rng.integers(ry + 2, max(ry + 3, H - ry - 2)))
        cx = int(rng.integers(rx + 2, max(rx + 3, W - rx - 2)))
        blob = np.zeros((H, W), dtype=np.uint8)
        cv2.ellipse(blob, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, 1, thickness=-1)
        valid = (blob > 0) & (out == 0)
        n_v = int(valid.sum())
        if n_v >= 8:
            out[valid] = cls
            added += n_v
    return out, added


def apply_semantic_channel_2d(
    clean_mask: np.ndarray,
    num_classes: int,
    transitions: Dict[int, Dict[int, float]],
    eta_swap: float,
    omit_rates: Dict[int, float],
    bg_fp_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Tuple[int, int, np.ndarray]], Dict[str, int]]:
    """
    Stage 1 (T_G):
      (1) Per connected component: mutually exclusive swap / omission / retention draw.
      (2) Non-overlapping background FP blob insertion onto Z == 0.
    Returns (pre_spatial_mask Z, surviving_components [(area, assigned_cls, comp_mask)], stats).
    """
    sem = np.zeros_like(clean_mask, dtype=np.uint8)
    surviving: List[Tuple[int, int, np.ndarray]] = []
    stats = {"n_regions": 0, "n_class_swapped": 0, "n_omitted": 0, "n_bg_fp_px": 0}

    for c in range(1, num_classes):
        cls_mask = clean_mask == c
        if not cls_mask.any():
            continue
        labeled, n_cc = cc_label(cls_mask)
        om = float(omit_rates.get(c, 0.0))
        targets = transitions.get(c, {})
        t_keys = list(targets.keys())
        t_probs = np.array([targets[k] for k in t_keys], dtype=np.float64)
        if len(t_probs) > 0:
            t_probs /= t_probs.sum()

        for cc_id in range(1, n_cc + 1):
            comp = labeled == cc_id
            area = int(comp.sum())
            if area < 5:
                continue
            stats["n_regions"] += 1
            u = rng.random()
            if u < om:
                stats["n_omitted"] += 1
                continue
            elif u < om + eta_swap and len(t_keys) > 0:
                new_c = int(rng.choice(t_keys, p=t_probs))
                stats["n_class_swapped"] += 1
            else:
                new_c = c
            sem[comp] = new_c
            surviving.append((area, new_c, comp))

    sem, fp_px = insert_bg_fp_blobs_2d(sem, num_classes, bg_fp_rate, rng)
    stats["n_bg_fp_px"] = fp_px
    return sem, surviving, stats


def apply_contour_channel_2d(
    sem_mask: np.ndarray,
    surviving: List[Tuple[int, int, np.ndarray]],
    p_spatial: float,
    severity: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Stage 2 (D_partial): Deform surviving components in ascending organ-area order
    (smaller organs first; later larger deformations write only onto BG or own collar).
    """
    st = {"n_spatial_scale": 0, "n_spatial_loc": 0, "n_spatial_approx": 0}
    if p_spatial <= 0.0 or severity == "none":
        return sem_mask.copy(), st

    sp = SPATIAL_PARAMS[severity]
    # Preserve pre-inserted background FP blobs (pixels in sem_mask not owned by any surviving organ)
    organ_union = np.zeros_like(sem_mask, dtype=bool)
    for _, _, comp in surviving:
        organ_union |= comp
    out = np.where(~organ_union, sem_mask, 0).astype(np.uint8)
    locked = np.zeros_like(sem_mask, dtype=bool)

    # Ascending organ-area order: smaller organs establish write priority
    for _, new_c, comp in sorted(surviving, key=lambda x: x[0]):
        reg = comp
        if rng.random() < p_spatial:
            op = int(rng.integers(0, 3))
            if op == 0:
                reg = apply_scale_noise_2d(comp, sp["kernel"], rng)
                st["n_spatial_scale"] += 1
            elif op == 1:
                reg = apply_elastic_noise_2d(comp, sp["elastic_sigma"], sp["elastic_amp"], rng)
                st["n_spatial_loc"] += 1
            else:
                reg = apply_polygon_noise_2d(comp, sp["poly_eps"])
                st["n_spatial_approx"] += 1
        # Write only onto unlocked pixels (background or own collar; never overwrite smaller organs)
        writable = reg & (~locked)
        out[writable] = new_c
        locked |= writable

    return out, st


def corrupt_label_slice(
    clean_mask: np.ndarray,
    num_classes: int,
    transitions: Dict[int, Dict[int, float]],
    eta_swap: float,
    omit_rates: Dict[int, float],
    bg_fp_rate: float,
    p_spatial: float,
    severity: str,
    rng_sem: np.random.Generator,
    rng_spa: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Run T_G strictly before D_partial; returns (noisy_mask, pre_spatial_mask Z, stats)."""
    sem, surviving, st_sem = apply_semantic_channel_2d(
        clean_mask, num_classes, transitions, eta_swap, omit_rates, bg_fp_rate, rng_sem
    )
    noisy, st_spa = apply_contour_channel_2d(
        sem, surviving, p_spatial, severity, rng_spa if rng_spa is not None else rng_sem
    )
    st_sem.update(st_spa)
    return noisy, sem, st_sem


def corrupt_label_volume_3d(
    clean_vol: np.ndarray,
    num_classes: int,
    transitions: Dict[int, Dict[int, float]],
    eta_swap: float,
    omit_rates: Dict[int, float],
    bg_fp_rate: float,
    p_spatial: float,
    severity: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Native 3D connected-component coupled noise generator (Sec. 5.6, Tab. 7)."""
    sem = np.zeros_like(clean_vol, dtype=np.uint8)
    surviving: List[Tuple[int, int, np.ndarray]] = []
    stats = {"n_regions": 0, "n_class_swapped": 0, "n_omitted": 0, "n_spatial_3d": 0}

    for c in range(1, num_classes):
        cls_mask = clean_vol == c
        if not cls_mask.any():
            continue
        labeled, n_cc = cc_label(cls_mask)
        om = float(omit_rates.get(c, 0.0))
        targets = transitions.get(c, {})
        t_keys = list(targets.keys())
        t_probs = np.array([targets[k] for k in t_keys], dtype=np.float64)
        if len(t_probs) > 0:
            t_probs /= t_probs.sum()
        for cc_id in range(1, n_cc + 1):
            comp = labeled == cc_id
            vol = int(comp.sum())
            if vol < 20:
                continue
            stats["n_regions"] += 1
            u = rng.random()
            if u < om:
                stats["n_omitted"] += 1
                continue
            elif u < om + eta_swap and len(t_keys) > 0:
                new_c = int(rng.choice(t_keys, p=t_probs))
                stats["n_class_swapped"] += 1
            else:
                new_c = c
            sem[comp] = new_c
            surviving.append((vol, new_c, comp))

    # Step 2: 3D localized background FP spheres onto Z == 0
    if bg_fp_rate > 0 and num_classes > 1:
        D, H, W = sem.shape
        target_vox = int(round(int((sem == 0).sum()) * bg_fp_rate))
        added = 0
        for _ in range(max(4, target_vox // 400 + 4)):
            if added >= target_vox:
                break
            cls = int(rng.integers(1, num_classes))
            r = int(rng.integers(2, 6))
            cz = int(rng.integers(r, max(r + 1, D - r)))
            cy = int(rng.integers(r, max(r + 1, H - r)))
            cx = int(rng.integers(r, max(r + 1, W - r)))
            z0, z1 = max(0, cz - r), min(D, cz + r + 1)
            y0, y1 = max(0, cy - r), min(H, cy + r + 1)
            x0, x1 = max(0, cx - r), min(W, cx + r + 1)
            zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
            sph = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2
            sub = sem[z0:z1, y0:y1, x0:x1]
            valid = sph & (sub == 0)
            sub[valid] = cls
            added += int(valid.sum())

    if p_spatial <= 0.0 or severity == "none":
        return sem, stats

    # Step 3: 3D morphological / elastic perturbation in ascending volume order
    out = sem.copy()
    organ_union = np.zeros_like(sem, dtype=bool)
    for _, _, comp in surviving:
        organ_union |= comp
    out[organ_union] = 0
    locked = np.zeros_like(sem, dtype=bool)
    iters = {"low": 1, "mid": 2, "high": 3}.get(severity, 2)
    for _, new_c, comp in sorted(surviving, key=lambda x: x[0]):
        reg = comp
        if rng.random() < p_spatial:
            reg_tmp = binary_dilation(comp, iterations=iters) if rng.random() < 0.5 else binary_erosion(comp, iterations=iters)
            reg = reg_tmp if reg_tmp.any() else comp
            stats["n_spatial_3d"] += 1
        writable = reg & (~locked)
        out[writable] = new_c
        locked |= writable
    return out, stats


def render_overlay(image: np.ndarray, label: np.ndarray, palette: Dict[int, Tuple[int, int, int]], alpha: float = 0.48) -> np.ndarray:
    img = image.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    rgb = np.stack([img, img, img], axis=-1) * 255.0
    out = rgb.copy()
    for c, col in palette.items():
        if c == 0:
            continue
        m = label == c
        if m.any():
            out[m] = (1.0 - alpha) * rgb[m] + alpha * np.array(col, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _tier_seed(dataset_name: str, level: str, base_seed: int, realization: int = 0) -> int:
    """Deterministic tier seeds matching Fig. 2 / Sec. 5.2-5.3 (High & Semantic-Only share seed)."""
    offset_map = {
        "low": 1009, "mid": 2018, "high": 3027, "sem_only": 3027,
        "spa_only": 5045, "clinical_cal": 6053, "rand_swap_high": 7069,
    }
    ds_offset = 0 if dataset_name == "Synapse" else 50000
    return base_seed + offset_map[level] + ds_offset + realization


def generate_for_dataset(
    dataset_name: str,
    raw_root: Path,
    out_root: Path,
    levels: List[str],
    seed: int = 42,
    realization: int = 0,
):
    if dataset_name == "Synapse":
        classes = SYNAPSE_CLASSES
        transitions = SYNAPSE_TRANSITIONS
        omit_high = SYNAPSE_OMIT_HIGH
        palette = SYNAPSE_COLORS
        npz_dir = raw_root / "Synapse" / "train_npz"
        list_path = raw_root / "Synapse" / "lists_Synapse" / "train.txt"
        rotate_vis = True
    elif dataset_name == "ACDC":
        classes = ACDC_CLASSES
        transitions = ACDC_TRANSITIONS
        omit_high = ACDC_OMIT_HIGH
        palette = ACDC_COLORS
        npz_dir = raw_root / "ACDC" / "train_npz"
        list_path = raw_root / "ACDC" / "lists_ACDC" / "train.txt"
        rotate_vis = False
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    num_classes = len(classes)
    slice_names = [ln.strip() for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ds_tag = dataset_name if realization == 0 else f"{dataset_name}_r{realization}"
    print(f"[{ds_tag}] Loaded {len(slice_names)} clean training slices (seed={seed}, realization={realization}).")

    clean_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    rich_candidates: List[Tuple[int, int, str]] = []
    for name in slice_names:
        d = np.load(npz_dir / f"{name}.npz")
        img = d["image"].astype(np.float32)
        lab = np.rint(d["label"]).astype(np.uint8)
        clean_cache[name] = (img, lab)
        uniq = [c for c in np.unique(lab) if c > 0]
        if len(uniq) >= (5 if dataset_name == "Synapse" else 3):
            rich_candidates.append((len(uniq), int((lab > 0).sum()), name))
    rich_candidates.sort(reverse=True)
    showcase_name = rich_candidates[min(5, len(rich_candidates) - 1)][2] if rich_candidates else slice_names[len(slice_names) // 2]

    all_audit = {}
    showcase_labels = {}
    high_pre_spatial_cache: Dict[str, np.ndarray] = {}

    for level in levels:
        preset = DATASET_PRESETS[dataset_name][level]
        eta_swap = float(preset["eta_swap"])
        omit_rates = {c: round(v * float(preset["omit_scale"]), 6) for c, v in omit_high.items()}
        bg_fp_rate = float(preset["bg_fp_rate"])
        p_sp = float(preset["p_spatial"])
        sev = str(preset["severity"])
        lvl_transitions = build_uniform_transitions(num_classes) if preset.get("uniform_swap") else transitions

        lvl_seed = _tier_seed(dataset_name, level, seed, realization)
        rng_sem = np.random.default_rng(lvl_seed)
        rng_spa = np.random.default_rng(lvl_seed + 77777)

        out_dir = out_root / ds_tag / level
        lab_dir = out_dir / "labels"
        lab_dir.mkdir(parents=True, exist_ok=True)

        conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
        total_stats = {
            "n_regions": 0, "n_class_swapped": 0, "n_omitted": 0, "n_bg_fp_px": 0,
            "n_spatial_scale": 0, "n_spatial_loc": 0, "n_spatial_approx": 0,
        }
        fg_total_px = 0
        fg_corrupted_px = 0
        pre_spatial_diff_px = 0

        for name in slice_names:
            _, clean_lab = clean_cache[name]
            noisy_lab, sem_lab, st = corrupt_label_slice(
                clean_lab, num_classes, lvl_transitions, eta_swap, omit_rates,
                bg_fp_rate, p_sp, sev, rng_sem=rng_sem, rng_spa=rng_spa,
            )
            if level == "high":
                high_pre_spatial_cache[name] = sem_lab.copy()
            elif level == "sem_only" and name in high_pre_spatial_cache:
                diff = int(np.count_nonzero(high_pre_spatial_cache[name] != sem_lab))
                pre_spatial_diff_px += diff
                assert diff == 0, f"High vs Semantic-Only pre-spatial semantic mask diverged on {name}!"

            np.save(lab_dir / f"{name}.npy", noisy_lab)
            for k in total_stats:
                total_stats[k] += st.get(k, 0)

            flat_c = clean_lab.ravel().astype(np.int64)
            flat_n = noisy_lab.ravel().astype(np.int64)
            conf_mat += np.bincount(flat_c * num_classes + flat_n, minlength=num_classes ** 2).reshape(num_classes, num_classes)

            # Sec. 3.3 / 5.1: foreground noise rate measured strictly over clean foreground Omega_+ = {Y* > 0}
            omega_plus = clean_lab > 0
            fg_total_px += int(omega_plus.sum())
            fg_corrupted_px += int(((clean_lab != noisy_lab) & omega_plus).sum())

            if name == showcase_name:
                showcase_labels[level] = noisy_lab.copy()

        row_sums = conf_mat.sum(axis=1, keepdims=True)
        T_emp = np.divide(conf_mat, np.maximum(row_sums, 1), dtype=np.float64)
        T_gt = build_analytical_transition_matrix(num_classes, lvl_transitions, eta_swap, omit_rates, bg_fp_rate)

        per_class_dice = {}
        for c in range(1, num_classes):
            tp = conf_mat[c, c]
            denom = conf_mat[c, :].sum() + conf_mat[:, c].sum()
            per_class_dice[classes[c]] = round(float(2.0 * tp / max(denom, 1)) * 100.0, 2)
        mean_noisy_dice = round(float(np.mean(list(per_class_dice.values()))), 2)

        np.save(out_dir / "T_analytical.npy", T_gt)
        np.save(out_dir / "T_empirical.npy", T_emp)
        np.save(out_dir / "pixel_confusion.npy", conf_mat)

        meta = {
            "dataset": dataset_name,
            "level": level,
            "seed": lvl_seed,
            "realization": realization,
            "preset": {
                "eta_swap": eta_swap,
                "eta_omit_mean": round(float(np.mean(list(omit_rates.values()))), 4),
                "eta_omit_range": [round(min(omit_rates.values()), 4), round(max(omit_rates.values()), 4)],
                "bg_fp_rate": bg_fp_rate,
                "p_spatial": p_sp,
                "severity": sev,
            },
            "execution_order": ["swap_or_omission", "bg_fp_non_overlapping", "contour_deform_small_priority"],
            "num_slices": len(slice_names),
            "region_stats": total_stats,
            "region_swap_rate": round(total_stats["n_class_swapped"] / max(total_stats["n_regions"], 1), 4),
            "region_omit_rate": round(total_stats["n_omitted"] / max(total_stats["n_regions"], 1), 4),
            "fg_pixel_noise_rate": round(fg_corrupted_px / max(fg_total_px, 1), 4),
            "noisy_gt_mean_dice_pct": mean_noisy_dice,
            "noisy_gt_per_class_dice_pct": per_class_dice,
        }
        if level == "sem_only" and high_pre_spatial_cache:
            meta["shared_pre_spatial_seed"] = _tier_seed(dataset_name, "high", seed, realization)
            meta["pre_spatial_semantic_mask_match"] = (pre_spatial_diff_px == 0)
            meta["pre_spatial_pixel_diff"] = pre_spatial_diff_px

        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        all_audit[level] = meta
        print(
            f"  [{level:8s}] regions={total_stats['n_regions']:5d}, "
            f"swap={meta['region_swap_rate']*100:5.1f}%, omit={meta['region_omit_rate']*100:5.1f}%, "
            f"fg_px_noise={meta['fg_pixel_noise_rate']*100:5.1f}%, Noisy-GT DSC={mean_noisy_dice:5.2f}%"
        )

    vis_dir = out_root / ds_tag / "audit_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    img_s, lab_s = clean_cache[showcase_name]
    cols_to_show = ["clean"] + [l for l in ["low", "mid", "high", "sem_only", "spa_only"] if l in showcase_labels]
    fig, axes = plt.subplots(1, len(cols_to_show), figsize=(3.2 * len(cols_to_show), 3.5), dpi=220)
    if len(cols_to_show) == 1:
        axes = [axes]
    titles = {"clean": "Clean GT", "low": "Low Noise", "mid": "Mid Noise", "high": "High Noise", "sem_only": "Semantic Only", "spa_only": "Spatial Only"}
    for ax, key in zip(axes, cols_to_show):
        lbl = lab_s if key == "clean" else showcase_labels[key]
        vis = render_overlay(img_s, lbl, palette)
        if rotate_vis:
            vis = cv2.rotate(vis, cv2.ROTATE_90_CLOCKWISE)
        ax.imshow(vis)
        ax.set_title(titles.get(key, key), fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    fig.savefig(vis_dir / f"{dataset_name.lower()}_noise_showcase.png", bbox_inches="tight")
    plt.close(fig)

    (out_root / ds_tag / "audit_summary.json").write_text(json.dumps(all_audit, indent=2), encoding="utf-8")
    print(f"Saved audit summary & showcase to {out_root / ds_tag}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default=r"./data/raw")
    parser.add_argument("--out_root", type=str, default=r"./data/noisy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--realizations", type=str, default="0", help="Comma-separated realization indices, e.g. 0,1,2")
    parser.add_argument("--mode", type=str, default="2d", choices=["2d", "3d"])
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    reals = [int(x.strip()) for x in args.realizations.split(",") if x.strip()]

    if args.mode == "2d":
        for r in reals:
            syn_lvls = ["low", "mid", "high", "sem_only", "spa_only", "clinical_cal", "rand_swap_high"] if r == 0 else ["high"]
            acdc_lvls = ["low", "mid", "high"] if r == 0 else ["high"]
            generate_for_dataset("Synapse", raw_root, out_root, levels=syn_lvls, seed=args.seed, realization=r)
            generate_for_dataset("ACDC", raw_root, out_root, levels=acdc_lvls, seed=args.seed, realization=r)
    else:
        # 3D connected-organ level corruption on Synapse 3D training volumes (Sec. 5.6)
        import h5py
        vol_dir = raw_root / "Synapse" / "train_vol_h5"
        out_3d = out_root / "Synapse_3D" / "high"
        out_3d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(_tier_seed("Synapse", "high", args.seed, 0))
        T_gt = build_analytical_transition_matrix(9, SYNAPSE_TRANSITIONS, 0.24, SYNAPSE_OMIT_HIGH, 0.012)
        np.save(out_3d / "T_analytical.npy", T_gt)
        for h5p in sorted(vol_dir.glob("*.h5")):
            with h5py.File(h5p, "r") as f:
                clean_vol = np.rint(f["label"][:]).astype(np.uint8)
            noisy_vol, st = corrupt_label_volume_3d(
                clean_vol, 9, SYNAPSE_TRANSITIONS, 0.24, SYNAPSE_OMIT_HIGH, 0.012, 0.75, "high", rng
            )
            np.save(out_3d / f"{h5p.stem}.npy", noisy_vol)
            print(f"  [3D Synapse {h5p.stem}] {st}")


if __name__ == "__main__":
    main()
