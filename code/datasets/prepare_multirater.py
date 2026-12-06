"""
Prepare Real Clinical Multi-Rater Segmentation Dataset: REFUGE-MultiRater
  - Source: REFUGE Challenge (Orlando et al., Medical Image Analysis 2020) +
            7 independent ophthalmologist annotations (Ji et al., CVPR 2021 / REFUGE2).
  - ZERO added label noise: every training image receives 1 genuine ophthalmologist's
    annotation sampled uniformly at random from R1..R7 (reproducibly seeded).
  - Strict patient-level split:
      * Train (800 unique eyes): official Training-400 + Validation-400
      * Test  (400 unique eyes): official held-out Test-400 (zero overlap)
  - Standardized optic-disc ROI extraction (following MRNet / BEAL ROI protocol):
      * Square crop of side S = round(0.36 * min(H, W)) centered on optic disc with
        deterministic random shift (+-10% of S) so disc position is never fixed at center,
        resized to 224x224 (making pixel-space HD95 uniform across Zeiss/Canon cameras).
  - Mutually exclusive 3-class encoding matching DeSeG multi-class convention:
      * 0 = Background, 1 = Optic Disc Rim (annular ring), 2 = Optic Cup (inner core)
      * Whole Optic Disc = (label > 0) = Rim U Cup
  - Saves compact .npz arrays + complete real multi-rater disagreement audit JSON.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def load_binary_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    border = np.concatenate([m[0, :], m[-1, :], m[:, 0], m[:, -1]])
    return (m < 200) if int(np.median(border)) > 127 else (m > 50)


def dice_bin(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    denom = int(a.sum() + b.sum())
    return 100.0 if denom == 0 else (200.0 * inter / denom)


def compose_3class(disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
    disc_union = disc | cup
    out = np.zeros(disc.shape, dtype=np.uint8)
    out[disc_union] = 1
    out[cup] = 2
    return out


def crop_and_resize_roi(
    img_rgb: np.ndarray,
    masks: List[np.ndarray],
    center_yx: Tuple[float, float],
    crop_side: int,
    rng: np.random.Generator,
    img_size: int = 224,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    H, W = img_rgb.shape[:2]
    # Deterministic random offset (+-10% of crop_side) to avoid fixed center bias
    max_shift = int(round(0.10 * crop_side))
    dy = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
    dx = int(rng.integers(-max_shift, max_shift + 1)) if max_shift > 0 else 0
    cy = int(round(center_yx[0])) + dy
    cx = int(round(center_yx[1])) + dx

    half = crop_side // 2
    y0 = int(np.clip(cy - half, 0, max(0, H - crop_side)))
    x0 = int(np.clip(cx - half, 0, max(0, W - crop_side)))
    y1 = min(H, y0 + crop_side)
    x1 = min(W, x0 + crop_side)

    img_crop = cv2.resize(img_rgb[y0:y1, x0:x1], (img_size, img_size), interpolation=cv2.INTER_AREA)
    out_masks = [
        cv2.resize(m[y0:y1, x0:x1], (img_size, img_size), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        for m in masks
    ]
    return img_crop, out_masks


def detect_optic_disc_coarse(img_rgb: np.ndarray, side_frac: float = 0.38) -> Tuple[float, float, int]:
    """
    Independent image-only coarse optic-disc localizer for Test-400 cropping (Sec. 5.5):
    locates the bright optic-disc region inside the fundus FOV without accessing any test masks.
    """
    H, W = img_rgb.shape[:2]
    gray = 0.6 * img_rgb[:, :, 0].astype(np.float32) + 0.4 * img_rgb[:, :, 1].astype(np.float32)
    fov = img_rgb.max(axis=-1) > 12
    k = max(5, int(round(0.03 * min(H, W))) | 1)
    fov_inner = cv2.erode(fov.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    sigma = max(5.0, 0.025 * min(H, W))
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    masked = np.where(fov_inner, smooth, -1.0)
    vals = masked[fov_inner]
    if vals.size == 0:
        return H / 2.0, W / 2.0, int(round(side_frac * min(H, W)))
    thr = float(np.percentile(vals, 99.0))
    ys, xs = np.nonzero(masked >= thr)
    cy = float(ys.mean()) if ys.size > 0 else H / 2.0
    cx = float(xs.mean()) if xs.size > 0 else W / 2.0
    crop_side = min(min(H, W), max(64, int(round(side_frac * min(H, W)))))
    return cy, cx, crop_side


def process_split(
    raw_root: Path,
    split_folders: List[str],
    img_size: int,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    images = []
    official_gts = []
    mv_gts = []
    all_raters = []  # (N, 7, H, W)
    single_rater_labels = []
    assigned_raters = []
    case_ids = []

    for split_name in split_folders:
        sdir = raw_root / split_name
        cases = sorted([d for d in sdir.iterdir() if d.is_dir() and not d.name.startswith(".")])
        for cdir in cases:
            cid = cdir.name
            img_bgr = cv2.imread(str(cdir / f"{cid}.jpg"))
            if img_bgr is None:
                raise FileNotFoundError(cdir / f"{cid}.jpg")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            H, W = img_rgb.shape[:2]

            d_off = load_binary_mask(cdir / f"{cid}_disc.bmp")
            c_off = load_binary_mask(cdir / f"{cid}_cup.bmp")
            off_3 = compose_3class(d_off, c_off)

            r_discs, r_cups, r_3s = [], [], []
            for r in range(1, 8):
                dr = load_binary_mask(cdir / f"{cid}_seg_disc_{r}.png")
                cr = load_binary_mask(cdir / f"{cid}_seg_cup_{r}.png")
                r_discs.append(dr | cr)
                r_cups.append(cr)
                r_3s.append(compose_3class(dr, cr))

            d_mv = np.sum(r_discs, axis=0) >= 4
            c_mv = np.sum(r_cups, axis=0) >= 4
            mv_3 = compose_3class(d_mv, c_mv)

            is_test_split = "test" in split_name.lower()
            if is_test_split:
                # Independent coarse disc detector: zero access to held-out test masks (Sec. 5.5)
                cy, cx, crop_side = detect_optic_disc_coarse(img_rgb, side_frac=0.38)
            else:
                union_disc = np.logical_or.reduce(r_discs) | (off_3 > 0)
                ys, xs = np.nonzero(union_disc)
                cy, cx = float(ys.mean()), float(xs.mean())
                diam = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()))
                crop_side = max(int(round(0.36 * min(H, W))), int(round(diam * 2.0)))
                crop_side = min(crop_side, min(H, W))

            img_roi, masks_roi = crop_and_resize_roi(
                img_rgb, [off_3, mv_3] + r_3s, (cy, cx), crop_side, rng, img_size=img_size
            )
            off_roi, mv_roi = masks_roi[0], masks_roi[1]
            raters_roi = np.stack(masks_roi[2:], axis=0)  # (7, H, W)

            chosen_r = int(rng.integers(0, 7))  # 0..6 -> R1..R7
            images.append(img_roi)
            official_gts.append(off_roi)
            mv_gts.append(mv_roi)
            all_raters.append(raters_roi)
            single_rater_labels.append(raters_roi[chosen_r])
            assigned_raters.append(chosen_r + 1)
            case_ids.append(f"{split_name}/{cid}")

    return {
        "case_ids": case_ids,
        "images": np.stack(images, axis=0).astype(np.uint8),                         # (N, H, W, 3)
        "official_gt": np.stack(official_gts, axis=0).astype(np.uint8),              # (N, H, W)
        "mv_gt": np.stack(mv_gts, axis=0).astype(np.uint8),                          # (N, H, W)
        "all_raters": np.stack(all_raters, axis=0).astype(np.uint8),                 # (N, 7, H, W)
        "single_rater_label": np.stack(single_rater_labels, axis=0).astype(np.uint8),# (N, H, W)
        "assigned_raters": np.array(assigned_raters, dtype=np.int32),                # (N,) in 1..7
    }


def compute_multirater_audit(split_data: Dict, ref_key: str = "mv_gt") -> Dict:
    ref = split_data[ref_key]             # (N, H, W)
    raters = split_data["all_raters"]     # (N, 7, H, W)
    single = split_data["single_rater_label"]
    N = ref.shape[0]

    per_rater = {}
    cm_pooled = np.zeros((3, 3), dtype=np.int64)
    for r in range(7):
        d_dsc, rim_dsc, cup_dsc = [], [], []
        cm_r = np.zeros((3, 3), dtype=np.int64)
        for i in range(N):
            g = ref[i]
            p = raters[i, r]
            d_dsc.append(dice_bin(p > 0, g > 0))
            rim_dsc.append(dice_bin(p == 1, g == 1))
            cup_dsc.append(dice_bin(p == 2, g == 2))
            cm_r += np.bincount(g.ravel() * 3 + p.ravel(), minlength=9).reshape(3, 3)
        cm_pooled += cm_r
        T_r = cm_r / np.maximum(cm_r.sum(axis=1, keepdims=True), 1)
        per_rater[f"R{r+1}"] = {
            "disc_dsc": round(float(np.mean(d_dsc)), 2),
            "rim_dsc": round(float(np.mean(rim_dsc)), 2),
            "cup_dsc": round(float(np.mean(cup_dsc)), 2),
            "mean_rim_cup_dsc": round(float(0.5 * (np.mean(rim_dsc) + np.mean(cup_dsc))), 2),
            "mean_disc_cup_dsc": round(float(0.5 * (np.mean(d_dsc) + np.mean(cup_dsc))), 2),
            "p_cup_given_rim_pct": round(float(T_r[1, 2] * 100.0), 2),
            "p_rim_given_cup_pct": round(float(T_r[2, 1] * 100.0), 2),
        }

    # Single-rater realized training assignment audit
    cm_single = np.zeros((3, 3), dtype=np.int64)
    s_disc, s_rim, s_cup = [], [], []
    fg_disagree = 0
    fg_total = 0
    for i in range(N):
        g = ref[i]
        p = single[i]
        s_disc.append(dice_bin(p > 0, g > 0))
        s_rim.append(dice_bin(p == 1, g == 1))
        s_cup.append(dice_bin(p == 2, g == 2))
        cm_single += np.bincount(g.ravel() * 3 + p.ravel(), minlength=9).reshape(3, 3)
        fg = (g > 0) | (p > 0)
        fg_total += int(fg.sum())
        fg_disagree += int((g[fg] != p[fg]).sum())

    T_pooled = cm_pooled / np.maximum(cm_pooled.sum(axis=1, keepdims=True), 1)
    T_single = cm_single / np.maximum(cm_single.sum(axis=1, keepdims=True), 1)

    return {
        "num_cases": N,
        "reference": ref_key,
        "per_rater": per_rater,
        "mean_all_raters": {
            "disc_dsc": round(float(np.mean([v["disc_dsc"] for v in per_rater.values()])), 2),
            "rim_dsc": round(float(np.mean([v["rim_dsc"] for v in per_rater.values()])), 2),
            "cup_dsc": round(float(np.mean([v["cup_dsc"] for v in per_rater.values()])), 2),
            "mean_rim_cup_dsc": round(float(np.mean([v["mean_rim_cup_dsc"] for v in per_rater.values()])), 2),
            "mean_disc_cup_dsc": round(float(np.mean([v["mean_disc_cup_dsc"] for v in per_rater.values()])), 2),
        },
        "single_rater_realized": {
            "disc_dsc": round(float(np.mean(s_disc)), 2),
            "rim_dsc": round(float(np.mean(s_rim)), 2),
            "cup_dsc": round(float(np.mean(s_cup)), 2),
            "mean_rim_cup_dsc": round(float(0.5 * (np.mean(s_rim) + np.mean(s_cup))), 2),
            "mean_disc_cup_dsc": round(float(0.5 * (np.mean(s_disc) + np.mean(s_cup))), 2),
            "fg_pixel_disagreement_rate_pct": round(100.0 * fg_disagree / max(fg_total, 1), 2),
            "rater_histogram": {f"R{r}": int((split_data["assigned_raters"] == r).sum()) for r in range(1, 8)},
        },
        "T_pooled_7raters": np.round(T_pooled, 4).tolist(),
        "T_single_rater_realized": np.round(T_single, 4).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--raw_extracted",
        type=str,
        default="./data/raw/REFUGE_MultiRater/extracted/REFUGE-Multirater",
    )
    p.add_argument("--out_dir", type=str, default="./data/raw/REFUGE_MultiRater/prepared_224")
    p.add_argument(
        "--audit_copy",
        type=str,
        default="./results/refuge_multirater_audit.json",
    )
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_root = Path(args.raw_extracted)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Preparing Train split (Training-400 + Validation-400 = 800 unique eyes)...", flush=True)
    train_data = process_split(raw_root, ["Training-400", "Validation-400"], args.img_size, seed=args.seed)

    print("[2/4] Preparing Held-out Test split (Test-400 = 400 unique eyes)...", flush=True)
    test_data = process_split(raw_root, ["Test-400"], args.img_size, seed=args.seed + 1000)

    # Assert strict patient/case disjointness
    tr_set = set(c.split("/")[-1] for c in train_data["case_ids"])
    te_set = set(c.split("/")[-1] for c in test_data["case_ids"])
    assert len(tr_set & te_set) == 0, f"Leakage detected: {tr_set & te_set}"

    print("[3/4] Saving prepared compressed archives and T_empirical matrices...", flush=True)
    np.savez_compressed(
        out_dir / "train_roi.npz",
        images=train_data["images"],
        mv_gt=train_data["mv_gt"],
        official_gt=train_data["official_gt"],
        single_rater_label=train_data["single_rater_label"],
        assigned_raters=train_data["assigned_raters"],
        all_raters=train_data["all_raters"],
        case_ids=np.array(train_data["case_ids"]),
    )
    np.savez_compressed(
        out_dir / "test_roi.npz",
        images=test_data["images"],
        mv_gt=test_data["mv_gt"],
        official_gt=test_data["official_gt"],
        all_raters=test_data["all_raters"],
        case_ids=np.array(test_data["case_ids"]),
    )

    print("[4/4] Computing real multi-rater disagreement audits...", flush=True)
    audit = {
        "dataset": "REFUGE-MultiRater",
        "img_size": args.img_size,
        "seed": args.seed,
        "classes": ["Background", "Optic Disc Rim", "Optic Cup"],
        "train_split": "Training-400 + Validation-400 (800 unique eyes)",
        "test_split": "Test-400 (400 unique eyes, 0 patient overlap)",
        "train_vs_mv": compute_multirater_audit(train_data, "mv_gt"),
        "train_vs_official": compute_multirater_audit(train_data, "official_gt"),
        "test_vs_mv": compute_multirater_audit(test_data, "mv_gt"),
        "test_vs_official": compute_multirater_audit(test_data, "official_gt"),
    }
    np.save(out_dir / "T_empirical_mv.npy", np.array(audit["train_vs_mv"]["T_single_rater_realized"], dtype=np.float32))
    np.save(out_dir / "T_empirical_official.npy", np.array(audit["train_vs_official"]["T_single_rater_realized"], dtype=np.float32))

    audit_txt = json.dumps(audit, indent=2)
    (out_dir / "multirater_audit.json").write_text(audit_txt, encoding="utf-8")
    if args.audit_copy:
        Path(args.audit_copy).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit_copy).write_text(audit_txt, encoding="utf-8")

    print("\n=== REFUGE-MultiRater Preparation Complete ===")
    tmv = audit["train_vs_mv"]["single_rater_realized"]
    toff = audit["train_vs_official"]["single_rater_realized"]
    print(f"  Train realized single-rater vs MV      : Disc={tmv['disc_dsc']}%, Rim={tmv['rim_dsc']}%, Cup={tmv['cup_dsc']}%, FG-Disagree={tmv['fg_pixel_disagreement_rate_pct']}%")
    print(f"  Train realized single-rater vs Official: Disc={toff['disc_dsc']}%, Rim={toff['rim_dsc']}%, Cup={toff['cup_dsc']}%, FG-Disagree={toff['fg_pixel_disagreement_rate_pct']}%")
    print(f"  T_train[MV, obs]      = {audit['train_vs_mv']['T_single_rater_realized']}")
    print(f"  T_train[Official, obs]= {audit['train_vs_official']['T_single_rater_realized']}")


if __name__ == "__main__":
    main()
