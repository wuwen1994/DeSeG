"""
LIDC-IDRI 4-Rater Lung Nodule CT Preparation Script (Sec. 5.6, Tab. 8).

Implements the exact protocol in the paper:
  - Patient-level split of 1,010 consensus-positive scans (810 train / 200 test),
    excluding consensus-negative scans.
  - Matches 3D nodule annotations across the 4 radiologists at >= 0.2 3D IoU and
    aggregates via standard >= 2/4 consensus (retaining 2-2 ties as positive).
  - Selects 1 fixed random radiologist per training scan (deterministic seed).
  - Applies lung window [-1000, 400] HU -> [0, 1] and resizes axial slices to 224x224.
  - Audits empirical training single-rater omission:
      (1) nodule-level omission rate (by nodule count, paper: 28.4%),
      (2) pure whole-nodule omitted voxel share T*_{10,nod} (paper: 0.256),
      (3) total consensus-foreground-to-background voxel mismatch including
          boundary shrinkage (paper: 0.354).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import label as cc_label


def lung_window(hu_vol: np.ndarray, lo: float = -1000.0, hi: float = 400.0) -> np.ndarray:
    """Clip CT volume to [-1000, 400] HU and normalize to [0, 1]."""
    return np.clip((hu_vol.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def match_and_build_consensus_3d(
    rater_masks: np.ndarray,
    iou_thresh: float = 0.2,
    min_raters: int = 2,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Match 3D nodules across 4 radiologists (rater_masks: (4, D, H, W) bool/uint8)
    at >= iou_thresh 3D IoU and construct the >= min_raters/4 consensus mask
    (retaining 2-2 ties as positive per standard LIDC screening).
    """
    assert rater_masks.ndim == 4 and rater_masks.shape[0] == 4
    shape_3d = rater_masks.shape[1:]
    # Extract per-rater 3D connected components
    comps: List[Tuple[int, np.ndarray]] = []
    for r in range(4):
        lbl, n_cc = cc_label(rater_masks[r] > 0)
        for cid in range(1, n_cc + 1):
            m = lbl == cid
            if int(m.sum()) >= 4:
                comps.append((r, m))

    # Greedy clustering of components from distinct raters with 3D IoU >= iou_thresh
    clusters: List[Dict[int, np.ndarray]] = []
    for r, m in comps:
        best_idx = -1
        best_iou = 0.0
        for ci, cl in enumerate(clusters):
            if r in cl:
                continue
            union_cl = np.logical_or.reduce(list(cl.values()))
            inter = int((m & union_cl).sum())
            if inter == 0:
                continue
            union = int((m | union_cl).sum())
            iou = inter / max(union, 1)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_idx = ci
        if best_idx >= 0:
            clusters[best_idx][r] = m
        else:
            clusters.append({r: m})

    consensus = np.zeros(shape_3d, dtype=np.uint8)
    nodule_records: List[Dict] = []
    for cl in clusters:
        if len(cl) < min_raters:
            continue
        vote = np.zeros(shape_3d, dtype=np.int32)
        for m in cl.values():
            vote += m.astype(np.int32)
        nod_mask = vote >= min_raters
        if not nod_mask.any():
            continue
        consensus[nod_mask] = 1
        nodule_records.append({
            "present_raters": sorted(cl.keys()),
            "num_raters": len(cl),
            "voxel_count": int(nod_mask.sum()),
            "mask": nod_mask,
        })
    return consensus, nodule_records


def audit_single_rater_omission(
    scans_consensus: List[np.ndarray],
    scans_single: List[np.ndarray],
    scans_nodules: List[List[Dict]],
    chosen_raters: List[int],
) -> Dict[str, float]:
    """
    Compute exact three-way LIDC omission decomposition over the 810 training scans:
      - nodule_omission_rate_pct : omitted consensus nodules / total consensus nodules
      - T_star_10_nod            : voxels of wholly omitted nodules / total consensus fg voxels
      - total_fg_to_bg_mismatch  : all consensus fg voxels labeled BG by single rater / total consensus fg voxels
    """
    total_nods = 0
    omitted_nods = 0
    total_fg_vox = 0
    wholly_omitted_vox = 0
    total_fg_to_bg_vox = 0

    for cons, single, nods, r_idx in zip(scans_consensus, scans_single, scans_nodules, chosen_raters):
        fg = cons > 0
        total_fg_vox += int(fg.sum())
        total_fg_to_bg_vox += int((fg & (single == 0)).sum())
        for nd in nods:
            total_nods += 1
            if r_idx not in nd["present_raters"]:
                omitted_nods += 1
                wholly_omitted_vox += int(nd["voxel_count"])

    return {
        "total_consensus_nodules": total_nods,
        "omitted_consensus_nodules": omitted_nods,
        "nodule_omission_rate_pct": round(100.0 * omitted_nods / max(total_nods, 1), 2),
        "T_star_10_nod": round(wholly_omitted_vox / max(total_fg_vox, 1), 4),
        "total_fg_to_bg_mismatch": round(total_fg_to_bg_vox / max(total_fg_vox, 1), 4),
    }


def prepare_lidc_from_npz(
    raw_dir: Path,
    out_dir: Path,
    img_size: int = 224,
    n_train: int = 810,
    seed: int = 42,
):
    """
    Prepare LIDC-IDRI from per-scan .npz files containing:
      - image: (D, H, W) CT HU volume
      - raters: (4, D, H, W) binary masks for the 4 radiologists
    Filters strictly to consensus-positive scans, splits patient-level 810/200,
    saves 2D axial training slices + 3D test volumes + omission audit JSON.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scan_files = sorted(raw_dir.glob("*.npz"))
    positive_scans = []

    for sp in scan_files:
        d = np.load(sp)
        cons, nods = match_and_build_consensus_3d(d["raters"], iou_thresh=0.2, min_raters=2)
        if not nods:
            continue  # Exclude consensus-negative scans (Sec. 5.6)
        positive_scans.append((sp.stem, lung_window(d["image"]), d["raters"].astype(np.uint8), cons, nods))

    order = rng.permutation(len(positive_scans))
    train_idx = order[:n_train]
    test_idx = order[n_train:]

    train_imgs, train_single, train_cons, train_names = [], [], [], []
    tr_cons_vols, tr_single_vols, tr_nods, tr_raters = [], [], [], []

    for idx in train_idx:
        cid, vol, raters, cons, nods = positive_scans[int(idx)]
        r_idx = int(rng.integers(0, 4))  # 1 fixed random radiologist per training scan
        single_vol = raters[r_idx]
        tr_cons_vols.append(cons)
        tr_single_vols.append(single_vol)
        tr_nods.append(nods)
        tr_raters.append(r_idx)

        # Retain axial slices containing any consensus or single-rater foreground (+ context)
        active_z = np.nonzero((cons.sum(axis=(1, 2)) > 0) | (single_vol.sum(axis=(1, 2)) > 0))[0]
        for z in active_z:
            im = cv2.resize(vol[z], (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            lb_s = cv2.resize(single_vol[z], (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            lb_c = cv2.resize(cons[z], (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            train_imgs.append(im.astype(np.float32))
            train_single.append((lb_s > 0).astype(np.uint8))
            train_cons.append((lb_c > 0).astype(np.uint8))
            train_names.append(f"{cid}_z{int(z):03d}")

    np.savez_compressed(
        out_dir / "train_slices.npz",
        images=np.stack(train_imgs, axis=0) if train_imgs else np.zeros((0, img_size, img_size), dtype=np.float32),
        single_rater_label=np.stack(train_single, axis=0) if train_single else np.zeros((0, img_size, img_size), dtype=np.uint8),
        consensus_gt=np.stack(train_cons, axis=0) if train_cons else np.zeros((0, img_size, img_size), dtype=np.uint8),
        names=np.array(train_names),
    )

    test_dir = out_dir / "test_vols"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_ids = []
    for idx in test_idx:
        cid, vol, _, cons, _ = positive_scans[int(idx)]
        np.savez_compressed(test_dir / f"{cid}.npz", image=vol.astype(np.float16), label=cons.astype(np.uint8))
        test_ids.append(cid)

    audit = audit_single_rater_omission(tr_cons_vols, tr_single_vols, tr_nods, tr_raters)
    audit.update({"num_train_scans": len(train_idx), "num_test_scans": len(test_idx), "seed": seed})
    (out_dir / "lidc_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Prepared LIDC-IDRI in {out_dir}: {audit}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default=r"./data/raw/LIDC_IDRI/scans_npz")
    parser.add_argument("--out_dir", type=str, default=r"./data/raw/LIDC_IDRI/prepared_224")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--n_train", type=int, default=810)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_lidc_from_npz(Path(args.raw_dir), Path(args.out_dir), args.img_size, args.n_train, args.seed)


if __name__ == "__main__":
    main()
