"""
Volumetric & 2D Medical Segmentation Metrics Aligned with the paper (Secs. 5.1-5.6):
  - 3D DSC & HD95 (absent organ penalty 50, mutually empty cases omitted via NaN)
  - Small-organ DSC, Worst-class DSC, Foreground ECE (15 bins strictly over clean Omega_+)
  - Absent-organ False-Positive Rate (Abs-FPR, %, macro-averaged over classes 1..K)
  - Full (K+1)x(K+1) Transition Matrix Error (T_MAE, directed swaps, row-0 off-diag/full, col-0)
  - 2D, 2.5D 3-slice, Native 3D (50%-overlap sliding window), REFUGE-MultiRater,
    and LIDC-IDRI 3D nodule-level Recall & FP/scan (>=0.2 3D IoU) + voxel Recall/Prec
  - Offline fixed-corpus Omega_+ label-cleaning accuracy (Fig. 8c)
  - Two-sided exact paired Wilcoxon signed-rank test & CUDA-sync inference latency benchmark
"""

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from medpy.metric import binary
from scipy.ndimage import label as cc_label
from scipy.stats import wilcoxon

from datasets.med_dataset import (
    ACDC_CLASS_NAMES,
    SYNAPSE_CLASS_NAMES,
    make_base_coord_grid,
    make_base_coord_grid_3d,
    normalize_image,
)

SYNAPSE_SMALL_ORGANS = ["Gallbladder", "Pancreas", "Aorta"]


def compute_volume_metrics(pred_vol: np.ndarray, gt_vol: np.ndarray, num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-class 3D DSC (%) and HD95 (voxels):
      - One-sided empty: DSC = 0.0, HD95 = 50.0 (Sec. 5.1)
      - Mutually empty:  NaN (omitted from aggregation per Sec. 5.1)
    """
    K = num_classes - 1
    dscs = np.full(K, np.nan, dtype=np.float64)
    hd95s = np.full(K, np.nan, dtype=np.float64)
    for idx, c in enumerate(range(1, num_classes)):
        p = pred_vol == c
        g = gt_vol == c
        if p.any() and g.any():
            dscs[idx] = binary.dc(p, g) * 100.0
            union = p | g
            zs = np.flatnonzero(union.any(axis=(1, 2)))
            ys = np.flatnonzero(union.any(axis=(0, 2)))
            xs = np.flatnonzero(union.any(axis=(0, 1)))
            z0, z1 = max(0, int(zs[0]) - 1), min(p.shape[0], int(zs[-1]) + 2)
            y0, y1 = max(0, int(ys[0]) - 1), min(p.shape[1], int(ys[-1]) + 2)
            x0, x1 = max(0, int(xs[0]) - 1), min(p.shape[2], int(xs[-1]) + 2)
            hd95s[idx] = binary.hd95(p[z0:z1, y0:y1, x0:x1], g[z0:z1, y0:y1, x0:x1])
        elif p.any() or g.any():
            dscs[idx] = 0.0
            hd95s[idx] = 50.0
    return dscs, hd95s


def transition_matrix_error(
    T_est: np.ndarray,
    T_gt: np.ndarray,
    directed_edges: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, float]:
    """Full (K+1)x(K+1) entrywise T_MAE plus sub-channel breakdowns (Fig. 8a, Tabs. 4/5/7/8)."""
    diff = np.abs(T_est.astype(np.float64) - T_gt.astype(np.float64))
    out = {
        "T_mae": round(float(diff.mean()), 4),
        "fg_T_mae": round(float(diff[1:, :].mean()), 4),
        "T_frob": round(float(np.linalg.norm(T_est - T_gt, ord="fro")), 4),
        "row0_offdiag_mae": round(float(diff[0, 1:].mean()), 5),
        "row0_full_mae": round(float(diff[0, :].mean()), 5),
        "col0_omission_mae": round(float(diff[1:, 0].mean()), 4),
    }
    if T_est.shape[0] >= 2:
        out["T_hat_10"] = round(float(T_est[1, 0]), 4)
    if directed_edges:
        out["directed_swap_mae"] = round(float(np.mean([diff[c, j] for c, j in directed_edges])), 4)
    else:
        mask = (T_gt > 0)
        np.fill_diagonal(mask, False)
        mask[0, :] = False
        mask[:, 0] = False
        if mask.any():
            out["directed_swap_mae"] = round(float(diff[mask].mean()), 4)
    return out


def _summarize_volumetric_arrays(
    case_names: List[str],
    all_dsc: np.ndarray,
    all_hd95: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    bin_conf: np.ndarray,
    bin_acc: np.ndarray,
    bin_cnt: np.ndarray,
    abs_fpr_sums: np.ndarray,
    abs_fpr_cnts: np.ndarray,
) -> Dict:
    num_classes = len(class_names)
    mean_per_class_dsc = np.nanmean(all_dsc, axis=0)
    std_per_class_dsc = np.nanstd(all_dsc, axis=0)
    mean_per_class_hd = np.nanmean(all_hd95, axis=0)

    per_class = {
        class_names[c]: {
            "dsc": round(float(mean_per_class_dsc[c - 1]), 2),
            "dsc_std": round(float(std_per_class_dsc[c - 1]), 2),
            "hd95": round(float(mean_per_class_hd[c - 1]), 2),
        }
        for c in range(1, num_classes)
    }

    overall_dsc = float(np.nanmean(mean_per_class_dsc))
    overall_hd95 = float(np.nanmean(mean_per_class_hd))
    worst_dsc = float(np.nanmin(mean_per_class_dsc))
    small_dsc = (
        float(np.mean([per_class[k]["dsc"] for k in SYNAPSE_SMALL_ORGANS]))
        if dataset_name == "Synapse"
        else float(per_class["Myo"]["dsc"])
    )

    total_cal = bin_cnt.sum()
    ece = 0.0
    if total_cal > 0:
        valid = bin_cnt > 0
        ece = float(np.sum(np.abs(bin_acc[valid] - bin_conf[valid])) / total_cal)

    valid_abs = abs_fpr_cnts > 0
    abs_fpr_pct = float(np.mean(abs_fpr_sums[valid_abs] / abs_fpr_cnts[valid_abs]) * 100.0) if valid_abs.any() else 0.0

    per_vol_dsc = {nm: round(float(np.nanmean(all_dsc[i])), 4) for i, nm in enumerate(case_names)}
    res = {
        "overall_dsc": round(overall_dsc, 2),
        "overall_hd95": round(overall_hd95, 2),
        "small_organ_dsc": round(small_dsc, 2),
        "worst_class_dsc": round(worst_dsc, 2),
        "fg_ece": round(ece * 100.0, 2),
        "abs_fpr": round(abs_fpr_pct, 2),
        "per_class": per_class,
        "per_volume_dsc": per_vol_dsc,
    }
    if dataset_name == "ACDC":
        # Patient-level aggregation across ED/ES volumes (20 independent patients, Sec. 5.1)
        pat_map: Dict[str, List[float]] = {}
        for nm, val in per_vol_dsc.items():
            pid = nm.split("_")[0]
            pat_map.setdefault(pid, []).append(val)
        res["per_patient_dsc"] = {pid: round(float(np.mean(vs)), 4) for pid, vs in sorted(pat_map.items())}
    return res


@torch.no_grad()
def evaluate_3d_volumes(
    trainer,
    test_volumes: List[Tuple[str, np.ndarray, np.ndarray]],
    dataset_name: str,
    img_size: int = 224,
    device: torch.device = torch.device("cuda"),
    use_ema: bool = True,
    batch_slices: int = 32,
    use_25d: bool = False,
) -> Dict:
    """Slice-by-slice 2D or 2.5D 3-slice inference -> native-resolution 3D volumetric evaluation."""
    trainer.eval()
    class_names = SYNAPSE_CLASS_NAMES if dataset_name == "Synapse" else ACDC_CLASS_NAMES
    num_classes = len(class_names)
    K = num_classes - 1
    base_coords = torch.from_numpy(make_base_coord_grid(img_size)).unsqueeze(0).to(device)

    all_dsc, all_hd95, case_names = [], [], []
    ece_bins = 15
    bin_conf = np.zeros(ece_bins, dtype=np.float64)
    bin_acc = np.zeros(ece_bins, dtype=np.float64)
    bin_cnt = np.zeros(ece_bins, dtype=np.float64)
    abs_fpr_sums = np.zeros(K, dtype=np.float64)
    abs_fpr_cnts = np.zeros(K, dtype=np.float64)

    for case_name, vol_img, vol_gt in test_volumes:
        case_names.append(case_name)
        D_slices, orig_h, orig_w = vol_img.shape
        pred_vol = np.zeros((D_slices, orig_h, orig_w), dtype=np.uint8)

        norm_2d = np.empty((D_slices, img_size, img_size), dtype=np.float32)
        for s in range(D_slices):
            sl = normalize_image(vol_img[s], dataset_name)
            if orig_h != img_size or orig_w != img_size:
                sl = cv2.resize(sl, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            norm_2d[s] = sl

        resized = np.empty((D_slices, 3, img_size, img_size), dtype=np.float32)
        for s in range(D_slices):
            if use_25d:
                resized[s, 0] = norm_2d[max(0, s - 1)]
                resized[s, 1] = norm_2d[s]
                resized[s, 2] = norm_2d[min(D_slices - 1, s + 1)]
            else:
                resized[s, 0] = norm_2d[s]
                resized[s, 1] = norm_2d[s]
                resized[s, 2] = norm_2d[s]

        for start in range(0, D_slices, batch_slices):
            end = min(start + batch_slices, D_slices)
            x = torch.from_numpy(resized[start:end]).to(device, non_blocking=True)
            coords = base_coords.expand(end - start, -1, -1, -1)
            logits = trainer.predict_logits(x, coords=coords, use_ema=use_ema)
            probs = F.softmax(logits, dim=1)
            conf, preds = probs.max(dim=1)
            preds_np = preds.cpu().numpy().astype(np.uint8)
            conf_np = conf.cpu().numpy()

            for i, s_idx in enumerate(range(start, end)):
                pr = preds_np[i]
                if orig_h != img_size or orig_w != img_size:
                    pr = cv2.resize(pr, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                pred_vol[s_idx] = pr

                gt_s = vol_gt[s_idx]
                if orig_h != img_size or orig_w != img_size:
                    gt_s = cv2.resize(gt_s, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

                # Sec. 5.1: Foreground ECE strictly over clean foreground pixels Omega_+ = {Y* > 0}
                omega_plus = gt_s > 0
                if omega_plus.any():
                    cf = conf_np[i][omega_plus]
                    ac = (preds_np[i][omega_plus] == gt_s[omega_plus]).astype(np.float64)
                    b_idx = np.clip((cf * ece_bins).astype(np.int64), 0, ece_bins - 1)
                    np.add.at(bin_conf, b_idx, cf)
                    np.add.at(bin_acc, b_idx, ac)
                    np.add.at(bin_cnt, b_idx, 1.0)

                # Sec. 5.1: Abs-FPR per 2D slice for absent foreground classes k
                n_px = float(preds_np[i].size)
                for c in range(1, num_classes):
                    if not (gt_s == c).any():
                        abs_fpr_sums[c - 1] += float((preds_np[i] == c).sum()) / n_px
                        abs_fpr_cnts[c - 1] += 1.0

        dscs, hd95s = compute_volume_metrics(pred_vol, vol_gt, num_classes)
        all_dsc.append(dscs)
        all_hd95.append(hd95s)

    return _summarize_volumetric_arrays(
        case_names, np.array(all_dsc), np.array(all_hd95),
        class_names, dataset_name, bin_conf, bin_acc, bin_cnt, abs_fpr_sums, abs_fpr_cnts,
    )


@torch.no_grad()
def evaluate_native_3d_volumes(
    trainer,
    test_volumes: List[Tuple[str, np.ndarray, np.ndarray]],
    dataset_name: str = "Synapse",
    patch_size: Tuple[int, int, int] = (96, 160, 160),
    overlap: float = 0.5,
    device: torch.device = torch.device("cuda"),
    use_ema: bool = True,
) -> Dict:
    """50%-overlap sliding-window native 3D U-Net volumetric inference (Sec. 5.6, Tab. 7)."""
    trainer.eval()
    class_names = SYNAPSE_CLASS_NAMES if dataset_name == "Synapse" else ACDC_CLASS_NAMES
    num_classes = len(class_names)
    K = num_classes - 1
    pD, pH, pW = patch_size
    sD = max(1, int(round(pD * (1.0 - overlap))))
    sH = max(1, int(round(pH * (1.0 - overlap))))
    sW = max(1, int(round(pW * (1.0 - overlap))))
    coords_3d = torch.from_numpy(make_base_coord_grid_3d(patch_size)).unsqueeze(0).to(device)

    all_dsc, all_hd95, case_names = [], [], []
    bin_conf = np.zeros(15, dtype=np.float64)
    bin_acc = np.zeros(15, dtype=np.float64)
    bin_cnt = np.zeros(15, dtype=np.float64)
    abs_fpr_sums = np.zeros(K, dtype=np.float64)
    abs_fpr_cnts = np.zeros(K, dtype=np.float64)

    for case_name, vol_img, vol_gt in test_volumes:
        case_names.append(case_name)
        img_n = normalize_image(vol_img, dataset_name)
        D, H, W = img_n.shape
        pad_d, pad_h, pad_w = max(0, pD - D), max(0, pH - H), max(0, pW - W)
        img_p = np.pad(img_n, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
        Dp, Hp, Wp = img_p.shape

        prob_sum = np.zeros((num_classes, Dp, Hp, Wp), dtype=np.float32)
        cnt_map = np.zeros((1, Dp, Hp, Wp), dtype=np.float32)

        def _starts(L, p, st):
            pts = list(range(0, max(1, L - p + 1), st))
            if pts[-1] != L - p:
                pts.append(L - p)
            return pts

        for z0 in _starts(Dp, pD, sD):
            for y0 in _starts(Hp, pH, sH):
                for x0 in _starts(Wp, pW, sW):
                    patch = img_p[z0:z0 + pD, y0:y0 + pH, x0:x0 + pW]
                    xt = torch.from_numpy(patch[None, None]).to(device)
                    logits = trainer.predict_logits(xt, coords=coords_3d, use_ema=use_ema)
                    pr = F.softmax(logits, dim=1)[0].cpu().numpy()
                    prob_sum[:, z0:z0 + pD, y0:y0 + pH, x0:x0 + pW] += pr
                    cnt_map[:, z0:z0 + pD, y0:y0 + pH, x0:x0 + pW] += 1.0

        probs_full = (prob_sum / np.maximum(cnt_map, 1.0))[:, :D, :H, :W]
        pred_vol = probs_full.argmax(axis=0).astype(np.uint8)
        conf_vol = probs_full.max(axis=0)

        omega_plus = vol_gt > 0
        if omega_plus.any():
            cf = conf_vol[omega_plus]
            ac = (pred_vol[omega_plus] == vol_gt[omega_plus]).astype(np.float64)
            b_idx = np.clip((cf * 15).astype(np.int64), 0, 14)
            np.add.at(bin_conf, b_idx, cf)
            np.add.at(bin_acc, b_idx, ac)
            np.add.at(bin_cnt, b_idx, 1.0)

        dscs, hd95s = compute_volume_metrics(pred_vol, vol_gt, num_classes)
        all_dsc.append(dscs)
        all_hd95.append(hd95s)

    return _summarize_volumetric_arrays(
        case_names, np.array(all_dsc), np.array(all_hd95),
        class_names, dataset_name, bin_conf, bin_acc, bin_cnt, abs_fpr_sums, abs_fpr_cnts,
    )


def compute_lidc_nodule_metrics(
    pred_vol: np.ndarray,
    gt_vol: np.ndarray,
    iou_thresh: float = 0.2,
    min_vox: int = 4,
) -> Dict[str, float]:
    """
    3D nodule-level matching at >= iou_thresh 3D IoU (Tab. 8, Sec. 5.6):
    returns matched GT nodules, total GT nodules, and false-positive predicted nodules.
    """
    gt_lbl, n_gt_raw = cc_label(gt_vol > 0)
    pr_lbl, n_pr_raw = cc_label(pred_vol > 0)
    gt_comps = [gt_lbl == i for i in range(1, n_gt_raw + 1) if int((gt_lbl == i).sum()) >= min_vox]
    pr_comps = [pr_lbl == i for i in range(1, n_pr_raw + 1) if int((pr_lbl == i).sum()) >= min_vox]

    matched_gt = set()
    matched_pr = set()
    pairs = []
    for gi, gm in enumerate(gt_comps):
        for pi, pm in enumerate(pr_comps):
            inter = int((gm & pm).sum())
            if inter == 0:
                continue
            iou = inter / max(int((gm | pm).sum()), 1)
            if iou >= iou_thresh:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)
    for _, gi, pi in pairs:
        if gi not in matched_gt and pi not in matched_pr:
            matched_gt.add(gi)
            matched_pr.add(pi)

    return {
        "n_gt": len(gt_comps),
        "n_tp": len(matched_gt),
        "n_fp": len(pr_comps) - len(matched_pr),
    }


@torch.no_grad()
def evaluate_lidc_volumes(
    trainer,
    test_volumes: List[Tuple[str, np.ndarray, np.ndarray]],
    img_size: int = 224,
    device: torch.device = torch.device("cuda"),
    use_ema: bool = True,
    batch_slices: int = 32,
    iou_thresh: float = 0.2,
) -> Dict:
    """Evaluate 200 consensus-positive LIDC-IDRI 3D scans (Tab. 8: voxel DSC/HD95/Rec/Prec + nodule Rec & FP/scan)."""
    trainer.eval()
    base_coords = torch.from_numpy(make_base_coord_grid(img_size)).unsqueeze(0).to(device)

    scan_dsc, scan_hd95, scan_rec, scan_prec = [], [], [], []
    per_scan_dsc = {}
    tot_gt_nods, tot_tp_nods, tot_fp_nods = 0, 0, 0

    for cid, vol_img, vol_gt in test_volumes:
        D, H, W = vol_img.shape
        pred_vol = np.zeros((D, H, W), dtype=np.uint8)
        resized = np.empty((D, 3, img_size, img_size), dtype=np.float32)
        for s in range(D):
            sl = cv2.resize(vol_img[s], (img_size, img_size), interpolation=cv2.INTER_LINEAR) if (H != img_size or W != img_size) else vol_img[s]
            resized[s, 0] = sl
            resized[s, 1] = sl
            resized[s, 2] = sl

        for start in range(0, D, batch_slices):
            end = min(start + batch_slices, D)
            x = torch.from_numpy(resized[start:end]).to(device, non_blocking=True)
            logits = trainer.predict_logits(x, coords=base_coords.expand(end - start, -1, -1, -1), use_ema=use_ema)
            preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
            for i, s_idx in enumerate(range(start, end)):
                pr = cv2.resize(preds[i], (W, H), interpolation=cv2.INTER_NEAREST) if (H != img_size or W != img_size) else preds[i]
                pred_vol[s_idx] = pr

        p_bin = pred_vol > 0
        g_bin = vol_gt > 0
        tp = int((p_bin & g_bin).sum())
        fp = int((p_bin & (~g_bin)).sum())
        fn = int(((~p_bin) & g_bin).sum())
        dsc_arr, hd_arr = compute_volume_metrics(pred_vol, vol_gt, num_classes=2)
        scan_dsc.append(float(dsc_arr[0]))
        scan_hd95.append(float(hd_arr[0]))
        scan_rec.append(100.0 * tp / max(tp + fn, 1))
        scan_prec.append(100.0 * tp / max(tp + fp, 1))
        per_scan_dsc[cid] = round(float(dsc_arr[0]), 4)

        nod = compute_lidc_nodule_metrics(pred_vol, vol_gt, iou_thresh=iou_thresh)
        tot_gt_nods += nod["n_gt"]
        tot_tp_nods += nod["n_tp"]
        tot_fp_nods += nod["n_fp"]

    n_scans = max(len(test_volumes), 1)
    return {
        "overall_dsc": round(float(np.nanmean(scan_dsc)), 2),
        "overall_hd95": round(float(np.nanmean(scan_hd95)), 2),
        "voxel_recall": round(float(np.nanmean(scan_rec)), 2),
        "voxel_precision": round(float(np.nanmean(scan_prec)), 2),
        "nodule_recall": round(100.0 * tot_tp_nods / max(tot_gt_nods, 1), 1),
        "fp_per_scan": round(float(tot_fp_nods) / n_scans, 2),
        "per_volume_dsc": per_scan_dsc,
    }


def _binary_2d_dsc_hd95(p: np.ndarray, g: np.ndarray) -> Tuple[float, float]:
    if p.any() and g.any():
        dsc = float(binary.dc(p, g) * 100.0)
        union = p | g
        ys = np.flatnonzero(union.any(axis=1))
        xs = np.flatnonzero(union.any(axis=0))
        y0, y1 = max(0, int(ys[0]) - 1), min(p.shape[0], int(ys[-1]) + 2)
        x0, x1 = max(0, int(xs[0]) - 1), min(p.shape[1], int(xs[-1]) + 2)
        hd = float(binary.hd95(p[y0:y1, x0:x1], g[y0:y1, x0:x1]))
        return dsc, hd
    if (not p.any()) and (not g.any()):
        return np.nan, np.nan
    return 0.0, 50.0


def _summarize_refuge_target(preds: np.ndarray, confs: np.ndarray, gt: np.ndarray, case_ids: Optional[List[str]] = None) -> Dict:
    N = preds.shape[0]
    rim_dsc, rim_hd = np.full(N, np.nan), np.full(N, np.nan)
    cup_dsc, cup_hd = np.full(N, np.nan), np.full(N, np.nan)
    disc_dsc, disc_hd = np.full(N, np.nan), np.full(N, np.nan)

    bin_conf = np.zeros(15, dtype=np.float64)
    bin_acc = np.zeros(15, dtype=np.float64)
    bin_cnt = np.zeros(15, dtype=np.float64)

    for i in range(N):
        pr, gr = preds[i], gt[i]
        rim_dsc[i], rim_hd[i] = _binary_2d_dsc_hd95(pr == 1, gr == 1)
        cup_dsc[i], cup_hd[i] = _binary_2d_dsc_hd95(pr == 2, gr == 2)
        disc_dsc[i], disc_hd[i] = _binary_2d_dsc_hd95(pr > 0, gr > 0)

        # Clean foreground ECE over Omega_+ = {Y* > 0}
        omega_plus = gr > 0
        if omega_plus.any():
            cf = confs[i][omega_plus]
            ac = (pr[omega_plus] == gr[omega_plus]).astype(np.float64)
            b_idx = np.clip((cf * 15).astype(np.int64), 0, 14)
            np.add.at(bin_conf, b_idx, cf)
            np.add.at(bin_acc, b_idx, ac)
            np.add.at(bin_cnt, b_idx, 1.0)

    total_cal = bin_cnt.sum()
    ece = float(np.sum(np.abs(bin_acc[bin_cnt > 0] - bin_conf[bin_cnt > 0])) / total_cal) if total_cal > 0 else 0.0
    m_rim, m_cup, m_disc = float(np.nanmean(rim_dsc)), float(np.nanmean(cup_dsc)), float(np.nanmean(disc_dsc))
    h_rim, h_cup, h_disc = float(np.nanmean(rim_hd)), float(np.nanmean(cup_hd)), float(np.nanmean(disc_hd))

    per_eye = {}
    if case_ids is not None:
        for i, cid in enumerate(case_ids):
            per_eye[cid] = round(float(np.nanmean([rim_dsc[i], cup_dsc[i]])), 4)

    return {
        "overall_dsc": round(0.5 * (m_rim + m_cup), 2),
        "overall_hd95": round(0.5 * (h_rim + h_cup), 2),
        "refuge_mean_dsc": round(0.5 * (m_disc + m_cup), 2),
        "refuge_hd95": round(0.5 * (h_disc + h_cup), 2),
        "small_organ_dsc": round(m_cup, 2),
        "worst_class_dsc": round(min(m_rim, m_cup), 2),
        "fg_ece": round(ece * 100.0, 2),
        "per_class": {
            "Rim": {"dsc": round(m_rim, 2), "dsc_std": round(float(np.nanstd(rim_dsc)), 2), "hd95": round(h_rim, 2)},
            "Cup": {"dsc": round(m_cup, 2), "dsc_std": round(float(np.nanstd(cup_dsc)), 2), "hd95": round(h_cup, 2)},
            "Disc": {"dsc": round(m_disc, 2), "dsc_std": round(float(np.nanstd(disc_dsc)), 2), "hd95": round(h_disc, 2)},
        },
        "per_eye_dsc": per_eye,
    }


@torch.no_grad()
def evaluate_2d_multirater(
    trainer,
    test_data: Dict[str, np.ndarray],
    img_size: int = 224,
    device: torch.device = torch.device("cuda"),
    use_ema: bool = True,
    batch_size: int = 32,
) -> Dict:
    """Evaluate REFUGE-MultiRater Test-400 against 7-rater MV, Official GT, and Mean-Rater agreement."""
    trainer.eval()
    imgs = test_data["images"]
    N = imgs.shape[0]
    base_coords = torch.from_numpy(make_base_coord_grid(img_size)).unsqueeze(0).to(device)
    preds_all = np.empty((N, img_size, img_size), dtype=np.uint8)
    confs_all = np.empty((N, img_size, img_size), dtype=np.float32)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = torch.from_numpy(imgs[start:end]).to(device, non_blocking=True)
        logits = trainer.predict_logits(x, coords=base_coords.expand(end - start, -1, -1, -1), use_ema=use_ema)
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        preds_all[start:end] = pred.cpu().numpy().astype(np.uint8)
        confs_all[start:end] = conf.cpu().numpy().astype(np.float32)

    cids = test_data.get("case_ids", None)
    res = _summarize_refuge_target(preds_all, confs_all, test_data["mv_gt"], case_ids=cids)
    res["vs_official_gt"] = _summarize_refuge_target(preds_all, confs_all, test_data["official_gt"], case_ids=cids)

    all_raters = test_data["all_raters"]
    r_disc, r_rim, r_cup = [], [], []
    for r in range(all_raters.shape[1]):
        gt_r = all_raters[:, r]
        for arr_out, pred_b, gt_b in [
            (r_disc, preds_all > 0, gt_r > 0),
            (r_rim, preds_all == 1, gt_r == 1),
            (r_cup, preds_all == 2, gt_r == 2),
        ]:
            inter = (pred_b & gt_b).sum(axis=(1, 2))
            den = pred_b.sum(axis=(1, 2)) + gt_b.sum(axis=(1, 2))
            valid = den > 0
            arr_out.append(float(np.mean(200.0 * inter[valid] / den[valid])) if valid.any() else np.nan)

    res["mean_rater"] = {
        "disc_dsc": round(float(np.nanmean(r_disc)), 2),
        "rim_dsc": round(float(np.nanmean(r_rim)), 2),
        "cup_dsc": round(float(np.nanmean(r_cup)), 2),
        "mean_rim_cup_dsc": round(float(0.5 * (np.nanmean(r_rim) + np.nanmean(r_cup))), 2),
        "mean_disc_cup_dsc": round(float(0.5 * (np.nanmean(r_disc) + np.nanmean(r_cup))), 2),
    }
    return res


@torch.no_grad()
def evaluate_offline_corpus_cleaning(
    trainer,
    loader,
    epoch: int,
    base_coords: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """
    Fig. 8c offline label-cleaning diagnostic over fixed unaugmented clean foreground Omega_+ = {Y* > 0}:
    evaluates raw noisy masks and CB-OTR refined targets y_hat on the exact same pixels.
    """
    trainer.eval()
    tot_fg = 0
    raw_ok = 0
    cbotr_ok = 0
    for batch in loader:
        if "clean_label" not in batch:
            continue
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if "image" not in b:
            b["image"] = b["gray"].expand(-1, 3, -1, -1)
        b["coords"] = base_coords.expand(b["image"].shape[0], -1, -1, -1)
        y_hat = trainer.infer_refurbished_targets(b, epoch=epoch).argmax(dim=1)
        clean = b["clean_label"]
        noisy = b["label"]
        omega_plus = clean > 0
        tot_fg += int(omega_plus.sum().item())
        raw_ok += int(((noisy == clean) & omega_plus).sum().item())
        cbotr_ok += int(((y_hat == clean) & omega_plus).sum().item())
    return {
        "raw_fg_acc_pct": round(100.0 * raw_ok / max(tot_fg, 1), 2),
        "cbotr_fg_acc_pct": round(100.0 * cbotr_ok / max(tot_fg, 1), 2),
    }


def paired_wilcoxon_test(scores_a: List[float], scores_b: List[float]) -> Dict[str, float]:
    """Two-sided exact paired Wilcoxon signed-rank test + positive diff count + 95% CI."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = a - b
    n_pos = int((diffs > 0).sum())
    n_tot = int(diffs.size)
    res = wilcoxon(diffs, alternative="two-sided", method="exact" if n_tot <= 25 else "auto")
    mean_d = float(diffs.mean())
    se_d = float(diffs.std(ddof=1) / np.sqrt(max(n_tot, 1))) if n_tot > 1 else 0.0
    return {
        "mean_diff": round(mean_d, 2),
        "ci95_lo": round(mean_d - 1.96 * se_d, 2),
        "ci95_hi": round(mean_d + 1.96 * se_d, 2),
        "n_pos": n_pos,
        "n_total": n_tot,
        "p_value": float(res.pvalue),
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: torch.nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    device: torch.device = torch.device("cuda"),
    n_warmup: int = 50,
    n_iters: int = 200,
) -> float:
    """Tab. 5 protocol: single-slice inference ms (batch 1, 50 warm-up + 200 CUDA-synchronized runs)."""
    model.eval()
    x = torch.randn(input_shape, device=device)
    for _ in range(n_warmup):
        _ = model(x, infer_only=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model(x, infer_only=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round(1000.0 * (time.perf_counter() - t0) / n_iters, 2)
