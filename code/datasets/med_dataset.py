"""
Ultra-Fast GPU-Ready Medical Segmentation Dataset Loader (Synapse, ACDC, REFUGE_MR):
  - Preloads resized slices/ROIs directly into compact RAM tensors
  - Caches Truncated Signed Distance Maps (TSDM) once to disk in compact int8 format
  - Optionally caches GSD-Net structural priors (boundary distance map + SLIC superpixels)
  - Provides batch-level GPU chirality-preserving affine + photometric augmentation
    via F.affine_grid / F.grid_sample (100% synchronized across image, label, TSDM, coords, bdist, slic)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
try:
    import h5py
except ImportError:
    h5py = None
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset


SYNAPSE_CLASS_NAMES = [
    "Background", "Aorta", "Gallbladder", "Kidney(L)", "Kidney(R)",
    "Liver", "Pancreas", "Spleen", "Stomach"
]
ACDC_CLASS_NAMES = ["Background", "RV", "Myo", "LV"]
REFUGE_CLASS_NAMES = ["Background", "Rim", "Cup"]


def normalize_image(img: np.ndarray, dataset_name: str) -> np.ndarray:
    """Normalize CT/MRI slice consistently to [0, 1] float32."""
    img = img.astype(np.float32)
    if dataset_name == "Synapse":
        imin, imax = float(img.min()), float(img.max())
        if imax > 1.5 or imin < -0.5:
            img = np.clip(img, -125.0, 275.0)
            img = (img + 125.0) / 400.0
        else:
            img = np.clip(img, 0.0, 1.0)
    else:
        p1, p99 = np.percentile(img, 1.0), np.percentile(img, 99.0)
        if p99 - p1 > 1e-6:
            img = np.clip((img - p1) / (p99 - p1), 0.0, 1.0)
        else:
            img = np.zeros_like(img, dtype=np.float32)
    return img.astype(np.float32)


def compute_raw_sdt(label: np.ndarray, num_classes: int, clip_val: float = 64.0) -> np.ndarray:
    """Compute raw per-class Euclidean SDT (EDT_in - EDT_out) for on-the-fly d_max,k normalization (App. B Eq. 16)."""
    K = num_classes - 1
    sdt = np.full((K,) + label.shape, -clip_val, dtype=np.float32)
    for c in range(1, num_classes):
        fg = label == c
        if not fg.any():
            continue
        if fg.all():
            sdt[c - 1] = clip_val
            continue
        dist_in = distance_transform_edt(fg)
        dist_out = distance_transform_edt(~fg)
        sdt[c - 1] = np.clip(dist_in - dist_out, -clip_val, clip_val).astype(np.float32)
    return sdt


def compute_tsdm(label: np.ndarray, num_classes: int, d_max: float = 15.0) -> np.ndarray:
    """Compute per-class Truncated Signed Distance Map (TSDM) in [-1, 1] for foreground 1..K."""
    raw = compute_raw_sdt(label, num_classes, clip_val=d_max)
    return np.clip(raw / max(d_max, 1e-5), -1.0, 1.0).astype(np.float32)


def compute_multiclass_bdist(label: np.ndarray, max_ds: float = 10.0) -> np.ndarray:
    """
    Exact multi-class generalization of GSD-Net's get_distance(mask, max_ds=10):
    computes unsigned Euclidean distance from every pixel to the nearest class
    transition boundary, clipped to [1, max_ds].
    """
    H, W = label.shape
    bnd = np.zeros((H, W), dtype=bool)
    bnd[:-1, :] |= (label[:-1, :] != label[1:, :])
    bnd[1:, :] |= (label[:-1, :] != label[1:, :])
    bnd[:, :-1] |= (label[:, :-1] != label[:, 1:])
    bnd[:, 1:] |= (label[:, :-1] != label[:, 1:])
    if not bnd.any():
        return np.full((H, W), max_ds, dtype=np.float32)
    dist = distance_transform_edt(~bnd).astype(np.float32)
    return np.clip(dist, 1.0, max_ds).astype(np.float32)


def make_base_coord_grid(img_size: int) -> np.ndarray:
    """Create canonical anatomical coordinate grid (2, H, W) in [-1, 1]^2."""
    ys = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.stack([grid_x, grid_y], axis=0)


@torch.no_grad()
def gpu_augment_batch(
    batch: Dict[str, torch.Tensor],
    base_coords: torch.Tensor,
    p_affine: float = 0.75,
) -> Dict[str, torch.Tensor]:
    """
    Ultra-fast GPU-vectorized chirality-preserving affine + photometric augmentation.
    NO horizontal flip (preserves anatomical Left/Right chirality such as L/R Kidney!).
    Warps image, label, tsdm, clean_label, bdist, slic, and canonical coordinates identically.
    """
    is_rgb = "image" in batch and batch["image"].shape[1] == 3
    src_img = batch["image"] if is_rgb else batch["gray"]
    label = batch["label"]        # (B, H, W) long
    B, _, H, W = src_img.shape
    device = src_img.device

    coords = base_coords.expand(B, -1, -1, -1).clone()  # (B, 2, H, W)

    # Sample per-sample random affine matrix (rotation +-15 deg, scale 0.9-1.1, shift +-6%)
    do_aff = (torch.rand(B, device=device) < p_affine).float()
    angles = (torch.rand(B, device=device) * 30.0 - 15.0) * (np.pi / 180.0) * do_aff
    scales = 1.0 + (torch.rand(B, device=device) * 0.20 - 0.10) * do_aff
    tx = (torch.rand(B, device=device) * 0.12 - 0.06) * do_aff
    ty = (torch.rand(B, device=device) * 0.12 - 0.06) * do_aff

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros(B, 2, 3, device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)

    img_w = F.grid_sample(src_img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    label_w = F.grid_sample(
        label.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
    ).squeeze(1).long()
    coords_w = F.grid_sample(coords, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Photometric jitter (contrast, brightness, subtle Gaussian noise)
    do_photo = (torch.rand(B, 1, 1, 1, device=device) < 0.55).float()
    alpha = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 0.24 - 0.12) * do_photo
    beta = (torch.rand(B, 1, 1, 1, device=device) * 0.12 - 0.06) * do_photo
    img_w = (img_w * alpha + beta).clamp(0.0, 1.0)

    do_gn = (torch.rand(B, 1, 1, 1, device=device) < 0.35).float()
    sigma = (torch.rand(B, 1, 1, 1, device=device) * 0.02 + 0.005) * do_gn
    img_w = (img_w + torch.randn_like(img_w) * sigma).clamp(0.0, 1.0)

    if is_rgb:
        gray_w = (0.299 * img_w[:, 0:1] + 0.587 * img_w[:, 1:2] + 0.114 * img_w[:, 2:3]).clamp(0.0, 1.0)
        image_out = img_w
    else:
        gray_w = img_w
        image_out = gray_w.expand(-1, 3, -1, -1)

    out = {
        "image": image_out,
        "gray": gray_w,
        "label": label_w,
        "coords": coords_w,
        "idx": batch["idx"],
        "grid": grid,
    }
    if "sdt_raw" in batch:
        out["sdt_raw"] = F.grid_sample(batch["sdt_raw"], grid, mode="bilinear", padding_mode="border", align_corners=False)
    if "tsdm" in batch:
        out["tsdm"] = F.grid_sample(batch["tsdm"], grid, mode="bilinear", padding_mode="border", align_corners=False)
    if "clean_label" in batch:
        out["clean_label"] = F.grid_sample(
            batch["clean_label"].unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        ).squeeze(1).long()
    if "bdist" in batch:
        out["bdist"] = F.grid_sample(
            batch["bdist"].unsqueeze(1).float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(1)
    if "slic" in batch:
        out["slic"] = F.grid_sample(
            batch["slic"].unsqueeze(1).float(), grid, mode="nearest", padding_mode="border", align_corners=False
        ).squeeze(1).long()
    return out


class MedicalNoisySegDataset(Dataset):
    """RAM-cached 2D medical slice dataset with disk-cached int8 TSDM & optional GSD-Net priors."""

    def __init__(
        self,
        dataset_name: str,
        raw_root: str = r"./data/raw",
        noisy_root: str = r"./data/noisy",
        noise_level: str = "high",
        img_size: int = 224,
        compute_sdf: bool = True,
        d_max: float = 15.0,
        return_clean: bool = False,
        compute_gsd_priors: bool = False,
        use_25d: bool = False,
        realization: int = 0,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.noise_level = noise_level
        self.img_size = img_size
        self.compute_sdf = compute_sdf
        self.d_max = d_max
        self.return_clean = return_clean
        self.use_25d = use_25d
        self.num_classes = 9 if dataset_name == "Synapse" else 4

        raw_dir = Path(raw_root) / dataset_name
        list_file = raw_dir / f"lists_{dataset_name}" / "train.txt"
        npz_dir = raw_dir / "train_npz"
        ds_tag = dataset_name if realization == 0 else f"{dataset_name}_r{realization}"
        noisy_dir = Path(noisy_root) / ds_tag / noise_level / "labels"

        self.names = [
            line.strip()
            for line in list_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        N = len(self.names)

        # Build within-volume adjacent slice indices for 2.5D 3-slice context (z-1, z, z+1)
        self._prev_idx = list(range(N))
        self._next_idx = list(range(N))
        vol_groups: Dict[str, List[Tuple[int, int]]] = {}
        for i, nm in enumerate(self.names):
            parts = nm.rsplit("_slice", 1)
            vol_id = parts[0]
            sl_num = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else i
            vol_groups.setdefault(vol_id, []).append((sl_num, i))
        for grp in vol_groups.values():
            grp.sort(key=lambda t: t[0])
            idxs = [t[1] for t in grp]
            for pos, cur_i in enumerate(idxs):
                self._prev_idx[cur_i] = idxs[max(0, pos - 1)]
                self._next_idx[cur_i] = idxs[min(len(idxs) - 1, pos + 1)]

        self.images = np.empty((N, 1, img_size, img_size), dtype=np.float32)
        self.noisy_labels = np.empty((N, img_size, img_size), dtype=np.uint8)
        self.clean_labels = np.empty((N, img_size, img_size), dtype=np.uint8) if return_clean else None

        for i, name in enumerate(self.names):
            d = np.load(npz_dir / f"{name}.npz")
            img = normalize_image(d["image"], dataset_name)
            clean_lab = np.rint(d["label"]).astype(np.uint8)
            noisy_lab = clean_lab if noise_level == "clean" else np.load(noisy_dir / f"{name}.npy").astype(np.uint8)

            if img.shape[0] != img_size or img.shape[1] != img_size:
                img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                noisy_lab = cv2.resize(noisy_lab, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
                if return_clean:
                    clean_lab = cv2.resize(clean_lab, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

            self.images[i, 0] = img
            self.noisy_labels[i] = noisy_lab
            if return_clean and self.clean_labels is not None:
                self.clean_labels[i] = clean_lab

        self.sdt_raw_f16: Optional[np.ndarray] = None
        self.tsdm_int8: Optional[np.ndarray] = None
        if compute_sdf:
            cache_dir = Path(noisy_root) / dataset_name / "_sdt_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"sdt_raw_{noise_level}_{img_size}.npy"
            if cache_file.exists():
                self.sdt_raw_f16 = np.load(cache_file)
            else:
                print(f"  [Cache] Precomputing float16 raw SDT for {dataset_name}/{noise_level} ({N} slices)...", flush=True)
                K = self.num_classes - 1
                arr = np.empty((N, K, img_size, img_size), dtype=np.float16)
                for i in range(N):
                    arr[i] = compute_raw_sdt(self.noisy_labels[i], self.num_classes, clip_val=64.0).astype(np.float16)
                np.save(cache_file, arr)
                self.sdt_raw_f16 = arr

        self.bdist_f32: Optional[np.ndarray] = None
        self.slic_i16: Optional[np.ndarray] = None
        if compute_gsd_priors:
            from skimage.segmentation import slic as sk_slic

            cache_dir = Path(noisy_root) / dataset_name / "_gsd_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            bdist_file = cache_dir / f"bdist_{noise_level}_{img_size}.npy"
            slic_file = cache_dir / f"slic_{img_size}.npy"

            if bdist_file.exists():
                self.bdist_f32 = np.load(bdist_file)
            else:
                print(f"  [Cache] Precomputing GSD-Net bdist for {dataset_name}/{noise_level} ({N} slices)...", flush=True)
                bd = np.empty((N, img_size, img_size), dtype=np.float32)
                for i in range(N):
                    bd[i] = compute_multiclass_bdist(self.noisy_labels[i], max_ds=10.0)
                np.save(bdist_file, bd)
                self.bdist_f32 = bd

            if slic_file.exists():
                self.slic_i16 = np.load(slic_file)
            else:
                print(f"  [Cache] Precomputing GSD-Net SLIC superpixels for {dataset_name} ({N} slices)...", flush=True)
                sl = np.empty((N, img_size, img_size), dtype=np.int16)
                for i in range(N):
                    seg = sk_slic(
                        self.images[i, 0].astype(np.float64),
                        n_segments=512,
                        compactness=10.0,
                        sigma=1.0,
                        channel_axis=None,
                        start_label=0,
                    )
                    sl[i] = seg.astype(np.int16)
                np.save(slic_file, sl)
                self.slic_i16 = sl

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = {
            "gray": torch.from_numpy(self.images[idx]),
            "label": torch.from_numpy(self.noisy_labels[idx].astype(np.int64)),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
        if getattr(self, "use_25d", False):
            prev_i = self._prev_idx[idx]
            next_i = self._next_idx[idx]
            sample["image"] = torch.from_numpy(
                np.concatenate([self.images[prev_i], self.images[idx], self.images[next_i]], axis=0)
            )
        if self.sdt_raw_f16 is not None:
            raw = self.sdt_raw_f16[idx].astype(np.float32)
            sample["sdt_raw"] = torch.from_numpy(raw)
            sample["tsdm"] = torch.from_numpy(np.clip(raw / 15.0, -1.0, 1.0))
        elif self.tsdm_int8 is not None:
            sample["tsdm"] = torch.from_numpy(self.tsdm_int8[idx].astype(np.float32) * (1.0 / 127.0))
        if self.clean_labels is not None:
            sample["clean_label"] = torch.from_numpy(self.clean_labels[idx].astype(np.int64))
        if self.bdist_f32 is not None:
            sample["bdist"] = torch.from_numpy(self.bdist_f32[idx])
        if self.slic_i16 is not None:
            sample["slic"] = torch.from_numpy(self.slic_i16[idx].astype(np.int64))
        return sample


def load_test_volumes(
    dataset_name: str,
    raw_root: str = r"./data/raw",
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Load all 3D test volumes (.npy.h5) for volumetric DSC / HD95 evaluation."""
    raw_dir = Path(raw_root) / dataset_name
    list_file = raw_dir / f"lists_{dataset_name}" / "test_vol.txt"
    h5_dir = raw_dir / "test_vol_h5"
    names = [
        line.strip()
        for line in list_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    volumes = []
    for name in names:
        h5_path = h5_dir / f"{name}.npy.h5"
        if not h5_path.exists():
            h5_path = h5_dir / f"{name}.h5"
        with h5py.File(h5_path, "r") as hf:
            vol_img = hf["image"][:]
            vol_lab = np.rint(hf["label"][:]).astype(np.uint8)
        volumes.append((name, vol_img, vol_lab))
    return volumes


class MultiRaterRealSegDataset(Dataset):
    """
    Real Clinical Multi-Rater Segmentation Dataset (REFUGE-MultiRater, RGB 224x224 ROI).
      - ZERO added label noise: trains on real single-rater labels (1 of 7 ophthalmologists per image)
        or 7-rater Majority Vote consensus ('clean' upper bound).
      - Preserves full 3-channel RGB color in [0, 1] float32 and caches int8 TSDM & optional GSD priors.
    """

    def __init__(
        self,
        raw_root: str = r"./data/raw",
        noise_level: str = "real_single",
        img_size: int = 224,
        compute_sdf: bool = True,
        d_max: float = 15.0,
        return_clean: bool = False,
        compute_gsd_priors: bool = False,
    ):
        super().__init__()
        self.dataset_name = "REFUGE_MR"
        self.noise_level = noise_level
        self.img_size = img_size
        self.num_classes = 3
        self.is_rgb = True

        prep_dir = Path(raw_root) / "REFUGE_MultiRater" / f"prepared_{img_size}"
        data = np.load(prep_dir / "train_roi.npz", allow_pickle=True)
        imgs_u8 = data["images"]  # (N, H, W, 3) uint8 RGB
        self.images = np.transpose(imgs_u8.astype(np.float32) / 255.0, (0, 3, 1, 2)).copy()  # (N, 3, H, W)
        mv_gt = data["mv_gt"].astype(np.uint8)
        if noise_level == "clean":
            self.noisy_labels = mv_gt.copy()
        elif noise_level == "real_single":
            self.noisy_labels = data["single_rater_label"].astype(np.uint8).copy()
        else:
            raise ValueError(f"Unsupported noise_level for REFUGE_MR: {noise_level}")
        self.clean_labels = mv_gt.copy() if return_clean else None
        self.names = [str(x) for x in data["case_ids"]]
        N = len(self.names)

        # Build within-volume adjacent slice indices for 2.5D 3-slice context (z-1, z, z+1)
        self._prev_idx = list(range(N))
        self._next_idx = list(range(N))
        vol_groups: Dict[str, List[Tuple[int, int]]] = {}
        for i, nm in enumerate(self.names):
            parts = nm.rsplit("_slice", 1)
            vol_id = parts[0]
            sl_num = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else i
            vol_groups.setdefault(vol_id, []).append((sl_num, i))
        for grp in vol_groups.values():
            grp.sort(key=lambda t: t[0])
            idxs = [t[1] for t in grp]
            for pos, cur_i in enumerate(idxs):
                self._prev_idx[cur_i] = idxs[max(0, pos - 1)]
                self._next_idx[cur_i] = idxs[min(len(idxs) - 1, pos + 1)]

        self.sdt_raw_f16: Optional[np.ndarray] = None
        self.tsdm_int8: Optional[np.ndarray] = None
        if compute_sdf:
            cache_dir = prep_dir / "_sdt_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"sdt_raw_{noise_level}_{img_size}.npy"
            if cache_file.exists():
                self.sdt_raw_f16 = np.load(cache_file)
            else:
                print(f"  [Cache] Precomputing float16 raw SDT for REFUGE_MR/{noise_level} ({N} images)...", flush=True)
                K = self.num_classes - 1
                arr = np.empty((N, K, img_size, img_size), dtype=np.float16)
                for i in range(N):
                    arr[i] = compute_raw_sdt(self.noisy_labels[i], self.num_classes, clip_val=64.0).astype(np.float16)
                np.save(cache_file, arr)
                self.sdt_raw_f16 = arr

        self.bdist_f32: Optional[np.ndarray] = None
        self.slic_i16: Optional[np.ndarray] = None
        if compute_gsd_priors:
            from skimage.segmentation import slic as sk_slic

            cache_dir = prep_dir / "_gsd_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            bdist_file = cache_dir / f"bdist_{noise_level}_{img_size}.npy"
            slic_file = cache_dir / f"slic_{img_size}.npy"

            if bdist_file.exists():
                self.bdist_f32 = np.load(bdist_file)
            else:
                print(f"  [Cache] Precomputing GSD-Net bdist for REFUGE_MR/{noise_level} ({N} images)...", flush=True)
                bd = np.empty((N, img_size, img_size), dtype=np.float32)
                for i in range(N):
                    bd[i] = compute_multiclass_bdist(self.noisy_labels[i], max_ds=10.0)
                np.save(bdist_file, bd)
                self.bdist_f32 = bd

            if slic_file.exists():
                self.slic_i16 = np.load(slic_file)
            else:
                print(f"  [Cache] Precomputing GSD-Net SLIC superpixels for REFUGE_MR ({N} RGB images)...", flush=True)
                sl = np.empty((N, img_size, img_size), dtype=np.int16)
                for i in range(N):
                    rgb = np.transpose(self.images[i], (1, 2, 0)).astype(np.float64)
                    seg = sk_slic(
                        rgb,
                        n_segments=512,
                        compactness=10.0,
                        sigma=1.0,
                        channel_axis=-1,
                        start_label=0,
                    )
                    sl[i] = seg.astype(np.int16)
                np.save(slic_file, sl)
                self.slic_i16 = sl

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = torch.from_numpy(self.images[idx])
        gray = (0.299 * img[0:1] + 0.587 * img[1:2] + 0.114 * img[2:3]).clamp(0.0, 1.0)
        sample = {
            "image": img,
            "gray": gray,
            "label": torch.from_numpy(self.noisy_labels[idx].astype(np.int64)),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
        if self.sdt_raw_f16 is not None:
            raw = self.sdt_raw_f16[idx].astype(np.float32)
            sample["sdt_raw"] = torch.from_numpy(raw)
            sample["tsdm"] = torch.from_numpy(np.clip(raw / 15.0, -1.0, 1.0))
        elif self.tsdm_int8 is not None:
            sample["tsdm"] = torch.from_numpy(self.tsdm_int8[idx].astype(np.float32) * (1.0 / 127.0))
        if self.clean_labels is not None:
            sample["clean_label"] = torch.from_numpy(self.clean_labels[idx].astype(np.int64))
        if self.bdist_f32 is not None:
            sample["bdist"] = torch.from_numpy(self.bdist_f32[idx])
        if self.slic_i16 is not None:
            sample["slic"] = torch.from_numpy(self.slic_i16[idx].astype(np.int64))
        return sample


def load_refuge_test_set(
    raw_root: str = r"./data/raw",
    img_size: int = 224,
) -> Dict[str, np.ndarray]:
    """Load held-out REFUGE-MultiRater Test-400 images, MV consensus, official GT, and all 7 raters."""
    prep_dir = Path(raw_root) / "REFUGE_MultiRater" / f"prepared_{img_size}"
    data = np.load(prep_dir / "test_roi.npz", allow_pickle=True)
    return {
        "images": np.transpose(data["images"].astype(np.float32) / 255.0, (0, 3, 1, 2)).copy(),  # (N, 3, H, W)
        "mv_gt": data["mv_gt"].astype(np.uint8),
        "official_gt": data["official_gt"].astype(np.uint8),
        "all_raters": data["all_raters"].astype(np.uint8),  # (N, 7, H, W)
        "case_ids": [str(x) for x in data["case_ids"]],
    }


def make_base_coord_grid_3d(patch_size: Tuple[int, int, int]) -> np.ndarray:
    """Create canonical 3D normalized anatomical coordinate grid (3, D, H, W) in [-1, 1]^3."""
    D, H, W = patch_size
    zs = np.linspace(-1.0, 1.0, D, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    return np.stack([gx, gy, gz], axis=0)


class Synapse3DVolDataset(Dataset):
    """
    Native 3D volumetric Synapse-N patch dataset (Sec. 5.6, Tab. 7):
    samples 96x160x160 patches with spacing-normalized physical 3D SDT^obs (mm)
    and canonical 3D normalized coordinates [-1, 1]^3.
    """

    def __init__(
        self,
        raw_root: str = r"./data/raw",
        noisy_root: str = r"./data/noisy",
        noise_level: str = "high",
        patch_size: Tuple[int, int, int] = (96, 160, 160),
        samples_per_vol: int = 8,
        compute_sdf: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.samples_per_vol = samples_per_vol
        self.compute_sdf = compute_sdf
        self.num_classes = 9
        self.coords_3d = make_base_coord_grid_3d(patch_size)

        vol_dir = Path(raw_root) / "Synapse" / "train_vol_h5"
        noisy_dir = Path(noisy_root) / "Synapse_3D" / noise_level
        self.volumes = []
        for h5p in sorted(vol_dir.glob("*.h5")):
            with h5py.File(h5p, "r") as hf:
                img = normalize_image(hf["image"][:], "Synapse")
                clean_lab = np.rint(hf["label"][:]).astype(np.uint8)
                spacing = tuple(float(x) for x in hf.attrs.get("spacing", (3.0, 1.0, 1.0)))
            if noise_level == "clean":
                noisy_lab = clean_lab
            else:
                noisy_lab = np.load(noisy_dir / f"{h5p.stem}.npy").astype(np.uint8)
            self.volumes.append((h5p.stem, img, noisy_lab, clean_lab, spacing))

    def __len__(self) -> int:
        return len(self.volumes) * self.samples_per_vol

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        _, img, noisy, clean, spacing = self.volumes[idx % len(self.volumes)]
        pD, pH, pW = self.patch_size
        D, H, W = img.shape
        # Pad if volume is smaller than patch_size along any axis
        pad_d, pad_h, pad_w = max(0, pD - D), max(0, pH - H), max(0, pW - W)
        if pad_d or pad_h or pad_w:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            noisy = np.pad(noisy, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            clean = np.pad(clean, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            D, H, W = img.shape

        z0 = np.random.randint(0, D - pD + 1)
        y0 = np.random.randint(0, H - pH + 1)
        x0 = np.random.randint(0, W - pW + 1)
        im_p = img[z0:z0 + pD, y0:y0 + pH, x0:x0 + pW]
        lb_p = noisy[z0:z0 + pD, y0:y0 + pH, x0:x0 + pW]
        cl_p = clean[z0:z0 + pD, y0:y0 + pH, x0:x0 + pW]

        sample = {
            "image": torch.from_numpy(im_p[None].astype(np.float32)),
            "gray": torch.from_numpy(im_p[None].astype(np.float32)),
            "label": torch.from_numpy(lb_p.astype(np.int64)),
            "clean_label": torch.from_numpy(cl_p.astype(np.int64)),
            "coords": torch.from_numpy(self.coords_3d.copy()),
            "voxel_vol": torch.tensor(float(spacing[0] * spacing[1] * spacing[2]), dtype=torch.float32),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
        if self.compute_sdf:
            K = self.num_classes - 1
            sdt = np.full((K, pD, pH, pW), -64.0, dtype=np.float32)
            for c in range(1, self.num_classes):
                fg = lb_p == c
                if fg.any() and not fg.all():
                    din = distance_transform_edt(fg, sampling=spacing)
                    dout = distance_transform_edt(~fg, sampling=spacing)
                    sdt[c - 1] = np.clip(din - dout, -64.0, 64.0)
                elif fg.all():
                    sdt[c - 1] = 64.0
            sample["sdt_raw"] = torch.from_numpy(sdt)
        return sample


class LIDCDataset(Dataset):
    """
    Real Clinical Whole-Nodule Omission Dataset (LIDC-IDRI 4-rater lung CT, Sec. 5.6, Tab. 8):
    224x224 lung-windowed ([-1000, 400] HU) axial slices from 810 consensus-positive training scans,
    supervised by 1 fixed random radiologist per scan (noise_level='real_single') or >=2/4 consensus ('clean').
    """

    def __init__(
        self,
        raw_root: str = r"./data/raw",
        noise_level: str = "real_single",
        img_size: int = 224,
        compute_sdf: bool = True,
        return_clean: bool = False,
        compute_gsd_priors: bool = False,
    ):
        super().__init__()
        self.dataset_name = "LIDC"
        self.noise_level = noise_level
        self.img_size = img_size
        self.num_classes = 2

        prep_dir = Path(raw_root) / "LIDC_IDRI" / f"prepared_{img_size}"
        data = np.load(prep_dir / "train_slices.npz", allow_pickle=True)
        self.images = data["images"].astype(np.float32)[:, None, :, :]  # (N, 1, H, W)
        cons_gt = data["consensus_gt"].astype(np.uint8)
        if noise_level == "clean":
            self.noisy_labels = cons_gt.copy()
        elif noise_level == "real_single":
            self.noisy_labels = data["single_rater_label"].astype(np.uint8).copy()
        else:
            raise ValueError(f"Unsupported noise_level for LIDC: {noise_level}")
        self.clean_labels = cons_gt.copy() if return_clean else None
        self.names = [str(x) for x in data["names"]]
        N = len(self.names)

        self.sdt_raw_f16: Optional[np.ndarray] = None
        if compute_sdf:
            cache_dir = prep_dir / "_sdt_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cf = cache_dir / f"sdt_raw_{noise_level}_{img_size}.npy"
            if cf.exists():
                self.sdt_raw_f16 = np.load(cf)
            else:
                arr = np.empty((N, 1, img_size, img_size), dtype=np.float16)
                for i in range(N):
                    arr[i] = compute_raw_sdt(self.noisy_labels[i], 2, clip_val=64.0).astype(np.float16)
                np.save(cf, arr)
                self.sdt_raw_f16 = arr

        self.bdist_f32: Optional[np.ndarray] = None
        self.slic_i16: Optional[np.ndarray] = None
        if compute_gsd_priors:
            from skimage.segmentation import slic as sk_slic
            cache_dir = prep_dir / "_gsd_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            bf, sf = cache_dir / f"bdist_{noise_level}_{img_size}.npy", cache_dir / f"slic_{img_size}.npy"
            self.bdist_f32 = np.load(bf) if bf.exists() else np.stack([compute_multiclass_bdist(self.noisy_labels[i], 10.0) for i in range(N)])
            if not bf.exists():
                np.save(bf, self.bdist_f32)
            if sf.exists():
                self.slic_i16 = np.load(sf)
            else:
                sl = np.stack([sk_slic(self.images[i, 0].astype(np.float64), n_segments=512, compactness=10.0, sigma=1.0, channel_axis=None, start_label=0).astype(np.int16) for i in range(N)])
                np.save(sf, sl)
                self.slic_i16 = sl

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = {
            "gray": torch.from_numpy(self.images[idx]),
            "label": torch.from_numpy(self.noisy_labels[idx].astype(np.int64)),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
        if self.sdt_raw_f16 is not None:
            raw = self.sdt_raw_f16[idx].astype(np.float32)
            sample["sdt_raw"] = torch.from_numpy(raw)
            sample["tsdm"] = torch.from_numpy(np.clip(raw / 15.0, -1.0, 1.0))
        if self.clean_labels is not None:
            sample["clean_label"] = torch.from_numpy(self.clean_labels[idx].astype(np.int64))
        if self.bdist_f32 is not None:
            sample["bdist"] = torch.from_numpy(self.bdist_f32[idx])
        if self.slic_i16 is not None:
            sample["slic"] = torch.from_numpy(self.slic_i16[idx].astype(np.int64))
        return sample


def load_lidc_test_volumes(raw_root: str = r"./data/raw", img_size: int = 224) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Load the 200 held-out consensus-positive LIDC-IDRI 3D CT test scans."""
    test_dir = Path(raw_root) / "LIDC_IDRI" / f"prepared_{img_size}" / "test_vols"
    vols = []
    for npzp in sorted(test_dir.glob("*.npz")):
        d = np.load(npzp)
        vols.append((npzp.stem, d["image"].astype(np.float32), d["label"].astype(np.uint8)))
    return vols
