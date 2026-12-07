# DeSeG: Decoupling Interior Semantic Confusion from Boundary Perturbation for Noisy-Label Multi-Organ Segmentation

<p align="center">
  <a href="https://wuwen1994.github.io/DeSeG/"><img src="https://img.shields.io/badge/Project%20Page-Live%20Demo-1d4ed8?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/wuwen1994/DeSeG"><img src="https://img.shields.io/badge/Code-PyTorch-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="Code"></a>
  <a href="#pre-built-datasets--checkpoints"><img src="https://img.shields.io/badge/Datasets%20%26%20Checkpoints-Baidu%20Netdisk-2b5b84?style=for-the-badge" alt="Datasets & Checkpoints"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-0f766e?style=for-the-badge" alt="License"></a>
</p>

Repository for **"Decoupling Interior Semantic Confusion from Boundary Perturbation for Noisy-Label Multi-Organ Segmentation"** (*Wen Wu, Xian-Tao Wu, Yunfei Li, Yanzhong Sun, Mingchao Zhang, Kai Zhou, Yuchang Mo*).

> **Project Page:** [https://wuwen1994.github.io/DeSeG/](https://wuwen1994.github.io/DeSeG/)  
> *(Interactive project page featuring segmentation sliders across CT, MRI, and 7-rater fundus images, updated architecture, Geo-SDF loop, quantitative benchmarks including Native 3D and LIDC-IDRI, and limitation diagnostics.)*

---

## Overview

Multi-organ segmentation masks often combine **object-level semantic errors** (directed organ swaps, size-dependent whole-organ omissions, and localized background false positives) with **local contour shifts**.

**DeSeG** (*Decoupled Semantic–Geometric learning*) executes one closed training loop—*core estimation $\to$ full-grid refinement $\to$ SDF feedback*—guided by a single learned signed distance field from an EMA teacher:
1. **Scale-Adaptive SDF Spatial Decoupling**: tracks EMA organ equivalent radii $r_k^{(t)}$ ($m_r=0.99$, $d_{\max,k}=\min(d_0, 0.5\,r_k^{(t)})$) and partitions each slice/volume into predicted interior cores ($m_{\mathrm{core}}$) and uncertain boundary bands ($m_{\mathrm{bnd}}$).
2. **Interior Channel M-Step (APNTE)**: fuses visual features with $L=6$ dyadic chirality-preserving Fourier coordinates ($D=64$ on $\mathbb{S}^{63}$) and estimates the full $(K{+}1){\times}(K{+}1)$ transition matrix $\hat{\mathbf{T}}$ online over unified interior cores $\mathcal{I}_{\mathrm{core}}=\{m_{\mathrm{core}}\ge 0.50,\;\max_c p^{\mathrm{ema}}_{ic}\ge 0.60\}$ with entrywise floor $\epsilon=10^{-4}$ and empty-class/empty-core batch freezing.
3. **Full-Grid Posterior E-Step (CB-OTR)**: minimizes a geometry-modulated surrogate energy across mini-batch pixel grids via 5-step dual-potential one-sided KL-relaxed optimal transport ($\tau_{\mathrm{ot}}=0.25$, $\eta=0.95$) followed by a final row-potential normalization and selective spatial–semantic gating $g_i$.
4. **Closed-Loop Distance Supervision (Geo-SDF)**: feeds refined posteriors back into omission-muted Huber distance regression, occupancy BCE, and bidirectional L1 consistency ($\lambda_{\mathrm{cons}}=0.50$, $\lambda_{\mathrm{geo}}=0.40$; canonical $\lambda_{\mathrm{edge}}=0.00$), adding **zero inference parameters or latency**.

---

## Repository Structure

```text
DeSeG/
├── code/
│   ├── methods/
│   │   ├── deseg.py                       # DeSeG core (Scale-adaptive SDF, APNTE, dual-potential CB-OTR, Geo-SDF, 2D/3D, 11 Tab. 4 controls)
│   │   ├── baselines.py                   # CE+Dice, Forward-T, JCA-LC, Co-Teaching, JoCoR, RMD, SEAMAL, RUE, CLCS, single-rater MRNet
│   │   └── baselines_2026.py              # GSD-Net (MedIA'26, per-class forget schedule + 3D), BSC (TMLR'26), ADS (MIDL'26)
│   ├── models/
│   │   └── backbones.py                   # 2D/2.5D FPN-UNet (ResNet-34, ConvNeXt-Tiny, Swin-Tiny) + Native 3D U-Net + L=6 Fourier encoders
│   ├── datasets/
│   │   ├── med_dataset.py                 # Synapse (2D/2.5D/3D), ACDC, REFUGE-MR, LIDC-IDRI loaders + raw float16 SDT + chirality augs
│   │   ├── prepare_multirater.py          # REFUGE-MultiRater 224x224 ROI builder (independent image-only coarse disc crop on Test-400)
│   │   └── prepare_lidc.py                # LIDC-IDRI 4-rater consensus (>=2/4, >=0.2 3D IoU, 810/200 consensus-positive) & omission auditor
│   ├── noise_gen/
│   │   └── generate_noisy_datasets.py     # 3-stage coupled noise generator (incl. Clinical-Calibrated, Rand-Swap High, 2D/3D, multi-realization)
│   ├── utils/
│   │   └── metrics.py                     # 3D/2.5D/2D DSC & HD95 (NaN mutually empty), Omega_+ ECE, Abs-FPR, full T_MAE, LIDC 3D nodule Rec & FP/scan, Wilcoxon, latency
│   ├── train.py                           # Unified 45-epoch no-clean-validation trainer (pure train time, NV-ES holdout, infer_params, offline Omega_+ cleaning)
│   ├── run_benchmark.py                   # 4-seed ({0,1,2,42}) orchestrator for Main Tabs. 1-7, Fig. 7 (8 sweeps), and Supplementary Tabs. S4-S7
│   └── export_tables.py                   # Multi-seed mean±std + paired Wilcoxon exporter & full Main/Supplementary archive verifier
├── results/
│   ├── all_results_aggregated.json        # Paper-aligned 4-seed tables (Main Tabs. 1-7 & Supp Tabs. S4-S7), 3-realization CIs, Fig. 7 sweeps & Fig. 8 diagnostics
│   ├── synapse_audit_summary.json         # Synapse-N per-organ corruption audit (High & Semantic-Only shared pre-spatial mask verified)
│   ├── acdc_audit_summary.json            # ACDC-N per-organ corruption audit
│   ├── refuge_multirater_audit.json       # REFUGE-MultiRater 7-ophthalmologist clinical disagreement audit
│   └── tsne_cluster_metrics.json          # Cosine silhouette & Davies-Bouldin clustering metrics on held-out Synapse CT
├── docs/                                  # GitHub Pages Project Page (index.html + 200-DPI rendered figures & sliders)
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
conda create -n deseg python=3.10 -y
conda activate deseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Datasets & Benchmark Preparation

1. **Synapse Multi-Atlas Abdominal CT** (MICCAI 2015 BTCV, 18 train / 12 test volumes, 8 organs) — `./data/raw/Synapse/`
2. **ACDC Cardiac MRI** (MICCAI 2017, 60 train / 20 test patients, 40 ED/ES test volumes, RV / Myo / LV) — `./data/raw/ACDC/`
3. **REFUGE-MultiRater Color Fundus** (800 train / 400 test eyes × 7 ophthalmologists) — `./data/raw/REFUGE_MultiRater/`
4. **LIDC-IDRI 4-Rater Lung CT** (810 train / 200 test consensus-positive scans, `>=2/4` consensus with 2–2 ties retained) — `./data/raw/LIDC_IDRI/`

```bash
# 1. Build 2D Synapse-N & ACDC-N coupled, factorized, Clinical-Calibrated & Rand-Swap High benchmarks (plus 3 High realizations)
python code/noise_gen/generate_noisy_datasets.py --raw_root ./data/raw --out_root ./data/noisy --seed 42 --realizations 0,1,2

# 2. Build 3D component-level Synapse-N High for Native 3D U-Net
python code/noise_gen/generate_noisy_datasets.py --raw_root ./data/raw --out_root ./data/noisy --seed 42 --mode 3d

# 3. Prepare REFUGE-MultiRater 224x224 ROIs (independent image-only coarse disc detector on Test-400)
python code/datasets/prepare_multirater.py --raw_extracted ./data/raw/REFUGE_MultiRater/extracted/REFUGE-Multirater --seed 42

# 4. Prepare LIDC-IDRI 4-rater lung CT ([-1000, 400] HU, 224x224 axial slices, 3D test volumes & omission audit)
python code/datasets/prepare_lidc.py --raw_dir ./data/raw/LIDC_IDRI/scans_npz --out_dir ./data/raw/LIDC_IDRI/prepared_224 --seed 42
```

---

## Pre-Built Datasets & Checkpoints

Pre-built benchmark archives and reference checkpoints are available via Baidu Netdisk (auto-generated `_sdt_cache` / `_gsd_cache` directories regenerate automatically on first run):

| Archive | Size | Contents | Baidu Netdisk | Code | SHA-256 (prefix) |
| :--- | ---: | :--- | :---: | :---: | :--- |
| `Synapse-N.zip` | 27.8 MB | `low`, `mid`, `high`, `sem_only`, `spa_only` masks + audit | [Download](https://pan.baidu.com/s/1zhAJV4W6Jp4nSyEX_PA2rw) | `5dcg` | `283191bcf476a54f` |
| `ACDC-N.zip` | 3.7 MB | `low`, `mid`, `high` masks + audit | [Download](https://pan.baidu.com/s/1MbRkyvflbehIvh8C_fciwA) | `4n2q` | `a8013737daa4ce16` |
| `REFUGE-MultiRater_prepared_224.zip` | 136.6 MB | Patient-level 7-rater 224×224 ROIs + audit | [Download](https://pan.baidu.com/s/17GuJIsc5u7q19qLGjuBeKw) | `3ftb` | `38eb9ec4af870c46` |
| `Checkpoints_Synapse_best.zip` | 2.18 GB | Synapse High reference checkpoints | [Download](https://pan.baidu.com/s/1TZ9lMF6I9wMPfbvYAJa1uw) | `w1n4` | `e3ce96d963b112fc` |
| `Checkpoints_ACDC_best.zip` | 1.84 GB | ACDC High reference checkpoints | [Download](https://pan.baidu.com/s/1828XiuZ4tH9ADaNKbq6-nw) | `54xq` | `8c8532ea6c3f11e6` |
| `Checkpoints_REFUGE_MultiRater_best.zip` | 1.10 GB | REFUGE-MultiRater reference checkpoints | [Download](https://pan.baidu.com/s/1Q2J0kloxVpWMFadBIDQvAQ) | `hig2` | `bad8d1fbe082c1dd` |

---

## Training & Evaluation

Canonical **DeSeG** locks eight core parameters identically across all 2D, 2.5D, and 3D benchmarks ($\sigma_b=0.22$, $d_0=15$, $\varepsilon_c=0.05$, $\tau_{\mathrm{ot}}=0.25$, $\eta=0.95$, $\lambda_{\mathrm{pos}}=0.55$, $\lambda_{\mathrm{geo}}=0.40$, $\lambda_{\mathrm{proto}}=0.12$, $\lambda_{\mathrm{edge}}=0.00$) over $E=45$ epochs ($E_w=10$, $E_r=10$, four training seeds `{0, 1, 2, 42}`).

```bash
# Canonical DeSeG on Synapse-N High (ResNet-34 FPN-UNet, lambda_edge=0.00)
python code/train.py --dataset Synapse --noise_level high --method deseg --seed 42 \
  --out_dir ./experiments/Synapse/high/seed42/deseg --audit_cleaning --bench_latency

# Real 7-ophthalmologist REFUGE-MultiRater (identical hyperparameters, active APNTE)
python code/train.py --dataset REFUGE_MR --noise_level real_single --method deseg --batch_size 16 --seed 42 \
  --out_dir ./experiments/REFUGE_MR/seed42/deseg

# Real 4-radiologist LIDC-IDRI lung CT (whole-nodule omission, consensus-positive scans)
python code/train.py --dataset LIDC --noise_level real_single --method deseg --seed 42 \
  --out_dir ./experiments/LIDC/seed42/deseg

# Native 3D U-Net on 3D Synapse-N High (96x160x160 patches, 3D Fourier & physical 3D Geo-SDF)
python code/train.py --dataset Synapse --noise_level high --mode 3d --backbone unet3d --batch_size 2 --method deseg --seed 42 \
  --out_dir ./experiments/Ext3D/seed42/deseg_3d

# Clinical-Calibrated & Rand-Swap High stress tests (Supplementary Tab. S4)
python code/train.py --dataset Synapse --noise_level clinical_cal --method deseg --seed 42 \
  --out_dir ./experiments/StressTests/clinical_cal/seed42/deseg
python code/train.py --dataset Synapse --noise_level rand_swap_high --method deseg --lambda_pos 0.00 --seed 42 \
  --out_dir ./experiments/StressTests/rand_swap_high/seed42/deseg_pos0

# Noisy-validation early stopping (NV-ES, 10% noisy holdout, Supplementary Tab. S5)
python code/train.py --dataset Synapse --noise_level high --method deseg --val_noisy_frac 0.10 --eval_every 5 --seed 42 \
  --out_dir ./experiments/EvalTiming/Synapse_high_nves/seed42/deseg

# Full 4-seed benchmark suites (dry-run supported via --dry_run)
python code/run_benchmark.py --suite all --seeds 0,1,2,42

# Inspect paper-aligned aggregated summary tables offline (no GPU needed)
python code/export_tables.py
```

---

## Headline Results (Final Epoch $E=45$, Four Seeds `{0, 1, 2, 42}`, No Clean Validation)

| Benchmark | Clean / Consensus Ref. | Strongest External Peer | **DeSeG (Default, $\lambda_{\mathrm{edge}}=0$)** | Key Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **Synapse-N High** (47.6% FG noise, CT) | 78.21% / 79.63% | 68.58% (SEAMAL) | **74.68±0.29%** (`HD95 15.12`) | +6.10 DSC ($p=0.0005$); 3-realization mean **74.61±0.34%** (95% CI $[+5.12,+7.20]$); $\mathbf{T}_{\mathrm{MAE}}=0.0158$; NV-ES 74.52% / Peak 74.76% |
| **ACDC-N High** (51.2% FG noise, MRI) | 86.73% / 87.90% | 66.85% (GSD-Net) | **77.14±0.33%** (`HD95 3.58`) | +10.29 DSC ($p<0.0001$); 3-realization mean **77.12±0.34%** (95% CI $[+9.04,+11.70]$); 70.96% Myo; NV-ES 76.96% / Peak 77.26% |
| **Clinical-Calibrated** (7.4% FG noise, Supp S4) | 78.21% / 79.63% | 77.84% (RUE) | **78.32±0.19%** (`HD95 11.02`) | +0.48 DSC ($p=0.021$); $\hat{\mathbf{T}}$ stays near identity ($\mathbf{T}_{\mathrm{MAE}}=0.0042$) |
| **Rand-Swap High** ($W_{\mathrm{rand}}$, Supp S4) | 78.21% / 79.63% | 67.92% (SEAMAL) | **73.42±0.31%** (`HD95 15.84`) | +5.50 DSC ($p=0.0005$, $\mathbf{T}_{\mathrm{MAE}}=0.0174$); $\lambda_{\mathrm{pos}}=0$ ablation still reaches **72.46±0.34%** (+4.54 over SEAMAL) |
| **REFUGE-MultiRater** (7 raters, Fundus) | 92.18% (MV) | 89.28% (MRNet) | **90.18±0.14%** (`HD95 4.52`) | +0.90 over MRNet ($p<0.0001$); 88.94% Cup DSC; `+ Edge` 89.42±0.20%; adaptive $d_{\max,k}$ (+14.12 Cup vs.\ fixed 15 px, Supp S6) |
| **LIDC-IDRI** (4 raters, positive scans) | 82.14% (MV) | 75.64% (MRNet) | **78.86±0.22%** (`HD95 6.14`) | **81.4% Nodule Recall** (+6.2 pp over MRNet) at **0.92 FP/scan**; $\hat T_{10}=0.248$ vs.\ $T^*_{10,\mathrm{nod}}=0.256$; $\lambda_{\mathrm{pos}}=0$: 78.91±0.21% |
| **Native 3D U-Net** (3D Synapse-N High, Supp S7) | 80.84% (3D) | 72.18% (3D SEAMAL) | **77.46±0.24%** (`HD95 11.86`) | +5.28 over 3D SEAMAL ($p=0.0005$); 66.82% Small DSC; $\mathbf{T}_{\mathrm{MAE}}=0.0139$ |

---

## Acknowledgments

This research was supported by the Zhejiang Provincial Natural Science Foundation of China under Grant No. LQN26F020068, the Joint Fund of Zhejiang Provincial Natural Science Foundation of China under Grant No. LGEZ26F030002, the Key Project of Natural Science Research in Universities of Anhui Province under Grant No. 2025AHGXZK30444, and the Science and Technology Program RB2531 from Water Resources of Zhejiang Province.
