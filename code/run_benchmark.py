"""
Full Benchmark Orchestrator Aligned with the paper (Tabs. 1-7, Fig. 7) & Supplementary Material (Tabs. S4-S7).

Suites:
  - main_synapse      : Tab. 1 (Synapse-N clean, low, mid, high; 12 methods + 2 clean refs) x 4 seeds {0,1,2,42}
  - main_acdc         : Tab. 2 (ACDC-N clean, low, mid, high; 12 methods + 2 clean refs) x 4 seeds
  - factorized        : Tab. 3 (Synapse-N sem_only, spa_only, high; 12 methods) x 4 seeds
  - stress_tests      : Supp Tab. S4 (Clinical-Calibrated & Rand-Swap High incl. lambda_pos=0) x 4 seeds
  - eval_timing       : Supp Tab. S5 (12 methods NV-ES 10% noisy holdout + Peak on Synapse/ACDC High) x 4 seeds
  - ablation          : Tab. 4 (7 progressive rows + 11 mechanism-specificity controls) x 4 seeds
  - sensitivity       : Fig. 7 (all 8 sweeps across Synapse-N High & ACDC-N High) x 4 seeds
  - backbones         : Tab. 5 (symmetric 10-method matrix + clean across 4 backbones) x 4 seeds
  - real_multirater   : Tab. 6 & Supp Tab. S6 (REFUGE-MultiRater 13 methods + 4 clinical ablations) x 4 seeds
  - multi_realization : Sec. 5.2 (Synapse-N & ACDC-N High x 3 independent realizations x 4 seeds)
  - ext_3d            : Supp Tab. S7 (Native 3D U-Net on 3D Synapse-N High) x 4 seeds
  - lidc              : Tab. 7 (LIDC-IDRI 4-rater lung CT incl. BSC, MRNet, w/o APNTE, lambda_pos=0) x 4 seeds
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


CODE_ROOT = Path(__file__).resolve().parent
TRAIN_PY = CODE_ROOT / "train.py"

METHODS_MAIN = [
    ("baseline", []),
    ("forward_t", []),
    ("jca_lc", []),
    ("coteaching", []),
    ("jocor", []),
    ("rmd", []),
    ("seamal", []),
    ("rue", []),
    ("clcs", []),
    ("gsdnet", []),
    ("bsc", []),
    ("deseg", ["--method", "deseg", "--lambda_edge", "0.00"]),
]


def run_job(args, dataset: str, noise_level: str, tag: str, extra_flags: List[str], seed: int, sub_dir: str):
    out_dir = Path(args.exp_root) / sub_dir / f"seed{seed}" / tag
    if (out_dir / "summary.json").exists() and not args.overwrite:
        print(f"[SKIP] {out_dir}")
        return
    method_flag = [] if "--method" in extra_flags else ["--method", tag]
    cmd = [
        sys.executable, str(TRAIN_PY),
        "--dataset", dataset,
        "--noise_level", noise_level,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--warmup_epochs", str(args.warmup_epochs),
        "--raw_root", args.raw_root,
        "--noisy_root", args.noisy_root,
        "--out_dir", str(out_dir),
    ] + method_flag + extra_flags
    print("RUN:", " ".join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)


def run_suite(args, suite: str, seeds: List[int]):
    if suite == "main_synapse":
        for s in seeds:
            run_job(args, "Synapse", "clean", "clean_ce", ["--method", "clean"], s, "Synapse/clean")
            run_job(args, "Synapse", "clean", "clean_deseg", ["--method", "deseg", "--lambda_edge", "0.00"], s, "Synapse/clean")
            for lvl in ["low", "mid", "high"]:
                for tag, flg in METHODS_MAIN:
                    run_job(args, "Synapse", lvl, tag, flg, s, f"Synapse/{lvl}")

    elif suite == "main_acdc":
        for s in seeds:
            run_job(args, "ACDC", "clean", "clean_ce", ["--method", "clean"], s, "ACDC/clean")
            run_job(args, "ACDC", "clean", "clean_deseg", ["--method", "deseg", "--lambda_edge", "0.00"], s, "ACDC/clean")
            for lvl in ["low", "mid", "high"]:
                for tag, flg in METHODS_MAIN:
                    run_job(args, "ACDC", lvl, tag, flg, s, f"ACDC/{lvl}")

    elif suite == "factorized":
        for s in seeds:
            for lvl in ["sem_only", "spa_only", "high"]:
                for tag, flg in METHODS_MAIN:
                    run_job(args, "Synapse", lvl, tag, flg, s, f"Factorized/{lvl}")

    elif suite == "stress_tests":
        clin_jobs = [
            ("baseline", []), ("jca_lc", []), ("seamal", []), ("rue", []),
            ("clcs", []), ("gsdnet", []), ("deseg", ["--method", "deseg", "--lambda_edge", "0.00"]),
        ]
        rand_jobs = [
            ("baseline", []), ("jca_lc", []), ("seamal", []), ("clcs", []), ("gsdnet", []),
            ("deseg_pos0", ["--method", "deseg", "--lambda_pos", "0.00", "--lambda_edge", "0.00"]),
            ("deseg", ["--method", "deseg", "--lambda_pos", "0.55", "--lambda_edge", "0.00"]),
        ]
        for s in seeds:
            for tag, flg in clin_jobs:
                run_job(args, "Synapse", "clinical_cal", tag, flg, s, "StressTests/clinical_cal")
            for tag, flg in rand_jobs:
                run_job(args, "Synapse", "rand_swap_high", tag, flg, s, "StressTests/rand_swap_high")

    elif suite == "eval_timing":
        for ds in ["Synapse", "ACDC"]:
            for s in seeds:
                for tag, flg in METHODS_MAIN:
                    run_job(
                        args, ds, "high", tag,
                        flg + ["--val_noisy_frac", "0.10", "--eval_every", "5"],
                        s, f"EvalTiming/{ds}_high_nves",
                    )

    elif suite == "ablation":
        abl_jobs = [
            # 7 progressive component rows (Tab. 4 top block)
            ("p0_baseline", ["--method", "baseline"]),
            ("p1_ema_only", ["--method", "deseg", "--no_geosdf", "--no_apnte", "--no_anat_pos", "--no_cbotr", "--no_proto_con"]),
            ("p2_ema_geosdf", ["--method", "deseg", "--no_apnte", "--no_anat_pos", "--no_cbotr", "--no_proto_con"]),
            ("p3_plus_apnte_nopos", ["--method", "deseg", "--no_anat_pos", "--no_cbotr", "--no_proto_con"]),
            ("p4_plus_chiral_pos", ["--method", "deseg", "--no_cbotr", "--no_proto_con"]),
            ("p5_plus_cbotr_nocon", ["--method", "deseg", "--no_proto_con"]),
            ("p6_full", ["--method", "deseg", "--lambda_edge", "0.00"]),
            # 11 mechanism-specificity controls (Tab. 4 bottom block)
            ("c0_wo_apnte_T_eq_I", ["--method", "deseg", "--no_apnte"]),
            ("c1_global_apnte", ["--method", "deseg", "--core_mode", "global"]),
            ("c2_obs_mask_dist", ["--method", "deseg", "--core_mode", "obs_dist"]),
            ("c3_conf_only_matched", ["--method", "deseg", "--core_mode", "conf_matched"]),
            ("c4_entropy_proxy", ["--method", "deseg", "--core_mode", "entropy", "--no_geosdf"]),
            ("c5_per_pixel_softmax", ["--method", "deseg", "--ot_mode", "softmax", "--ot_tau", "0.00"]),
            ("c6_balanced_sinkhorn", ["--method", "deseg", "--ot_mode", "balanced", "--ot_tau", "1.00"]),
            ("c7_no_selective_gate", ["--method", "deseg", "--no_selective_gate"]),
            ("c8_fixed_dmax15", ["--method", "deseg", "--fixed_dmax"]),
            ("c9_raw_xy_coords", ["--method", "deseg", "--pos_mode", "raw"]),
            ("c10_deseg_plus_edge", ["--method", "deseg", "--lambda_edge", "0.02", "--use_edge_loss"]),
        ]
        for s in seeds:
            for tag, flg in abl_jobs:
                run_job(args, "Synapse", "high", tag, flg, s, "Ablation")

    elif suite == "sensitivity":
        sweeps = (
            [(f"tau_ot_{v}", ["--method", "deseg", "--ot_tau", v, "--ot_mode", "softmax" if v == "0.00" else "relaxed"])
             for v in ["0.00", "0.05", "0.10", "0.25", "0.50", "0.75"]]
            + [(f"eta_{v}", ["--method", "deseg", "--ot_prior_power", v]) for v in ["0.80", "0.88", "0.92", "0.95", "1.00"]]
            + [(f"sigma_b_{v}", ["--method", "deseg", "--bnd_sigma", v]) for v in ["0.10", "0.16", "0.22", "0.28", "0.36"]]
            + [(f"lambda_pos_{v}", ["--method", "deseg", "--lambda_pos", v]) for v in ["0.10", "0.30", "0.55", "0.70", "0.95"]]
            + [(f"Ew_{v}", ["--method", "deseg", "--warmup_epochs", v]) for v in ["5", "8", "10", "15", "20"]]
            + [(f"lambda_geo_{v}", ["--method", "deseg", "--lambda_geo", v]) for v in ["0.15", "0.28", "0.40", "0.52", "0.70"]]
            + [(f"lambda_proto_{v}", ["--method", "deseg", "--lambda_proto", v]) for v in ["0.00", "0.08", "0.12", "0.16", "0.25"]]
            + [(f"lambda_edge_{v}", ["--method", "deseg", "--lambda_edge", v] + (["--use_edge_loss"] if float(v) > 0 else []))
               for v in ["0.00", "0.01", "0.02", "0.05", "0.10"]]
        )
        for ds in ["Synapse", "ACDC"]:
            for s in seeds:
                for tag, flg in sweeps:
                    run_job(args, ds, "high", tag, flg, s, f"Sensitivity/{ds}")

    elif suite == "backbones":
        sym_methods = ["clean", "baseline", "forward_t", "jca_lc", "rmd", "seamal", "rue", "clcs", "gsdnet", "bsc", "deseg"]
        bb_specs = [
            ("ConvNeXt", "convnext_tiny", "2d", "32", sym_methods),
            ("ResNet34", "resnet34", "2d", "32", sym_methods),
            ("SwinTiny", "swin_tiny", "2d", "24", sym_methods),
            ("ResNet34_25D", "resnet34_25d", "2.5d", "32", sym_methods),
        ]
        m_map = {k: v for k, v in METHODS_MAIN}
        m_map["clean"] = ["--method", "clean"]
        for s in seeds:
            for bb_tag, bb_name, mode, bs, mlist in bb_specs:
                for m in mlist:
                    lvl = "clean" if m == "clean" else "high"
                    flg = m_map[m] + ["--backbone", bb_name, "--mode", mode, "--batch_size", bs, "--bench_latency"]
                    run_job(args, "Synapse", lvl, m, flg, s, f"Backbones/{bb_tag}")

    elif suite == "real_multirater":
        ref_jobs = [
            ("clean_mv", "clean", ["--method", "clean"]),
            ("baseline", "real_single", ["--method", "baseline"]),
            ("forward_t", "real_single", ["--method", "forward_t"]),
            ("jca_lc", "real_single", ["--method", "jca_lc"]),
            ("coteaching", "real_single", ["--method", "coteaching"]),
            ("jocor", "real_single", ["--method", "jocor"]),
            ("rmd", "real_single", ["--method", "rmd"]),
            ("seamal", "real_single", ["--method", "seamal"]),
            ("rue", "real_single", ["--method", "rue"]),
            ("clcs", "real_single", ["--method", "clcs"]),
            ("gsdnet", "real_single", ["--method", "gsdnet"]),
            ("bsc", "real_single", ["--method", "bsc"]),
            ("mrnet", "real_single", ["--method", "mrnet"]),
            ("deseg_fixed_dmax15", "real_single", ["--method", "deseg", "--fixed_dmax"]),
            ("deseg_edge", "real_single", ["--method", "deseg", "--lambda_edge", "0.02", "--use_edge_loss"]),
            ("deseg_no_apnte_no_con", "real_single", ["--method", "deseg", "--no_apnte", "--no_proto_con"]),
            ("deseg_no_apnte_con", "real_single", ["--method", "deseg", "--no_apnte"]),
            ("deseg", "real_single", ["--method", "deseg", "--lambda_edge", "0.00"]),
        ]
        for s in seeds:
            for tag, lvl, flg in ref_jobs:
                run_job(args, "REFUGE_MR", lvl, tag, flg + ["--batch_size", "16"], s, "REFUGE_MR")

    elif suite == "multi_realization":
        for ds in ["Synapse", "ACDC"]:
            for r in [0, 1, 2]:
                for s in seeds:
                    for tag, flg in [("seamal", []), ("gsdnet", []), ("deseg", ["--method", "deseg", "--lambda_edge", "0.00"])]:
                        run_job(args, ds, "high", tag, flg + ["--realization", str(r)], s, f"MultiRealization/{ds}_r{r}")

    elif suite == "ext_3d":
        jobs_3d = [
            ("clean_3d", "clean", ["--method", "clean"]),
            ("baseline_3d", "high", ["--method", "baseline"]),
            ("jca_lc_3d", "high", ["--method", "jca_lc"]),
            ("seamal_3d", "high", ["--method", "seamal"]),
            ("gsdnet_3d", "high", ["--method", "gsdnet"]),
            ("deseg_3d", "high", ["--method", "deseg", "--lambda_edge", "0.00"]),
        ]
        for s in seeds:
            for tag, lvl, flg in jobs_3d:
                run_job(args, "Synapse", lvl, tag, flg + ["--mode", "3d", "--backbone", "unet3d", "--batch_size", "2"], s, "Ext3D")

    elif suite == "lidc":
        lidc_jobs = [
            ("consensus_mv", "clean", ["--method", "clean"]),
            ("baseline", "real_single", ["--method", "baseline"]),
            ("jca_lc", "real_single", ["--method", "jca_lc"]),
            ("seamal", "real_single", ["--method", "seamal"]),
            ("clcs", "real_single", ["--method", "clcs"]),
            ("gsdnet", "real_single", ["--method", "gsdnet"]),
            ("bsc", "real_single", ["--method", "bsc"]),
            ("mrnet", "real_single", ["--method", "mrnet"]),
            ("deseg_no_apnte_con", "real_single", ["--method", "deseg", "--no_apnte"]),
            ("deseg_pos0", "real_single", ["--method", "deseg", "--lambda_pos", "0.00"]),
            ("deseg", "real_single", ["--method", "deseg", "--lambda_edge", "0.00"]),
        ]
        for s in seeds:
            for tag, lvl, flg in lidc_jobs:
                run_job(args, "LIDC", lvl, tag, flg, s, "LIDC")
    else:
        raise ValueError(f"Unknown suite: {suite}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=[
            "all", "main_synapse", "main_acdc", "factorized", "stress_tests", "eval_timing",
            "ablation", "sensitivity", "backbones", "real_multirater", "multi_realization", "ext_3d", "lidc",
        ],
    )
    p.add_argument("--seeds", type=str, default="0,1,2,42", help="Four training seeds matching the paper (Sec. 5.1)")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--raw_root", type=str, default=r"./data/raw")
    p.add_argument("--noisy_root", type=str, default=r"./data/noisy")
    p.add_argument("--exp_root", type=str, default=r"./experiments")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    suites = (
        ["main_synapse", "main_acdc", "factorized", "stress_tests", "eval_timing", "ablation",
         "sensitivity", "backbones", "real_multirater", "multi_realization", "ext_3d", "lidc"]
        if args.suite == "all" else [args.suite]
    )
    for st in suites:
        run_suite(args, st, seeds)


if __name__ == "__main__":
    main()
