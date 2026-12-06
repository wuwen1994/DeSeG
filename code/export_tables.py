"""
Multi-Seed Table Exporter & Statistical Verifier Aligned with the paper (Tabs. 1-7) & Supplementary (Tabs. S4-S7).

Supports both:
  1. Aggregating live multi-seed run folders under ./experiments/<Suite>/seed{0,1,2,42}/<method>/summary.json
     with 4-seed mean +/- std and two-sided exact paired Wilcoxon tests.
  2. Reading the paper-aligned summary archive ./results/all_results_aggregated.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.metrics import paired_wilcoxon_test


def _fmt_ms(mean_v: float, std_v: float) -> str:
    return f"{mean_v:5.2f} +/- {std_v:4.2f}"


def aggregate_seed_runs(suite_dir: Path, method_tag: str, seeds: List[int]) -> Dict:
    """Aggregate summary.json across 4 training seeds into mean +/- std and seed-averaged per-volume DSC."""
    runs = []
    for s in seeds:
        sp = suite_dir / f"seed{s}" / method_tag / "summary.json"
        if sp.exists():
            runs.append(json.loads(sp.read_text(encoding="utf-8")))
    if not runs:
        return {}

    dscs = [r["final_metrics"]["overall_dsc"] for r in runs]
    hd95s = [r["final_metrics"]["overall_hd95"] for r in runs]
    out = {
        "n_seeds": len(runs),
        "overall_dsc_mean": round(float(np.mean(dscs)), 2),
        "overall_dsc_std": round(float(np.std(dscs, ddof=1)) if len(dscs) > 1 else 0.0, 2),
        "overall_hd95": round(float(np.mean(hd95s)), 2),
        "train_params_m": runs[0].get("train_params_m", runs[0].get("params_m", 0.0)),
        "infer_params_m": runs[0].get("infer_params_m", runs[0].get("params_m", 0.0)),
        "train_time_sec": round(float(np.mean([r["train_time_sec"] for r in runs])), 1),
        "infer_ms_per_slice": runs[0].get("infer_ms_per_slice", None),
    }
    for key in ("small_organ_dsc", "worst_class_dsc", "fg_ece", "abs_fpr", "voxel_recall", "voxel_precision", "nodule_recall", "fp_per_scan"):
        vals = [r["final_metrics"][key] for r in runs if key in r["final_metrics"]]
        if vals:
            out[key] = round(float(np.mean(vals)), 2)

    # Full C x C transition error
    t_vals = [r["transition_error"]["T_mae"] for r in runs if "transition_error" in r and "T_mae" in r["transition_error"]]
    if t_vals:
        out["T_mae"] = round(float(np.mean(t_vals)), 4)

    # Seed-averaged per-volume / per-patient / per-eye DSC for exact paired Wilcoxon testing
    for pkey in ("per_volume_dsc", "per_patient_dsc", "per_eye_dsc"):
        if pkey in runs[0]["final_metrics"] and runs[0]["final_metrics"][pkey]:
            ids = sorted(runs[0]["final_metrics"][pkey].keys())
            out[pkey] = {
                k: round(float(np.mean([r["final_metrics"][pkey][k] for r in runs if k in r["final_metrics"].get(pkey, {})])), 4)
                for k in ids
            }
    return out


def dump_from_paper_archive(agg: Dict):
    """Print paper-aligned summary tables from results/all_results_aggregated.json."""
    print(f"Loaded paper-aligned archive (schema={agg.get('schema_version', 'legacy')})")

    if "synapse_high" in agg:
        print("\n=== TABLE 1 (SYNAPSE-N HIGH, 4 SEEDS) ===")
        for row in agg["synapse_high"]:
            print(f"  {row['method']:28s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | Sm={row['small']:5.2f} | Wc={row['worst']:5.2f} | ECE={row['ece']:5.2f}")

    if "acdc_high" in agg:
        print("\n=== TABLE 2 (ACDC-N HIGH, 4 SEEDS) ===")
        for row in agg["acdc_high"]:
            print(f"  {row['method']:28s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | ECE={row['ece']:5.2f} | RV={row['rv']:5.2f} Myo={row['myo']:5.2f} LV={row['lv']:5.2f}")

    if "multi_realization_high" in agg:
        print("\n=== SEC. 5.2 (HIGH-TIER 3 INDEPENDENT NOISE REALIZATIONS) ===")
        for ds, block in agg["multi_realization_high"].items():
            print(f"  [{ds}] DeSeG={block['deseg_mean']:.2f}+/-{block['deseg_std']:.2f}% vs {block['strongest_peer']}={block['peer_mean']:.2f}+/-{block['peer_std']:.2f}% | paired diff={block['paired_diff']:+.2f} pp, 95% CI {block['ci95']}")

    if "factorized_synapse" in agg:
        print("\n=== TABLE 3 (FACTORIZED NOISE ON SYNAPSE-N, 4 SEEDS) ===")
        for row in agg["factorized_synapse"]:
            s, g, h = row["sem_only"], row["geo_only"], row["coupled_high"]
            print(f"  {row['method']:28s} | Sem={_fmt_ms(s['dsc'], s['std'])} | Geo={_fmt_ms(g['dsc'], g['std'])} | High={_fmt_ms(h['dsc'], h['std'])}")

    if "ablation_synapse_high" in agg:
        print("\n=== TABLE 4 (ABLATION: 7 PROGRESSIVE + 11 MECHANISM CONTROLS, SYNAPSE-N HIGH) ===")
        for row in agg["ablation_synapse_high"]:
            t_str = f"{row['t_mae']:.4f}" if row.get("t_mae") is not None else "--"
            print(f"  {row['variant']:34s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | Sm={row['small']:5.2f} | Wc={row['worst']:5.2f} | AbsFPR={row['abs_fpr']:4.2f}% | T_MAE={t_str}")

    if "backbone_efficiency" in agg:
        print("\n=== TABLE 5 (BACKBONE TRANSFER & EFFICIENCY, SYNAPSE-N HIGH) ===")
        for bb, rows in agg["backbone_efficiency"].items():
            best = rows[-1]
            print(f"  [{bb:14s}] {best['method']:28s} | Params={best['train_params']}/{best['infer_params']} | {best['train_time_s']:5.1f}s | {best['infer_ms']:3.1f}ms | DSC={_fmt_ms(best['dsc'], best['std'])}")

    if "refuge_multirater" in agg:
        print("\n=== TABLE 6 (REFUGE-MULTIRATER TEST-400, 4 SEEDS) ===")
        for row in agg["refuge_multirater"]:
            print(f"  {row['method']:34s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:4.2f} | Cup={row['cup']:5.2f} | Off={row['off_dsc']:5.2f} | Mean-Rater={row['mean_rater_rim_cup']:5.2f}")

    if "lidc_real" in agg:
        print("\n=== TABLE 7 (LIDC-IDRI 4-RATER LUNG CT, CONSENSUS-POSITIVE SCANS) ===")
        for row in agg["lidc_real"]:
            t10 = f"{row['t_hat_10']:.3f}" if row.get("t_hat_10") is not None else "--"
            print(f"  {row['method']:34s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | Rec={row['rec']:5.2f} | Prec={row['prec']:5.2f} | NodRec={row['nod_rec']:4.1f}% | FP/sc={row['fp_scan']:4.2f} | T10={t10}")

    if "stress_tests" in agg:
        print("\n=== SUPP TABLE S4 (CLINICAL-CALIBRATED & RAND-SWAP HIGH, SYNAPSE-N) ===")
        for regime, rows in agg["stress_tests"].items():
            print(f"  -- {regime} --")
            for row in rows:
                t_str = f"{row['t_mae']:.4f}" if row.get("t_mae") is not None else "--"
                print(f"    {row['method']:30s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | Sm={row['small']:5.2f} | T_MAE={t_str}")

    if "eval_timing_s5" in agg:
        print("\n=== SUPP TABLE S5 (EVALUATION TIMING: FINAL / NV-ES / PEAK, HIGH TIER) ===")
        for row in agg["eval_timing_s5"]:
            print(f"  {row['method']:24s} | Syn High F/NV/P={row['syn_high_final']:5.2f}/{row['syn_high_nves']:5.2f}/{row['syn_high_peak']:5.2f} | ACDC High F/NV/P={row['acdc_high_final']:5.2f}/{row['acdc_high_nves']:5.2f}/{row['acdc_high_peak']:5.2f}")

    if "refuge_ablation" in agg:
        print("\n=== SUPP TABLE S6 (REFUGE-MULTIRATER ABLATION, TEST-400) ===")
        for row in agg["refuge_ablation"]:
            print(f"  {row['variant']:28s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:4.2f} | Rim={row['rim']:5.2f} | Cup={row['cup']:5.2f} | Off={row['off_dsc']:5.2f}")

    if "ext_3d_synapse_high" in agg:
        print("\n=== SUPP TABLE S7 (NATIVE 3D U-NET ON SYNAPSE-N HIGH, 4 SEEDS) ===")
        for row in agg["ext_3d_synapse_high"]:
            t_str = f"{row['t_mae']:.4f}" if row.get("t_mae") is not None else "--"
            print(f"  {row['method']:30s} | DSC={_fmt_ms(row['dsc'], row['std'])} | HD95={row['hd95']:5.2f} | Sm={row['small']:5.2f} | Wc={row['worst']:5.2f} | T_MAE={t_str}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_root", type=str, default="./experiments")
    p.add_argument("--archive", type=str, default=str(CODE_ROOT.parent / "results" / "all_results_aggregated.json"))
    p.add_argument("--seeds", type=str, default="0,1,2,42")
    p.add_argument("--wilcoxon_pair", type=str, default="", help="Optional suite:methodA:methodB for paired Wilcoxon test")
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.wilcoxon_pair:
        suite_rel, m_a, m_b = args.wilcoxon_pair.split(":")
        sdir = Path(args.exp_root) / suite_rel
        a = aggregate_seed_runs(sdir, m_a, seeds)
        b = aggregate_seed_runs(sdir, m_b, seeds)
        pkey = "per_patient_dsc" if "per_patient_dsc" in a else ("per_eye_dsc" if "per_eye_dsc" in a else "per_volume_dsc")
        ids = sorted(set(a[pkey]) & set(b[pkey]))
        res = paired_wilcoxon_test([a[pkey][k] for k in ids], [b[pkey][k] for k in ids])
        print(f"Paired Wilcoxon ({m_a} vs {m_b}, {pkey}, n={len(ids)}): {res}")
        return

    arch = Path(args.archive)
    if arch.exists():
        dump_from_paper_archive(json.loads(arch.read_text(encoding="utf-8")))
    else:
        print(f"Archive not found: {arch}")


if __name__ == "__main__":
    main()
