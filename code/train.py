"""
Unified Training & Evaluation CLI for DeSeG and All Paper Baselines (the paper's Secs. 5.1--5.9 & Supp S4--S5).

Supports:
  - Datasets : Synapse (2D, 2.5D, 3D), ACDC (2D), REFUGE_MR (2D RGB), LIDC (2D CT -> 3D eval)
  - Methods  : clean, baseline, forward_t, jca_lc, coteaching, jocor, rmd, seamal, rue,
               clcs (alias rnl), gsdnet, bsc, mrnet, deseg (canonical lambda_edge=0.00 / + Edge 0.02)
  - Backbones: resnet34, convnext_tiny, swin_tiny, resnet34_25d, unet3d, pure_resunet
  - All 11 Tab. 4 mechanism-specificity controls, 8 Fig. 7 hyperparameter sweeps,
    Clinical-Calibrated & Rand-Swap High stress tests (Supp Tab. S4), and NV-ES (Supp Tab. S5)
  - Pure training wall-clock time (excluding eval), infer_params_m, CUDA-sync infer_ms_per_slice,
    full C x C T_MAE, Abs-FPR, LIDC 3D nodule-level metrics, and offline fixed-corpus Omega_+ audit.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from datasets.med_dataset import (
    LIDCDataset,
    MedicalNoisySegDataset,
    MultiRaterRealSegDataset,
    Synapse3DVolDataset,
    gpu_augment_batch,
    load_lidc_test_volumes,
    load_refuge_test_set,
    load_test_volumes,
    make_base_coord_grid,
)
from methods.baselines import DualNetBaseline, SingleNetBaseline
from methods.baselines_2026 import ADSBaseline, BSCBaseline, GSDNetBaseline
from methods.deseg import DeSeGConfig, DeSeGTrainer
from models.backbones import DeSeGNet, DeSeGNet3D
from utils.metrics import (
    benchmark_inference_latency,
    evaluate_2d_multirater,
    evaluate_3d_volumes,
    evaluate_lidc_volumes,
    evaluate_native_3d_volumes,
    evaluate_offline_corpus_cleaning,
    transition_matrix_error,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _make_net(args, num_classes: int, use_geo: bool, use_anat_pos: bool):
    if args.mode == "3d" or args.backbone == "unet3d":
        return DeSeGNet3D(
            num_classes=num_classes,
            in_chans=1,
            pos_weight=args.pos_weight,
            pos_mode=args.pos_mode,
            use_geo_head=use_geo,
            use_anat_pos=use_anat_pos,
        )
    return DeSeGNet(
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        pos_weight=args.pos_weight,
        pos_mode=args.pos_mode,
        use_geo_head=use_geo,
        use_anat_pos=use_anat_pos,
        in_chans=3,
    )


def build_trainer(args, num_classes: int, n_train: int = 0):
    is_deseg = args.method == "deseg"
    use_geo = is_deseg and (not args.no_geosdf) and (args.core_mode != "entropy")
    use_anat_pos = is_deseg and (not args.no_anat_pos) and (args.pos_mode != "none")

    if is_deseg:
        net = _make_net(args, num_classes, use_geo=use_geo, use_anat_pos=use_anat_pos)
        use_edge = bool(args.use_edge_loss or args.w_edge > 0.0)
        cfg = DeSeGConfig(
            num_classes=num_classes,
            warmup_epochs=args.warmup_epochs,
            ramp_epochs=args.ramp_epochs,
            ema_decay=args.ema_decay,
            d0=args.d0,
            core_floor=args.core_floor,
            bnd_sigma=args.bnd_sigma,
            proto_momentum=args.proto_momentum,
            t_momentum=args.t_momentum,
            ot_tau=args.ot_tau,
            ot_prior_power=args.ot_prior_power,
            edge_sigma_i=args.edge_sigma_i,
            w_ot=args.w_ot,
            w_proto=args.w_proto,
            w_geo=args.w_geo,
            lambda_cons=args.lambda_cons,
            w_edge=args.w_edge if use_edge else 0.0,
            use_apnte=not args.no_apnte,
            use_anat_pos=use_anat_pos,
            use_cbotr=not args.no_cbotr,
            use_geosdf=use_geo,
            use_edge_loss=use_edge,
            use_proto_con=not args.no_proto_con,
            use_selective_gate=not args.no_selective_gate,
            fixed_dmax=args.fixed_dmax,
            core_mode=args.core_mode,
            ot_mode=args.ot_mode,
        )
        return DeSeGTrainer(net, cfg)

    if args.method in ("clean", "baseline", "forward_t", "jca_lc", "seamal", "rue", "mrnet", "sce", "alc"):
        net = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        return SingleNetBaseline(net, args.method, num_classes, args.epochs, args.warmup_epochs)

    if args.method in ("coteaching", "jocor", "rmd", "clcs", "rnl"):
        net1 = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        net2 = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        return DualNetBaseline(net1, net2, args.method, num_classes, args.epochs, args.warmup_epochs)

    if args.method == "gsdnet":
        net1 = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        net2 = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        return GSDNetBaseline(net1, net2, num_classes, args.epochs, args.warmup_epochs)

    if args.method == "ads":
        net = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        return ADSBaseline(net, num_classes, args.epochs, args.warmup_epochs)

    if args.method == "bsc":
        net = _make_net(args, num_classes, use_geo=False, use_anat_pos=False)
        return BSCBaseline(net, num_classes, n_train=n_train, img_size=args.img_size)

    raise ValueError(f"Unsupported method: {args.method}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="Synapse", choices=["Synapse", "ACDC", "REFUGE_MR", "LIDC"])
    p.add_argument(
        "--noise_level",
        type=str,
        default="high",
        choices=["clean", "low", "mid", "high", "sem_only", "spa_only", "clinical_cal", "rand_swap_high", "real_single"],
    )
    p.add_argument("--realization", type=int, default=0, help="Noise realization index (0=default, 1/2=independent draws)")
    p.add_argument("--mode", type=str, default="2d", choices=["2d", "2.5d", "3d"])
    p.add_argument("--method", type=str, default="deseg")
    p.add_argument("--backbone", type=str, default="resnet34")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--ramp_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw_root", type=str, default=r"./data/raw")
    p.add_argument("--noisy_root", type=str, default=r"./data/noisy")
    p.add_argument("--out_dir", type=str, default="./experiments/debug")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--audit_cleaning", action="store_true", help="Run offline fixed-corpus Omega_+ cleaning audit (Fig. 8c)")
    p.add_argument("--bench_latency", action="store_true", help="Measure CUDA-sync single-slice inference latency (Tab. 5)")
    p.add_argument("--val_noisy_frac", type=float, default=0.0, help="Held-out noisy training fraction for NV-ES (Supp Tab. S5, e.g. 0.10)")
    # DeSeG canonical defaults (paper Sec. 5.1, Supp Tab. S3)
    p.add_argument("--ema_decay", type=float, default=0.992)
    p.add_argument("--d0", type=float, default=15.0)
    p.add_argument("--core_floor", type=float, default=0.05)
    p.add_argument("--bnd_sigma", type=float, default=0.22)
    p.add_argument("--pos_weight", "--lambda_pos", dest="pos_weight", type=float, default=0.55)
    p.add_argument("--pos_mode", type=str, default="fourier", choices=["fourier", "raw", "none"])
    p.add_argument("--proto_momentum", type=float, default=0.95)
    p.add_argument("--t_momentum", type=float, default=0.95)
    p.add_argument("--ot_tau", type=float, default=0.25)
    p.add_argument("--ot_prior_power", type=float, default=0.95)
    p.add_argument("--edge_sigma_i", type=float, default=0.10)
    p.add_argument("--w_ot", type=float, default=1.0)
    p.add_argument("--w_proto", "--lambda_proto", dest="w_proto", type=float, default=0.12)
    p.add_argument("--w_geo", "--lambda_geo", dest="w_geo", type=float, default=0.40)
    p.add_argument("--lambda_cons", type=float, default=0.50)
    p.add_argument("--w_edge", "--lambda_edge", dest="w_edge", type=float, default=0.00)
    p.add_argument("--use_edge_loss", action="store_true")
    p.add_argument("--no_apnte", action="store_true")
    p.add_argument("--no_anat_pos", action="store_true")
    p.add_argument("--no_cbotr", action="store_true")
    p.add_argument("--no_geosdf", action="store_true")
    p.add_argument("--no_proto_con", action="store_true")
    p.add_argument("--no_selective_gate", action="store_true")
    p.add_argument("--fixed_dmax", action="store_true")
    p.add_argument("--core_mode", type=str, default="sdf", choices=["sdf", "global", "obs_dist", "conf_matched", "entropy"])
    p.add_argument("--ot_mode", type=str, default="relaxed", choices=["relaxed", "softmax", "balanced"])
    return p.parse_args()


def _get_infer_model(trainer):
    if hasattr(trainer, "teacher"):
        return trainer.teacher
    if hasattr(trainer, "ema_net") and trainer.ema_net is not None:
        return trainer.ema_net
    if hasattr(trainer, "net"):
        return trainer.net
    return trainer.net1


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    noise_level = "clean" if args.method == "clean" else args.noise_level
    is_refuge = args.dataset == "REFUGE_MR"
    is_lidc = args.dataset == "LIDC"
    is_3d = args.mode == "3d" or args.backbone == "unet3d"
    use_25d = args.mode == "2.5d" or args.backbone == "resnet34_25d"
    num_classes = 9 if args.dataset == "Synapse" else (3 if is_refuge else (2 if is_lidc else 4))

    need_sdf = (args.method == "deseg") and (not args.no_geosdf) and (args.core_mode != "entropy")
    need_gsd = args.method == "gsdnet" and not is_3d

    ds_tag = args.dataset if args.realization == 0 else f"{args.dataset}_r{args.realization}"
    if is_refuge:
        T_gt_path = Path(args.raw_root) / "REFUGE_MultiRater" / f"prepared_{args.img_size}" / "T_empirical_mv.npy"
    elif is_lidc:
        T_gt_path = Path(args.raw_root) / "LIDC_IDRI" / f"prepared_{args.img_size}" / "T_empirical.npy"
    elif is_3d:
        T_gt_path = Path(args.noisy_root) / "Synapse_3D" / noise_level / "T_analytical.npy"
    else:
        T_gt_path = Path(args.noisy_root) / ds_tag / noise_level / "T_analytical.npy"
    T_gt = np.load(T_gt_path) if T_gt_path.exists() else None

    if is_3d:
        train_ds = Synapse3DVolDataset(
            raw_root=args.raw_root, noisy_root=args.noisy_root, noise_level=noise_level, compute_sdf=need_sdf
        )
    elif is_refuge:
        train_ds = MultiRaterRealSegDataset(
            raw_root=args.raw_root, noise_level=noise_level, img_size=args.img_size,
            compute_sdf=need_sdf, return_clean=args.audit_cleaning, compute_gsd_priors=need_gsd,
        )
    elif is_lidc:
        train_ds = LIDCDataset(
            raw_root=args.raw_root, noise_level=noise_level, img_size=args.img_size,
            compute_sdf=need_sdf, return_clean=args.audit_cleaning, compute_gsd_priors=need_gsd,
        )
    else:
        train_ds = MedicalNoisySegDataset(
            dataset_name=args.dataset, raw_root=args.raw_root, noisy_root=args.noisy_root,
            noise_level=noise_level, img_size=args.img_size, compute_sdf=need_sdf,
            return_clean=args.audit_cleaning, compute_gsd_priors=need_gsd,
            use_25d=use_25d, realization=args.realization,
        )

    N_full = len(train_ds)
    val_noisy_loader = None
    if args.val_noisy_frac > 0.0 and N_full >= 10:
        n_val = max(1, int(round(N_full * args.val_noisy_frac)))
        perm = torch.randperm(N_full, generator=torch.Generator().manual_seed(args.seed)).tolist()
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        val_noisy_loader = DataLoader(
            Subset(train_ds, val_idx), batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers
        )
        train_ds_fit = Subset(train_ds, tr_idx)
    else:
        train_ds_fit = train_ds

    N_train = len(train_ds_fit)
    train_loader = DataLoader(
        train_ds_fit, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available()
    )
    audit_loader = (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
        if args.audit_cleaning and not is_3d else None
    )

    base_coords_gpu = None if is_3d else torch.from_numpy(make_base_coord_grid(args.img_size)).unsqueeze(0).to(device)
    if is_refuge:
        test_data_2d = load_refuge_test_set(args.raw_root, img_size=args.img_size)
        n_test_items = len(test_data_2d["case_ids"])
    elif is_lidc:
        test_volumes = load_lidc_test_volumes(args.raw_root, img_size=args.img_size)
        n_test_items = len(test_volumes)
    else:
        test_volumes = load_test_volumes(args.dataset, args.raw_root)
        n_test_items = len(test_volumes)

    trainer = build_trainer(args, num_classes, n_train=N_train).to(device)
    trainable_params = [p for p in trainer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))

    train_params_m = sum(p.numel() for p in trainable_params) / 1e6
    infer_model = _get_infer_model(trainer)
    infer_params_m = infer_model.count_infer_params() / 1e6 if hasattr(infer_model, "count_infer_params") else train_params_m
    print(
        f"[{args.dataset}({args.mode}) | {noise_level} | {args.method} | {args.backbone}] "
        f"Train={N_train}, Test={n_test_items}, TrainParams={train_params_m:.2f}M, InferParams={infer_params_m:.2f}M"
    )

    history = []
    best_dsc = -1.0
    oracle_peak_diag = None
    best_nves_loss = float("inf")
    best_nves_epoch = -1
    best_nves_state = None
    global_step = 0
    pure_train_sec = 0.0

    for epoch in range(1, args.epochs + 1):
        trainer.train()
        if hasattr(trainer, "teacher"):
            trainer.teacher.eval()
        if hasattr(trainer, "ema_net") and trainer.ema_net is not None:
            trainer.ema_net.eval()

        ep_stats = {}
        n_batches = 0
        t_ep = time.perf_counter()

        for batch in train_loader:
            global_step += 1
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if not is_3d:
                batch_gpu = gpu_augment_batch(batch_gpu, base_coords_gpu)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                loss, st = trainer.compute_loss(batch_gpu, epoch=epoch, global_step=global_step)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                optimizer.step()

            if isinstance(trainer, DeSeGTrainer):
                trainer.update_ema(global_step, epoch=epoch)
            if getattr(trainer, "has_custom_estep", False):
                trainer.run_estep(batch_gpu)

            for k, v in st.items():
                ep_stats[k] = ep_stats.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pure_train_sec += time.perf_counter() - t_ep

        avg_stats = {k: round(v / max(n_batches, 1), 4) for k, v in ep_stats.items()}
        rec = {"epoch": epoch, "lr": round(optimizer.param_groups[0]["lr"], 6), **avg_stats}

        if hasattr(trainer, "T_est") and T_gt is not None:
            rec.update(transition_matrix_error(trainer.T_est.detach().cpu().numpy(), T_gt))

        if audit_loader is not None and isinstance(trainer, DeSeGTrainer) and epoch > args.warmup_epochs:
            rec["offline_cleaning"] = evaluate_offline_corpus_cleaning(
                trainer, audit_loader, epoch=epoch, base_coords=base_coords_gpu, device=device
            )

        if val_noisy_loader is not None:
            infer_m = _get_infer_model(trainer)
            infer_m.eval()
            val_loss_sum, val_n = 0.0, 0
            with torch.no_grad():
                for vb in val_noisy_loader:
                    vimg = vb["image"].to(device, non_blocking=True)
                    vy = vb["label"].to(device, non_blocking=True)
                    vout = infer_m(vimg)
                    vlogits = vout["logits"] if isinstance(vout, dict) else vout
                    val_loss_sum += float(F.cross_entropy(vlogits, vy).item()) * vimg.shape[0]
                    val_n += int(vimg.shape[0])
            val_loss = val_loss_sum / max(val_n, 1)
            rec["noisy_val_loss"] = round(val_loss, 5)
            if val_loss < best_nves_loss:
                best_nves_loss = val_loss
                best_nves_epoch = epoch
                best_nves_state = copy.deepcopy(infer_m.state_dict())

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == args.warmup_epochs)
        if should_eval:
            if is_refuge:
                eval_res = evaluate_2d_multirater(trainer, test_data_2d, img_size=args.img_size, device=device, use_ema=True)
            elif is_lidc:
                eval_res = evaluate_lidc_volumes(trainer, test_volumes, img_size=args.img_size, device=device, use_ema=True)
            elif is_3d:
                eval_res = evaluate_native_3d_volumes(trainer, test_volumes, args.dataset, device=device, use_ema=True)
            else:
                eval_res = evaluate_3d_volumes(
                    trainer, test_volumes, args.dataset, img_size=args.img_size, device=device, use_ema=True, use_25d=use_25d
                )
            rec["eval"] = eval_res
            dsc = eval_res["overall_dsc"]
            print(
                f"  Ep {epoch:3d}/{args.epochs} (train={pure_train_sec:5.1f}s) | loss={avg_stats['loss_total']:.3f} | "
                f"DSC={dsc:5.2f}% | HD95={eval_res['overall_hd95']:5.2f}",
                flush=True,
            )
            if dsc > best_dsc:
                best_dsc = dsc
                oracle_peak_diag = dict(eval_res)
                oracle_peak_diag["peak_epoch"] = epoch
                if args.save_ckpt:
                    torch.save({"state_dict": trainer.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "best.pt")

        history.append(rec)

    if args.save_ckpt:
        torch.save({"state_dict": trainer.state_dict(), "args": vars(args), "epoch": args.epochs}, out_dir / "final.pt")

    infer_ms = None
    if args.bench_latency and not is_3d:
        infer_ms = benchmark_inference_latency(infer_model, (1, 3, args.img_size, args.img_size), device=device)

    final_metrics = history[-1].get("eval", oracle_peak_diag)
    nves_metrics = None
    if best_nves_state is not None:
        infer_m = _get_infer_model(trainer)
        cur_state = copy.deepcopy(infer_m.state_dict())
        infer_m.load_state_dict(best_nves_state)
        if is_refuge:
            nves_metrics = evaluate_2d_multirater(trainer, test_data_2d, img_size=args.img_size, device=device, use_ema=True)
        elif is_lidc:
            nves_metrics = evaluate_lidc_volumes(trainer, test_volumes, img_size=args.img_size, device=device, use_ema=True)
        elif is_3d:
            nves_metrics = evaluate_native_3d_volumes(trainer, test_volumes, args.dataset, device=device, use_ema=True)
        else:
            nves_metrics = evaluate_3d_volumes(
                trainer, test_volumes, args.dataset, img_size=args.img_size, device=device, use_ema=True, use_25d=use_25d
            )
        nves_metrics["nves_epoch"] = best_nves_epoch
        infer_m.load_state_dict(cur_state)

    summary = {
        "dataset": args.dataset,
        "mode": args.mode,
        "noise_level": noise_level,
        "realization": args.realization,
        "seed": args.seed,
        "method": args.method,
        "backbone": args.backbone,
        "train_params_m": round(train_params_m, 2),
        "infer_params_m": round(infer_params_m, 2),
        "infer_ms_per_slice": infer_ms,
        "train_time_sec": round(pure_train_sec, 1),
        "oracle_peak_diagnostic": oracle_peak_diag,
        "nves_metrics": nves_metrics,
        "final_metrics": final_metrics,
    }
    if hasattr(trainer, "T_est"):
        T_est_np = trainer.T_est.detach().cpu().numpy()
        np.save(out_dir / "T_est.npy", T_est_np)
        if T_gt is not None:
            summary["transition_error"] = transition_matrix_error(T_est_np, T_gt)
    if isinstance(trainer, DeSeGTrainer):
        np.save(out_dir / "prototypes.npy", trainer.prototypes.detach().cpu().numpy())

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"[DONE] {args.dataset}/{noise_level}/{args.method} -> "
        f"Final DSC={final_metrics['overall_dsc']:.2f}%, PureTrain={summary['train_time_sec']:.1f}s\n"
    )


if __name__ == "__main__":
    main()
