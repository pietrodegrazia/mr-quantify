"""Zero-shot cross-dataset evaluation of a CAMUS-trained checkpoint on EchoNet-Dynamic.

Reports two complementary metrics requested by the advisor:

    (1) LV-endocardium Dice on the ~2 frames-per-video that EchoNet annotates.
        Only the LV class is comparable; CAMUS's myo and LA classes are
        ignored because EchoNet has no ground truth for them.

    (2) Ejection Fraction (Simpson, single plane) computed from the predicted
        LV-endo masks at the ED and ES frames, compared against the EF column
        in FileList.csv. EF is dimensionless, so the unknown EchoNet pixel
        spacing cancels out — we pass an arbitrary spacing of (1, 1).

The CAMUS checkpoint is loaded and used as-is, without retraining. Inference
runs at the checkpoint's training image_size (512 for the current run).

Run:
    python -m mr_quantify.evaluate_echonet \\
        --checkpoint outputs/checkpoints/<run>/best.pt \\
        --echonet-root ../../dataset/EchoNet-Dynamic \\
        --split TEST
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .clinical.ef_simpson import ef_from_masks
from .data.echonet_dataset import (
    EchoNetSample,
    _polygon_from_tracings,
    _read_video_frame,
    enumerate_samples,
    pad_to_square,
)
from .data.transforms import resize_image, resize_mask, zscore
from .metrics import predict_classes
from .models import build_unet
from .train import pick_device
from .visualize import save_overlay_figure

LV_CLASS = 1
ECHO_PAPER_MAE = 4.05  # EchoNet-Dynamic paper, EF MAE (%) — reference line.


def _binary_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> float:
    """Dice between two boolean (H, W) tensors. Both should be on the same device."""
    inter = float((pred & target).sum().item())
    psum = float(pred.sum().item())
    tsum = float(target.sum().item())
    return (2 * inter + eps) / (psum + tsum + eps)


def _preprocess(
    frame_uint8: np.ndarray,
    image_size: int,
    pad_ratio: float = 1.0,
    rotate_k: int = 0,
) -> torch.Tensor:
    """Apply the CAMUS preprocessing pipeline to a single 2D frame.

    Pipeline order: rotate → pad → z-score → resize. Rotation runs first
    so any padding/resize works in the aligned frame.
    """
    frame = frame_uint8.astype(np.float32)
    if rotate_k:
        frame = np.rot90(frame, k=rotate_k).copy()
    if pad_ratio > 1.0:
        target = int(round(frame.shape[0] * pad_ratio))
        frame = pad_to_square(frame, target_size=target, fill=0)
    img_n = zscore(frame)
    img_t = torch.from_numpy(img_n).float().unsqueeze(0)        # (1, H, W)
    img_t = resize_image(img_t, image_size)                     # (1, S, S)
    return img_t


def _gt_mask_at(
    sample: EchoNetSample,
    image_size: int,
    pad_ratio: float = 1.0,
    rotate_k: int = 0,
) -> torch.Tensor:
    """Rasterize and upscale the GT polygon to the network's working grid."""
    mask_native = _polygon_from_tracings(sample.tracings, sample.native_h, sample.native_w)
    if rotate_k:
        mask_native = np.rot90(mask_native, k=rotate_k).copy()
    if pad_ratio > 1.0:
        target = int(round(mask_native.shape[0] * pad_ratio))
        mask_native = pad_to_square(mask_native, target_size=target, fill=0)
    msk_t = torch.from_numpy(mask_native.astype(np.int64))
    return resize_mask(msk_t, image_size)


def _run_inference(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """images: (B, 1, S, S) on CPU. Returns predicted class indices on CPU (B, S, S)."""
    with torch.no_grad():
        logits = model(images.to(device))
        return predict_classes(logits).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--echonet-root", required=True)
    parser.add_argument("--split", default="TEST", help="Comma-separated list, e.g. TEST or TEST,VAL")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-figures", type=int, default=8)
    parser.add_argument("--max-videos", type=int, default=None, help="Cap for smoke tests")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=1.0,
        help=(
            "Center-pad each native EchoNet frame with black to ratio*native "
            "before z-score+resize. Use 4.0 to mimic CAMUS's sector framing "
            "(LV occupies ~10%% of input instead of ~40%%)."
        ),
    )
    parser.add_argument(
        "--rotate-deg",
        type=int,
        default=0,
        choices=[0, 90, 180, 270],
        help=(
            "Rotate the EchoNet frame and mask counter-clockwise by this many "
            "degrees BEFORE pad/z-score/resize. Use 90 to align EchoNet "
            "(apex-up) with CAMUS's stored orientation (apex-left)."
        ),
    )
    args = parser.parse_args()
    rotate_k = (args.rotate_deg // 90) % 4

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    image_size = int(cfg["data"]["image_size"])
    num_classes = int(cfg["data"]["num_classes"])
    device = pick_device(cfg["train"].get("device", "mps"))

    model = build_unet(
        num_classes=num_classes,
        channels=cfg["model"]["channels"],
        strides=cfg["model"]["strides"],
        num_res_units=cfg["model"]["num_res_units"],
        dropout=cfg["model"].get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    splits = [s.strip().upper() for s in args.split.split(",") if s.strip()]
    samples = enumerate_samples(args.echonet_root, splits=splits)

    if args.max_videos is not None:
        # Keep both labeled frames per video, just cap the number of videos.
        seen: set[str] = set()
        kept: list[EchoNetSample] = []
        for s in samples:
            if s.filename not in seen and len(seen) >= args.max_videos:
                continue
            seen.add(s.filename)
            kept.append(s)
        samples = kept

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        parts = ["echonet"]
        if args.rotate_deg != 0:
            parts.append(f"rot{args.rotate_deg}")
        if args.pad_ratio != 1.0:
            if args.pad_ratio.is_integer():
                parts.append(f"pad{int(args.pad_ratio)}")
            else:
                parts.append(f"pad{args.pad_ratio:.1f}")
        out_dir = Path(args.checkpoint).parent.parent.parent / "figures" / "_".join(parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[evaluate_echonet] rotate_deg={args.rotate_deg} pad_ratio={args.pad_ratio} | output_dir={out_dir}")

    # ----- (1) Dice over every labeled frame -----
    dice_scores: list[float] = []
    dice_by_phase: dict[str, list[float]] = {"ED": [], "ES": []}
    pred_masks_by_video: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    samples_by_video: dict[str, dict[str, EchoNetSample]] = defaultdict(dict)
    saved_figures = 0

    batch_imgs: list[torch.Tensor] = []
    batch_meta: list[tuple[EchoNetSample, torch.Tensor]] = []

    def flush_batch() -> None:
        nonlocal saved_figures
        if not batch_imgs:
            return
        imgs = torch.stack(batch_imgs, dim=0)                  # (B, 1, S, S)
        preds = _run_inference(model, imgs, device)            # (B, S, S)
        for i, (sample, gt) in enumerate(batch_meta):
            pred = preds[i]
            pred_lv = (pred == LV_CLASS)
            gt_lv = (gt == LV_CLASS)
            score = _binary_dice(pred_lv, gt_lv)
            dice_scores.append(score)
            if sample.phase in dice_by_phase:
                dice_by_phase[sample.phase].append(score)
            pred_masks_by_video[sample.filename][sample.phase] = pred.numpy().astype(np.uint8)
            samples_by_video[sample.filename][sample.phase] = sample
            if saved_figures < args.num_figures:
                tag = f"{sample.filename}_{sample.phase}_{sample.frame_index}"
                save_overlay_figure(
                    image=imgs[i],
                    gt_mask=gt,
                    pred_mask=pred,
                    out_path=out_dir / f"overlay_{tag}.png",
                    title=f"{tag} | dice_lv={score:.3f}",
                )
                saved_figures += 1
        batch_imgs.clear()
        batch_meta.clear()

    for sample in tqdm(samples, desc="echonet inference"):
        try:
            frame = _read_video_frame(sample.video_path, sample.frame_index)
        except RuntimeError:
            continue
        img_t = _preprocess(frame, image_size, pad_ratio=args.pad_ratio, rotate_k=rotate_k)
        gt_t = _gt_mask_at(sample, image_size, pad_ratio=args.pad_ratio, rotate_k=rotate_k) * LV_CLASS
        batch_imgs.append(img_t)
        batch_meta.append((sample, gt_t))
        if len(batch_imgs) >= args.batch_size:
            flush_batch()
    flush_batch()

    if not dice_scores:
        print("[evaluate_echonet] no Dice scores produced — exiting.")
        return

    dice_mean = float(np.mean(dice_scores))
    dice_median = float(np.median(dice_scores))
    dice_p25 = float(np.percentile(dice_scores, 25))
    dice_p75 = float(np.percentile(dice_scores, 75))

    print("\n=== EchoNet zero-shot — LV-endo Dice ===")
    print(f"frames evaluated  = {len(dice_scores)}")
    print(f"mean dice (LV)    = {dice_mean:.4f}")
    print(f"median dice (LV)  = {dice_median:.4f}  [Q1={dice_p25:.4f}, Q3={dice_p75:.4f}]")
    for phase, scores in dice_by_phase.items():
        if scores:
            print(f"  {phase}: n={len(scores)}, mean={np.mean(scores):.4f}, median={np.median(scores):.4f}")

    # ----- (2) EF Simpson over videos with both ED + ES predictions -----
    paired = [
        v for v, phases in pred_masks_by_video.items()
        if "ED" in phases and "ES" in phases
    ]
    ef_pairs: list[tuple[float, float]] = []
    ef_failures = 0
    for v in tqdm(paired, desc="ef simpson"):
        mask_ed = pred_masks_by_video[v]["ED"]
        mask_es = pred_masks_by_video[v]["ES"]
        ef = ef_from_masks(mask_ed, mask_es, pixel_spacing_mm=(1.0, 1.0))
        if ef is None or not math.isfinite(ef["lvef_pct"]):
            ef_failures += 1
            continue
        ef_gt = float(samples_by_video[v]["ED"].ef_gt)
        ef_pred = float(ef["lvef_pct"])
        ef_pairs.append((ef_gt, ef_pred))

    if ef_pairs:
        gts = np.asarray([p[0] for p in ef_pairs])
        preds = np.asarray([p[1] for p in ef_pairs])
        err = preds - gts
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        std = float(np.std(err))
        # Pearson correlation.
        if gts.std() > 1e-6 and preds.std() > 1e-6:
            r = float(np.corrcoef(gts, preds)[0, 1])
        else:
            r = float("nan")
        print("\n=== EchoNet zero-shot — EF (single-plane Simpson) ===")
        print(f"videos with EF pair     = {len(ef_pairs)} (failures: {ef_failures})")
        print(f"MAE   (% EF, pred - gt) = {mae:.2f}")
        print(f"RMSE  (% EF)            = {rmse:.2f}")
        print(f"bias  (mean error)      = {bias:+.2f}")
        print(f"std of error            = {std:.2f}")
        print(f"Pearson r (gt, pred)    = {r:.3f}")
        print(f"EchoNet paper EF MAE    = {ECHO_PAPER_MAE:.2f} (reference)")
    else:
        mae = rmse = bias = std = r = float("nan")
        print("\n[evaluate_echonet] no EF pairs produced.")

    # ----- write summary CSV -----
    metrics_path = out_dir / "echonet_metrics.csv"
    with metrics_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["pad_ratio", f"{args.pad_ratio:.2f}"])
        w.writerow(["rotate_deg", args.rotate_deg])
        w.writerow(["frames_evaluated", len(dice_scores)])
        w.writerow(["dice_lv_mean", f"{dice_mean:.6f}"])
        w.writerow(["dice_lv_median", f"{dice_median:.6f}"])
        w.writerow(["dice_lv_q1", f"{dice_p25:.6f}"])
        w.writerow(["dice_lv_q3", f"{dice_p75:.6f}"])
        for phase, scores in dice_by_phase.items():
            if scores:
                w.writerow([f"dice_lv_{phase.lower()}_mean", f"{float(np.mean(scores)):.6f}"])
                w.writerow([f"dice_lv_{phase.lower()}_n", len(scores)])
        if ef_pairs:
            w.writerow(["ef_videos", len(ef_pairs)])
            w.writerow(["ef_mae_pct", f"{mae:.6f}"])
            w.writerow(["ef_rmse_pct", f"{rmse:.6f}"])
            w.writerow(["ef_bias_pct", f"{bias:.6f}"])
            w.writerow(["ef_err_std_pct", f"{std:.6f}"])
            w.writerow(["ef_pearson_r", f"{r:.6f}"])
            w.writerow(["ef_paper_mae_pct", f"{ECHO_PAPER_MAE:.6f}"])
    print(f"[evaluate_echonet] metrics written to {metrics_path}")

    # Per-video EF table — handy for the Bland-Altman figure later.
    if ef_pairs:
        per_video_path = out_dir / "echonet_ef_per_video.csv"
        with per_video_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "ef_gt_pct", "ef_pred_pct", "ef_error_pct"])
            for v, (gt, pr) in zip(paired[: len(ef_pairs)], ef_pairs):
                w.writerow([v, f"{gt:.4f}", f"{pr:.4f}", f"{pr - gt:.4f}"])
        print(f"[evaluate_echonet] per-video EF written to {per_video_path}")

    print(f"[evaluate_echonet] figures saved under {out_dir}")


if __name__ == "__main__":
    main()
