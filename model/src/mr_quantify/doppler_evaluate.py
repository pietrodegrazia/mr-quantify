"""Stage-2 evaluation: per-image binary Dice + jet area on annotated screenshots.

The labeled cohort is tiny (3 screenshots), so we report a per-image table
plus the mean Dice, mirroring the granularity used in the POC notebook.
Outputs:

    * ``outputs/figures/doppler/eval_per_image.csv`` — Dice, jet area, name.
    * ``outputs/figures/doppler/overlay_<name>.png`` — input | GT | prediction.

Run:
    python -m mr_quantify.doppler_evaluate \\
        --checkpoint outputs/checkpoints/doppler_poc_reference.pt \\
        --annotated-dir ../dataset/doppler/annotated
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .data.doppler_dataset import DopplerJetDataset
from .models import build_doppler_unet
from .train import pick_device


def _resolve_output_dir(checkpoint_path: str, leaf: str) -> Path:
    """Resolve the default ``outputs/figures/<leaf>`` directory.

    Walks the checkpoint path upward looking for an ``outputs`` directory so
    the figures land alongside other run artifacts whether the checkpoint
    lives at ``outputs/checkpoints/<run>/best.pt`` or directly under
    ``outputs/checkpoints/`` (as the POC reference does).
    """
    ck = Path(checkpoint_path).resolve()
    for ancestor in ck.parents:
        if ancestor.name == "outputs":
            return ancestor / "figures" / leaf
    return Path("outputs") / "figures" / leaf


def _save_overlay(image: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor, out_path: Path, title: str) -> None:
    img = image.detach().cpu().numpy().transpose(1, 2, 0).clip(0, 1)
    gt_np = gt.squeeze().cpu().numpy().astype(bool)
    pred_np = pred.squeeze().cpu().numpy().astype(bool)

    overlay_gt = img.copy()
    overlay_gt[gt_np] = 0.55 * overlay_gt[gt_np] + 0.45 * np.array([1.0, 0.2, 0.2])

    overlay_pred = img.copy()
    overlay_pred[pred_np] = 0.55 * overlay_pred[pred_np] + 0.45 * np.array([0.2, 0.6, 1.0])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img)
    axes[0].set_title("input")
    axes[1].imshow(overlay_gt)
    axes[1].set_title("ground truth")
    axes[2].imshow(overlay_pred)
    axes[2].set_title("prediction")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _largest_contour_area(mask: np.ndarray) -> int:
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    return int(cv2.contourArea(max(contours, key=cv2.contourArea)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--annotated-dir", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--reference-checkpoint",
        action="store_true",
        help="Set when loading the bare state_dict checkpoint shipped with the POC "
             "(no wrapping config dict).",
    )
    args = parser.parse_args()

    ds = DopplerJetDataset(image_dir=args.annotated_dir, image_size=args.image_size)
    labeled = [i for i in range(len(ds)) if ds.samples[i].label_path is not None]
    if not labeled:
        raise RuntimeError("No labeled samples found.")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=not args.reference_checkpoint)
    if args.reference_checkpoint:
        model_state = state
        in_channels = 3
        channels = (16, 32, 64, 128)
        strides = (2, 2, 2)
        num_res_units = 0
    else:
        cfg = state["config"]
        model_state = state["model"]
        in_channels = int(cfg["model"].get("in_channels", 3))
        channels = cfg["model"]["channels"]
        strides = cfg["model"]["strides"]
        num_res_units = int(cfg["model"].get("num_res_units", 0))

    device = pick_device("mps")
    model = build_doppler_unet(
        in_channels=in_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()

    out_dir = Path(args.output_dir) if args.output_dir else _resolve_output_dir(args.checkpoint, "doppler")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[list] = []
    dice_scores: list[float] = []
    with torch.no_grad():
        for idx in tqdm(labeled, desc="doppler eval"):
            img, msk, meta = ds[idx]
            logits = model(img.unsqueeze(0).to(device))
            probs = torch.sigmoid(logits).cpu()
            pred = (probs > 0.5).long()
            gt = msk.unsqueeze(0)

            inter = float(((pred == 1) & (gt == 1)).sum().item())
            psum = float((pred == 1).sum().item())
            tsum = float((gt == 1).sum().item())
            dice = (2 * inter + 1.0e-6) / (psum + tsum + 1.0e-6)
            dice_scores.append(dice)

            pred_np = pred.squeeze().cpu().numpy().astype(np.uint8)
            gt_np = gt.squeeze().cpu().numpy().astype(np.uint8)
            jet_area_pred = _largest_contour_area(pred_np)
            jet_area_gt = _largest_contour_area(gt_np)

            rows.append([
                meta["name"],
                f"{dice:.6f}",
                jet_area_gt,
                jet_area_pred,
                meta["native_h"],
                meta["native_w"],
            ])

            _save_overlay(
                image=img,
                gt=gt.squeeze(0),
                pred=pred.squeeze(0),
                out_path=out_dir / f"overlay_{meta['name']}.png",
                title=f"{meta['name']} | dice={dice:.3f} | jet_px gt={jet_area_gt} pred={jet_area_pred}",
            )

    mean_dice = float(np.mean(dice_scores)) if dice_scores else 0.0
    median_dice = float(np.median(dice_scores)) if dice_scores else 0.0
    print(f"\n=== Stage-2 (Doppler jet) — labeled-set Dice ===")
    print(f"samples evaluated = {len(rows)}")
    print(f"mean Dice         = {mean_dice:.4f}")
    print(f"median Dice       = {median_dice:.4f}")
    for r in rows:
        print(f"  {r[0]}: dice={r[1]} jet_px gt={r[2]} pred={r[3]}")

    csv_path = out_dir / "eval_per_image.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "dice", "jet_area_gt_px", "jet_area_pred_px", "native_h", "native_w"])
        for r in rows:
            w.writerow(r)
        w.writerow([])
        w.writerow(["summary"])
        w.writerow(["mean_dice", f"{mean_dice:.6f}"])
        w.writerow(["median_dice", f"{median_dice:.6f}"])
    print(f"[doppler_evaluate] per-image table -> {csv_path}")
    print(f"[doppler_evaluate] overlays under {out_dir}")


if __name__ == "__main__":
    main()
