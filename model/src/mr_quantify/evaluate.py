"""Evaluate a checkpoint on the CAMUS test split.

Run:
    python -m mr_quantify.evaluate --checkpoint outputs/checkpoints/<run>/best.pt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from tqdm import tqdm

from .config import resolve_camus_root
from .data import build_dataloaders, load_split
from .data.transforms import AugmentationConfig
from .metrics import MetricAccumulator, predict_classes
from .models import build_unet
from .train import pick_device
from .visualize import save_heatmap_figure, save_overlay_figure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-figures", type=int, default=8, help="Save N qualitative samples")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--camus-root", default=None, help="Override camus_root path")
    args = parser.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]

    if args.camus_root:
        camus_root = Path(args.camus_root).resolve()
    elif "camus_root_abs" in cfg["data"]:
        camus_root = Path(cfg["data"]["camus_root_abs"])
    else:
        # Fallback: resolve relative to model/configs/<config>.yaml derived from checkpoint location.
        config_path = Path(args.checkpoint).resolve().parents[3] / "configs" / "camus_unet.yaml"
        camus_root = resolve_camus_root(cfg, str(config_path))

    splits = load_split(camus_root)
    _, _, test_loader = build_dataloaders(
        camus_root=camus_root,
        splits=splits,
        view=cfg["data"]["view"],
        frames=cfg["data"]["frames"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=0,
        augmentation=AugmentationConfig(enabled=False),
    )

    device = pick_device(cfg["train"].get("device", "mps"))
    num_classes = cfg["data"]["num_classes"]
    model = build_unet(
        num_classes=num_classes,
        channels=cfg["model"]["channels"],
        strides=cfg["model"]["strides"],
        num_res_units=cfg["model"]["num_res_units"],
        dropout=cfg["model"].get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    out_dir = Path(args.output_dir or Path(args.checkpoint).parent.parent.parent / "figures" / "test")
    out_dir.mkdir(parents=True, exist_ok=True)

    accumulator = MetricAccumulator(num_classes=num_classes, device="cpu")
    per_sample_rows: list[list] = []
    saved_figures = 0
    with torch.no_grad():
        for img, msk, meta in tqdm(test_loader, desc="test"):
            img_d = img.to(device)
            logits = model(img_d)
            pred = predict_classes(logits).cpu()
            accumulator.update(pred, msk)

            probs = torch.softmax(logits, dim=1).cpu()
            for b in range(img.size(0)):
                tag = f'{meta["patient"][b]}_{meta["view"][b]}_{meta["frame"][b]}'
                per_sample_rows.append([
                    tag,
                    *((pred[b] == c).sum().item() for c in range(num_classes)),
                    *((msk[b] == c).sum().item() for c in range(num_classes)),
                ])
                if saved_figures < args.num_figures:
                    save_overlay_figure(
                        image=img[b],
                        gt_mask=msk[b],
                        pred_mask=pred[b],
                        out_path=out_dir / f"overlay_{tag}.png",
                        title=tag,
                    )
                    save_heatmap_figure(
                        image=img[b],
                        probs=probs[b],
                        class_index=3,  # LA = stage-1 ROI for the future Doppler stage
                        out_path=out_dir / f"heatmap_la_{tag}.png",
                        title=f"{tag} — LA prob",
                    )
                    saved_figures += 1

    metrics = accumulator.compute()
    print("\n=== Test set metrics ===")
    print(f"mean Dice (fg) = {metrics['mean_dice_fg']:.4f}")
    print(f"mean IoU  (fg) = {metrics['mean_iou_fg']:.4f}")
    print(f"pixel accuracy = {metrics['pixel_accuracy']:.4f}")
    class_names = ["bg", "lv_endo", "myo", "la"]
    for i, name in enumerate(class_names[:num_classes]):
        print(f"  {name:<8} dice={metrics['dice_per_class'][i]:.4f} iou={metrics['iou_per_class'][i]:.4f}")

    metrics_path = out_dir.parent / "test_metrics.csv"
    with metrics_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["mean_dice_fg", f"{metrics['mean_dice_fg']:.6f}"])
        w.writerow(["mean_iou_fg", f"{metrics['mean_iou_fg']:.6f}"])
        w.writerow(["pixel_accuracy", f"{metrics['pixel_accuracy']:.6f}"])
        for i, name in enumerate(class_names[:num_classes]):
            w.writerow([f"dice_{name}", f"{metrics['dice_per_class'][i].item():.6f}"])
            w.writerow([f"iou_{name}", f"{metrics['iou_per_class'][i].item():.6f}"])
    print(f"[evaluate] metrics written to {metrics_path}")
    print(f"[evaluate] figures saved under {out_dir}")


if __name__ == "__main__":
    main()
