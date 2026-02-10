"""Inference for a single image. Mirrors Algorithm 1 of §4.4 of the article.

The article's Algorithm 1 is binary jet segmentation. Here we adapt it to the
multi-class CAMUS POC: instead of a single binary mask + jet area, we return
per-class binary masks, per-class areas, overlay, and a heatmap focused on the
class of interest (default: LA = class 3, the future Doppler-stage ROI).

Run:
    python -m mr_quantify.infer \\
        --image /path/to/patient0001_4CH_ED.nii.gz \\
        --checkpoint outputs/checkpoints/<run>/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch

from .data.transforms import resize_image, zscore
from .models import build_unet
from .train import pick_device
from .visualize import save_heatmap_figure, save_overlay_figure


def load_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix in (".nii", ".gz") or "".join(p.suffixes) == ".nii.gz":
        arr = nib.load(str(p)).get_fdata()
        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        return arr
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(p)
    return img


def find_contours_per_class(mask: np.ndarray, num_classes: int) -> dict[int, list[np.ndarray]]:
    out: dict[int, list[np.ndarray]] = {}
    for c in range(1, num_classes):
        binary = (mask == c).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out[c] = list(contours)
    return out


def compute_areas(mask: np.ndarray, num_classes: int) -> dict[int, int]:
    return {c: int((mask == c).sum()) for c in range(num_classes)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/figures/infer")
    parser.add_argument("--focus-class", type=int, default=3, help="Class for the heatmap (default 3 = LA)")
    args = parser.parse_args()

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

    raw = load_image(args.image)
    img_n = zscore(raw)
    img_t = torch.from_numpy(img_n).float().unsqueeze(0)             # (1, H, W)
    img_t = resize_image(img_t, image_size).unsqueeze(0).to(device)  # (1, 1, S, S)

    with torch.no_grad():
        logits = model(img_t)
        probs = torch.softmax(logits, dim=1).cpu()
        pred = logits.argmax(dim=1).cpu()

    pred_np = pred.squeeze(0).numpy()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(args.image).stem.replace(".nii", "")

    save_overlay_figure(
        image=img_t.squeeze(0).cpu(),
        gt_mask=torch.zeros_like(pred.squeeze(0)),
        pred_mask=pred.squeeze(0),
        out_path=out_dir / f"overlay_{tag}.png",
        title=tag,
    )
    save_heatmap_figure(
        image=img_t.squeeze(0).cpu(),
        probs=probs.squeeze(0),
        class_index=args.focus_class,
        out_path=out_dir / f"heatmap_class{args.focus_class}_{tag}.png",
        title=f"{tag} — P(class={args.focus_class})",
    )

    contours = find_contours_per_class(pred_np, num_classes)
    areas = compute_areas(pred_np, num_classes)

    summary = {
        "image": str(args.image),
        "checkpoint": str(args.checkpoint),
        "image_size": image_size,
        "num_classes": num_classes,
        "areas_pixels": areas,
        "contours_count": {c: len(v) for c, v in contours.items()},
        "focus_class_mean_prob": float(probs[0, args.focus_class].mean().item()),
    }
    summary_path = out_dir / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[infer] outputs saved under {out_dir}")


if __name__ == "__main__":
    main()
