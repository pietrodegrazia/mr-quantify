"""Stage-2 inference on unlabeled Doppler screenshots.

Mirrors the inference cells from the mitral-ai-tcc POC notebook: probability
heatmap, hard mask (threshold 0.5), red overlay on the input, and the largest
contour area in pixels (the same jet-area metric the POC reported).

Run:
    python -m mr_quantify.doppler_infer \\
        --checkpoint outputs/checkpoints/doppler_poc_reference.pt \\
        --test-dir ../dataset/doppler/test \\
        --reference-checkpoint
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .data.doppler_dataset import DopplerJetDataset
from .doppler_evaluate import _resolve_output_dir
from .models import build_doppler_unet
from .train import pick_device


def _save_artifacts(
    img_t: torch.Tensor, probs: np.ndarray, out_dir: Path, name: str, threshold: float
) -> tuple[int, Path]:
    img_u8 = (img_t.detach().cpu().numpy().transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)
    mask = (probs > threshold).astype(np.uint8)

    red = np.zeros_like(img_u8)
    red[..., 0] = 255  # RGB red
    alpha = 0.45
    overlay = (img_u8 * (1 - alpha) + red * alpha * mask[..., None]).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / f"{name}_overlay.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / f"{name}_mask.png"), mask * 255)
    cv2.imwrite(str(out_dir / f"{name}_prob.png"), (np.clip(probs, 0, 1) * 255).astype(np.uint8))
    heatmap = cv2.applyColorMap((np.clip(probs, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(out_dir / f"{name}_heatmap.png"), heatmap)

    contours, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_area = int(cv2.contourArea(max(contours, key=cv2.contourArea))) if contours else 0
    return largest_area, overlay_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--reference-checkpoint",
        action="store_true",
        help="Set when loading the bare state_dict checkpoint shipped with the POC.",
    )
    args = parser.parse_args()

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

    ds = DopplerJetDataset(image_dir=args.test_dir, image_size=args.image_size)
    out_dir = Path(args.output_dir) if args.output_dir else _resolve_output_dir(args.checkpoint, "doppler_infer")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: list[list] = []
    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc="doppler infer"):
            img_t, _, meta = ds[i]
            logits = model(img_t.unsqueeze(0).to(device))
            probs = torch.sigmoid(logits).cpu().numpy()[0, 0]
            area, overlay_path = _save_artifacts(
                img_t=img_t,
                probs=probs,
                out_dir=out_dir,
                name=meta["name"],
                threshold=args.threshold,
            )
            csv_rows.append([meta["name"], area, str(overlay_path), meta["native_h"], meta["native_w"]])
            print(f"  {meta['name']}: largest jet area (px) = {area}")

    csv_path = out_dir / "infer_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "jet_area_pred_px", "overlay_path", "native_h", "native_w"])
        for r in csv_rows:
            w.writerow(r)
    print(f"[doppler_infer] artifacts under {out_dir}")
    print(f"[doppler_infer] summary table -> {csv_path}")


if __name__ == "__main__":
    main()
