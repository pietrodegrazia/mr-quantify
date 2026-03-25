"""Plotting helpers for overlays and probability heatmaps.

These produce the Section 6 figures of the TCC. Output is saved as PNG by default.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

CLASS_COLORS = {
    1: (1.0, 0.0, 0.0),   # LV endocardium - red
    2: (0.0, 1.0, 0.0),   # LV myocardium - green
    3: (0.0, 0.4, 1.0),   # left atrium - blue
}


def _to_numpy_image(image: torch.Tensor) -> np.ndarray:
    """Image (1, H, W) -> (H, W) in [0, 1]."""
    arr = image.squeeze().cpu().numpy().astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def overlay_mask(
    image: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.35,
) -> np.ndarray:
    base = _to_numpy_image(image)
    rgb = np.stack([base, base, base], axis=-1)
    m = mask.squeeze().cpu().numpy()
    for cls, color in CLASS_COLORS.items():
        sel = m == cls
        for c in range(3):
            rgb[..., c] = np.where(sel, (1 - alpha) * rgb[..., c] + alpha * color[c], rgb[..., c])
    return rgb.clip(0.0, 1.0)


def save_overlay_figure(
    image: torch.Tensor,
    gt_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    out_path: str | Path,
    title: str = "",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(_to_numpy_image(image), cmap="gray")
    axes[0].set_title("input")
    axes[1].imshow(overlay_mask(image, gt_mask))
    axes[1].set_title("ground truth")
    axes[2].imshow(overlay_mask(image, pred_mask))
    axes[2].set_title("prediction")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_heatmap_figure(
    image: torch.Tensor,
    probs: torch.Tensor,
    class_index: int,
    out_path: str | Path,
    title: str = "",
) -> None:
    """probs shape: (C, H, W) softmax probabilities for a single sample."""
    base = _to_numpy_image(image)
    p = probs[class_index].cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(base, cmap="gray")
    axes[0].set_title("input")
    axes[1].imshow(base, cmap="gray")
    axes[1].imshow(p, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(f"P(class={class_index})")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
