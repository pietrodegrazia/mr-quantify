"""Image/mask preprocessing and augmentation transforms.

Implements the preprocessing pipeline described in §4.3 of the article:
z-score normalization, resize to 512x512 (bilinear for image, nearest for mask),
and channel-first tensorization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def zscore(image: np.ndarray) -> np.ndarray:
    """Per-image z-score normalization. Robust to all-zero inputs."""
    image = image.astype(np.float32)
    mean = image.mean()
    std = image.std()
    if std < 1e-6:
        return image - mean
    return (image - mean) / std


def resize_image(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinear resize for grayscale image. Input shape: (1, H, W). Output: (1, size, size)."""
    return F.interpolate(tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)


def resize_mask(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Nearest-neighbor resize for label mask. Input: (H, W) long. Output: (size, size) long."""
    out = F.interpolate(
        tensor.unsqueeze(0).unsqueeze(0).float(),
        size=(size, size),
        mode="nearest",
    )
    return out.squeeze(0).squeeze(0).long()


@dataclass
class AugmentationConfig:
    rotation_deg: float = 10.0
    zoom_min: float = 0.9
    zoom_max: float = 1.1
    brightness: float = 0.1
    enabled: bool = True


def _affine_grid(
    size: int,
    angle_deg: float,
    zoom: float,
    device: torch.device,
) -> torch.Tensor:
    angle = float(np.deg2rad(angle_deg))
    cos, sin = np.cos(angle), np.sin(angle)
    inv_zoom = 1.0 / zoom
    theta = torch.tensor(
        [
            [cos * inv_zoom, -sin * inv_zoom, 0.0],
            [sin * inv_zoom, cos * inv_zoom, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    return F.affine_grid(theta, [1, 1, size, size], align_corners=False)


def random_affine(
    image: torch.Tensor,
    mask: torch.Tensor,
    cfg: AugmentationConfig,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply matched random rotation + zoom to image and mask. Image shape (1,H,W); mask (H,W)."""
    if not cfg.enabled:
        return image, mask
    angle = rng.uniform(-cfg.rotation_deg, cfg.rotation_deg)
    zoom = rng.uniform(cfg.zoom_min, cfg.zoom_max)
    h = image.shape[-1]
    grid = _affine_grid(h, angle, zoom, image.device)
    img_out = F.grid_sample(image.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
    mask_out = F.grid_sample(
        mask.unsqueeze(0).unsqueeze(0).float(),
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(0).squeeze(0).long()
    return img_out, mask_out


def random_brightness(
    image: torch.Tensor,
    cfg: AugmentationConfig,
    rng: np.random.Generator,
) -> torch.Tensor:
    if not cfg.enabled or cfg.brightness <= 0:
        return image
    delta = float(rng.uniform(-cfg.brightness, cfg.brightness))
    return image + delta
