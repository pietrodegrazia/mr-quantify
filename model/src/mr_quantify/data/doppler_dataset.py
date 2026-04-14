"""PyTorch Dataset for Stage-2 Doppler jet segmentation.

Takes RGB(A) echocardiographic Doppler screenshots paired with LabelMe
polygon annotations and produces ``(image_tensor[3,H,W], mask_tensor[1,H,W])``
tensors ready for the binary MONAI U-Net configured in
:func:`mr_quantify.models.build_doppler_unet`.

Mirrors the mitral-ai-tcc POC preprocessing so the original reference
checkpoint can be loaded as-is:

    * RGBA -> RGB (drop alpha)
    * intensity scaled to ``[0, 1]``
    * resize to 512x512 (bilinear for image, nearest for mask)
    * pad to a multiple of 32 (no-op at 512 but kept for parity)

The labels file is expected to be a LabelMe JSON sitting next to the PNG,
with one or more ``polygon`` shapes tagged ``label == "jet"`` (we rasterize
all of them into a single binary mask).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DOPPLER_JET_LABEL = "jet"


@dataclass(frozen=True)
class DopplerSample:
    name: str
    image_path: Path
    label_path: Path | None  # None for unlabeled test screenshots


def _enumerate_pairs(image_dir: Path) -> list[DopplerSample]:
    samples: list[DopplerSample] = []
    for img in sorted(image_dir.glob("*.png")):
        if img.name.endswith("_mask.png"):
            continue
        lbl = img.with_suffix(".json")
        samples.append(
            DopplerSample(
                name=img.stem,
                image_path=img,
                label_path=lbl if lbl.exists() else None,
            )
        )
    if not samples:
        raise RuntimeError(f"No PNGs found under {image_dir}")
    return samples


def _rasterize_labelme(label_path: Path, height: int, width: int) -> np.ndarray:
    """Build a binary (H, W) uint8 mask from LabelMe polygon annotations."""
    data = json.loads(label_path.read_text())
    mask = np.zeros((height, width), dtype=np.uint8)
    for shape in data.get("shapes", []):
        if (shape.get("label") or "").strip() != DOPPLER_JET_LABEL:
            continue
        if shape.get("shape_type") != "polygon":
            continue
        pts = np.asarray(shape.get("points", []), dtype=np.float32)
        if pts.shape[0] < 3:
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [pts.round().astype(np.int32)], color=1)
    return mask


def _load_rgb(image_path: Path) -> np.ndarray:
    """Read PNG/JPG and return an (H, W, 3) uint8 RGB array (drop alpha)."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(image_path)
    if raw.ndim == 2:
        rgb = np.stack([raw, raw, raw], axis=-1)
    elif raw.shape[2] == 4:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    return rgb


def _resize_image(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinear resize for RGB image. Input: (3, H, W). Output: (3, size, size)."""
    return F.interpolate(
        tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


def _resize_mask(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Nearest resize for binary mask. Input: (H, W) long. Output: (size, size) long."""
    out = F.interpolate(
        tensor.unsqueeze(0).unsqueeze(0).float(),
        size=(size, size),
        mode="nearest",
    )
    return out.squeeze(0).squeeze(0).long()


class DopplerJetDataset(Dataset):
    """Per-screenshot dataset for Stage-2 jet segmentation.

    Returns ``(image_tensor[3,H,W] in [0,1], mask_tensor[1,H,W] in {0,1}, meta)``.
    For unlabeled samples the mask is a zero tensor and ``meta["has_label"]`` is
    ``False``.
    """

    def __init__(
        self,
        samples: Iterable[DopplerSample] | None = None,
        *,
        image_dir: str | Path | None = None,
        image_size: int = 512,
    ) -> None:
        if samples is None:
            if image_dir is None:
                raise ValueError("Provide either samples or image_dir")
            samples = _enumerate_pairs(Path(image_dir))
        self.samples = list(samples)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        s = self.samples[idx]
        rgb = _load_rgb(s.image_path)
        h, w = rgb.shape[:2]

        img = rgb.astype(np.float32) / 255.0
        img_t = torch.from_numpy(img).permute(2, 0, 1).float()        # (3, H, W)
        img_t = _resize_image(img_t, self.image_size)                 # (3, S, S)

        if s.label_path is not None:
            mask_native = _rasterize_labelme(s.label_path, h, w)
            msk_t = torch.from_numpy(mask_native.astype(np.int64))
            msk_t = _resize_mask(msk_t, self.image_size).unsqueeze(0)
            has_label = True
        else:
            msk_t = torch.zeros(1, self.image_size, self.image_size, dtype=torch.long)
            has_label = False

        meta = {
            "name": s.name,
            "image_path": str(s.image_path),
            "label_path": str(s.label_path) if s.label_path else "",
            "native_h": h,
            "native_w": w,
            "has_label": has_label,
        }
        return img_t, msk_t, meta


def build_doppler_loader(
    image_dir: str | Path,
    image_size: int = 512,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    ds = DopplerJetDataset(image_dir=image_dir, image_size=image_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )
