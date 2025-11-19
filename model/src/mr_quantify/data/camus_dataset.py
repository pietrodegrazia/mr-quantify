"""PyTorch Dataset for CAMUS apical 4-chamber static frames (ED + ES).

Reads the NIfTI files distributed with CAMUS_public, applies preprocessing
(z-score, resize to image_size), optionally applies augmentation, and returns
(image_tensor[1,H,W], mask_tensor[H,W]) ready for a multi-class U-Net.

Mask labels in CAMUS:
    0 = background
    1 = LV endocardium
    2 = LV myocardium
    3 = left atrium (LA)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .splits import PatientSplits, load_split
from .transforms import (
    AugmentationConfig,
    random_affine,
    random_brightness,
    resize_image,
    resize_mask,
    zscore,
)


@dataclass(frozen=True)
class CAMUSSample:
    patient: str
    view: str
    frame: str
    image_path: Path
    mask_path: Path


def _enumerate_samples(
    camus_root: Path,
    patients: Iterable[str],
    view: str,
    frames: Iterable[str],
) -> list[CAMUSSample]:
    base = camus_root / "database_nifti"
    out: list[CAMUSSample] = []
    for pid in patients:
        pdir = base / pid
        for frame in frames:
            img = pdir / f"{pid}_{view}_{frame}.nii.gz"
            msk = pdir / f"{pid}_{view}_{frame}_gt.nii.gz"
            if img.exists() and msk.exists():
                out.append(CAMUSSample(pid, view, frame, img, msk))
    return out


def _load_nifti_2d(path: Path) -> np.ndarray:
    """Load a 2D NIfTI image and return a (H, W) numpy array."""
    arr = nib.load(str(path)).get_fdata()
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    return arr


class CAMUSDataset(Dataset):
    def __init__(
        self,
        camus_root: str | Path,
        patients: Iterable[str],
        view: str = "4CH",
        frames: Iterable[str] = ("ED", "ES"),
        image_size: int = 512,
        augmentation: AugmentationConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.camus_root = Path(camus_root)
        self.image_size = image_size
        self.augmentation = augmentation or AugmentationConfig(enabled=False)
        self.samples = _enumerate_samples(self.camus_root, patients, view, frames)
        if not self.samples:
            raise RuntimeError(f"No CAMUS samples found under {self.camus_root}")
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        s = self.samples[idx]
        img = _load_nifti_2d(s.image_path)
        msk = _load_nifti_2d(s.mask_path)

        img = zscore(img)
        img_t = torch.from_numpy(img).float().unsqueeze(0)            # (1, H, W)
        msk_t = torch.from_numpy(msk).long()                          # (H, W)

        img_t = resize_image(img_t, self.image_size)
        msk_t = resize_mask(msk_t, self.image_size)

        if self.augmentation.enabled:
            img_t, msk_t = random_affine(img_t, msk_t, self.augmentation, self._rng)
            img_t = random_brightness(img_t, self.augmentation, self._rng)

        meta = {"patient": s.patient, "view": s.view, "frame": s.frame}
        return img_t, msk_t, meta


def build_dataloaders(
    camus_root: str | Path,
    splits: PatientSplits | None = None,
    view: str = "4CH",
    frames: Iterable[str] = ("ED", "ES"),
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 2,
    augmentation: AugmentationConfig | None = None,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test loaders using the official CAMUS split."""
    splits = splits or load_split(camus_root)
    aug_train = augmentation if augmentation is not None else AugmentationConfig()
    aug_eval = AugmentationConfig(enabled=False)

    ds_train = CAMUSDataset(camus_root, splits.train, view, frames, image_size, aug_train, seed)
    ds_val = CAMUSDataset(camus_root, splits.val, view, frames, image_size, aug_eval, seed)
    ds_test = CAMUSDataset(camus_root, splits.test, view, frames, image_size, aug_eval, seed)

    dl_kwargs = dict(num_workers=num_workers, pin_memory=False)
    train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, **dl_kwargs)
    val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, **dl_kwargs)
    test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, **dl_kwargs)
    return train, val, test
