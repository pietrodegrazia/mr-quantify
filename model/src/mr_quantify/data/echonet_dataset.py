"""PyTorch Dataset for EchoNet-Dynamic apical 4-chamber labeled frames.

EchoNet-Dynamic ships 10 030 AVI clips (112x112 grayscale) plus two CSVs:
    FileList.csv       — one row per video: EF, ESV, EDV, FPS, Split.
    VolumeTracings.csv — 21 rows per labeled frame, 2 frames per video.
                         Row 1 is the long axis (apex to mitral midpoint).
                         Rows 2-21 are 20 short-axis chords (Simpson's method).
                         Endpoints of those 20 chords form the closed LV-endo
                         polygon used as ground truth.

This dataset returns frames preprocessed identically to CAMUSDataset (z-score,
resize to image_size), plus the rasterized LV-endo mask labeled as class 1 — so
a CAMUS-trained checkpoint can be evaluated zero-shot, comparing only the
LV-endo channel (the single class EchoNet annotates).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .transforms import resize_image, resize_mask, zscore

ECHONET_LV_CLASS = 1  # matches CAMUS class index for LV endocardium


def pad_to_square(arr: np.ndarray, target_size: int, fill: int = 0) -> np.ndarray:
    """Center-pad a 2D array with `fill` to (target_size, target_size).

    Used by the letterbox experiment to mimic CAMUS's black-surround framing:
    EchoNet's native 112x112 is padded into a larger black canvas before the
    standard z-score + resize, so the anatomy occupies a CAMUS-like fraction
    of the network's input.
    """
    h, w = arr.shape[:2]
    if h > target_size or w > target_size:
        raise ValueError(
            f"pad_to_square target_size {target_size} smaller than input ({h},{w})"
        )
    pad_top = (target_size - h) // 2
    pad_bottom = target_size - h - pad_top
    pad_left = (target_size - w) // 2
    pad_right = target_size - w - pad_left
    return np.pad(
        arr,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=fill,
    )


@dataclass(frozen=True)
class EchoNetSample:
    filename: str          # e.g. "0X100009310A3BD7FC"
    frame_index: int       # frame number in the AVI
    phase: str             # "ED" or "ES" (assigned by area)
    video_path: Path
    tracings: np.ndarray   # (21, 4) rows of (x1, y1, x2, y2)
    ef_gt: float
    esv_gt: float
    edv_gt: float
    split: str
    fps: float
    native_h: int
    native_w: int


def _polygon_from_tracings(tracings: np.ndarray, height: int, width: int) -> np.ndarray:
    """Rasterize the 20 short-axis chord endpoints into a binary LV mask.

    Mirrors the polygon construction used in EchoNet's reference code:
    walk the left endpoints of chords 2..21 from apex to base, then the right
    endpoints from base to apex, closing the polygon.

    Returns a uint8 (H, W) mask with values in {0, 1}.
    """
    if tracings.shape[0] < 3:
        return np.zeros((height, width), dtype=np.uint8)
    # Drop the long-axis row (index 0); keep only short-axis chords.
    chords = tracings[1:]
    x1, y1, x2, y2 = chords[:, 0], chords[:, 1], chords[:, 2], chords[:, 3]
    xs = np.concatenate((x1, x2[::-1]))
    ys = np.concatenate((y1, y2[::-1]))
    poly = np.stack((xs, ys), axis=1).astype(np.float32)
    # Clip to image bounds so cv2.fillPoly never reads out-of-bounds.
    poly[:, 0] = np.clip(poly[:, 0], 0, width - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [poly.round().astype(np.int32)], color=1)
    return mask


def _read_video_frame(video_path: Path, frame_index: int) -> np.ndarray:
    """Read a single frame from an AVI and return a grayscale (H, W) uint8 array."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            # Fallback: linear scan. Some codecs ignore CAP_PROP_POS_FRAMES.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            for _ in range(frame_index + 1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not seek to frame {frame_index} in {video_path}"
                    )
    finally:
        cap.release()
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _classify_phase(area_by_frame: dict[int, int]) -> dict[int, str]:
    """Among the two labeled frames per video, the larger LV area is ED."""
    if len(area_by_frame) != 2:
        return {f: "?" for f in area_by_frame}
    a, b = sorted(area_by_frame.keys())
    return (
        {a: "ED", b: "ES"} if area_by_frame[a] >= area_by_frame[b] else {a: "ES", b: "ED"}
    )


def enumerate_samples(
    echonet_root: str | Path,
    splits: Iterable[str] = ("TEST",),
) -> list[EchoNetSample]:
    """Build the list of labeled frames in the requested splits."""
    root = Path(echonet_root)
    file_list = pd.read_csv(root / "FileList.csv")
    tracings = pd.read_csv(root / "VolumeTracings.csv")

    wanted_splits = {s.upper() for s in splits}
    file_list = file_list[file_list["Split"].str.upper().isin(wanted_splits)]
    if file_list.empty:
        raise RuntimeError(f"No EchoNet videos found for splits {wanted_splits}")

    # Strip the ".avi" suffix from tracings.FileName to align with FileList.
    tracings = tracings.copy()
    tracings["Stem"] = tracings["FileName"].str.replace(r"\.avi$", "", regex=True)

    samples: list[EchoNetSample] = []
    grouped = tracings.groupby("Stem")
    for _, meta in file_list.iterrows():
        stem = str(meta["FileName"])
        if stem not in grouped.groups:
            continue
        rows = grouped.get_group(stem)
        video_path = root / "Videos" / f"{stem}.avi"
        if not video_path.exists():
            continue
        native_h = int(meta["FrameHeight"])
        native_w = int(meta["FrameWidth"])

        # First pass: per-frame polygon area, used to label ED vs ES.
        per_frame_rows = {f: rows[rows["Frame"] == f] for f in rows["Frame"].unique()}
        area_by_frame: dict[int, int] = {}
        cached_tracings: dict[int, np.ndarray] = {}
        for f, df in per_frame_rows.items():
            tr = df[["X1", "Y1", "X2", "Y2"]].to_numpy(dtype=np.float32)
            cached_tracings[int(f)] = tr
            mask = _polygon_from_tracings(tr, native_h, native_w)
            area_by_frame[int(f)] = int(mask.sum())

        phase_map = _classify_phase(area_by_frame)
        for f, tr in cached_tracings.items():
            samples.append(
                EchoNetSample(
                    filename=stem,
                    frame_index=int(f),
                    phase=phase_map[int(f)],
                    video_path=video_path,
                    tracings=tr,
                    ef_gt=float(meta["EF"]),
                    esv_gt=float(meta["ESV"]),
                    edv_gt=float(meta["EDV"]),
                    split=str(meta["Split"]).upper(),
                    fps=float(meta["FPS"]),
                    native_h=native_h,
                    native_w=native_w,
                )
            )
    if not samples:
        raise RuntimeError("No labeled EchoNet samples produced — check CSV paths.")
    return samples


class EchoNetDataset(Dataset):
    """Per-frame dataset: returns (image_tensor, lv_mask_tensor, meta).

    `image_size` should match the size the Stage-1 checkpoint was trained at
    (512 for the current CAMUS U-Net). The LV mask is upscaled to the same
    grid with nearest-neighbor interpolation so Dice can be computed at the
    network's working resolution, matching how CAMUS Dice is reported.
    """

    def __init__(
        self,
        echonet_root: str | Path,
        image_size: int = 512,
        splits: Iterable[str] = ("TEST",),
        samples: list[EchoNetSample] | None = None,
        pad_ratio: float = 1.0,
        rotate_deg: int = 0,
    ) -> None:
        self.echonet_root = Path(echonet_root)
        self.image_size = image_size
        self.pad_ratio = float(pad_ratio)
        # Number of 90-deg CCW rotations applied to frame + mask before
        # padding / z-score / resize. Use 90 to align EchoNet (apex-up)
        # with CAMUS's stored orientation (apex-left).
        self.rotate_k = (int(rotate_deg) // 90) % 4
        self.samples = samples if samples is not None else enumerate_samples(
            echonet_root, splits=splits
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        s = self.samples[idx]
        frame = _read_video_frame(s.video_path, s.frame_index)
        gt_mask_native = _polygon_from_tracings(s.tracings, s.native_h, s.native_w)

        if self.rotate_k:
            frame = np.rot90(frame, k=self.rotate_k).copy()
            gt_mask_native = np.rot90(gt_mask_native, k=self.rotate_k).copy()

        if self.pad_ratio > 1.0:
            target = int(round(frame.shape[0] * self.pad_ratio))
            frame = pad_to_square(frame, target_size=target, fill=0)
            gt_mask_native = pad_to_square(gt_mask_native, target_size=target, fill=0)

        img_n = zscore(frame.astype(np.float32))
        img_t = torch.from_numpy(img_n).float().unsqueeze(0)            # (1, H, W)
        img_t = resize_image(img_t, self.image_size)

        # GT mask uses class index 1 (LV endo), matching CAMUS.
        msk_t = torch.from_numpy(gt_mask_native.astype(np.int64))
        msk_t = msk_t * ECHONET_LV_CLASS
        msk_t = resize_mask(msk_t, self.image_size)

        meta = {
            "filename": s.filename,
            "frame_index": s.frame_index,
            "phase": s.phase,
            "split": s.split,
            "ef_gt": s.ef_gt,
            "esv_gt": s.esv_gt,
            "edv_gt": s.edv_gt,
            "fps": s.fps,
            "native_h": s.native_h,
            "native_w": s.native_w,
        }
        return img_t, msk_t, meta


def build_echonet_loader(
    echonet_root: str | Path,
    image_size: int = 512,
    splits: Iterable[str] = ("TEST",),
    batch_size: int = 8,
    num_workers: int = 0,
) -> DataLoader:
    ds = EchoNetDataset(echonet_root=echonet_root, image_size=image_size, splits=splits)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
