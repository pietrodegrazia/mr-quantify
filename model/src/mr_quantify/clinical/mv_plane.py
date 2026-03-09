"""Locate the mitral valve annular plane from the multi-class mask.

Bonus inference (3): the boundary `myocardium <-> LA` corresponds to the
mitral annulus line. This polyline is the anatomical reference where PISA,
vena contracta, and any future Doppler measurement is anchored. Stage 2 of
the cascade pipeline will use it to constrain jet detection.

Returns the boundary as an ordered polyline of (y, x) coordinates.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

LV_MYO = 2
LA_CLASS = 3


def mv_plane_polyline(mask: np.ndarray, max_points: int = 200) -> np.ndarray:
    """Return the polyline of the myocardium↔LA boundary as (N, 2) array of (y, x).

    The polyline is sorted along its principal axis using PCA so that consecutive
    points are spatially adjacent.
    """
    myo = mask == LV_MYO
    la = mask == LA_CLASS
    if not myo.any() or not la.any():
        return np.empty((0, 2), dtype=np.int32)

    myo_dil = ndimage.binary_dilation(myo, iterations=1)
    la_dil = ndimage.binary_dilation(la, iterations=1)
    interface = myo_dil & la_dil
    ys, xs = np.where(interface)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.int32)

    coords = np.stack([ys, xs], axis=1).astype(np.float32)
    centered = coords - coords.mean(axis=0, keepdims=True)
    cov = np.cov(centered.T)
    if cov.shape == ():
        return coords.astype(np.int32)
    _, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, -1]
    proj = centered @ principal
    order = np.argsort(proj)
    coords = coords[order]
    if coords.shape[0] > max_points:
        idx = np.linspace(0, coords.shape[0] - 1, max_points).astype(int)
        coords = coords[idx]
    return coords.astype(np.int32)
