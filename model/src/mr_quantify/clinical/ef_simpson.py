"""Single-plane Simpson's method for ejection fraction from segmentation.

Bonus inference (2) of the plan: EF feeds the EuroSMR risk score (Hausleiter
et al., cited in the article) for M-TEER candidate selection.

This is a single-plane Simpson approximation using only the apical 4-chamber
view that the POC trains on. For biplane Simpson, both 2CH and 4CH ED+ES
masks are required — left as future work consistent with the article scope.

Algorithm (single-plane Simpson):
    1. Find the LV endocardium mask (class 1).
    2. Find the LV long axis: the line from the apex (farthest endo pixel
       from the centroid of LA) through the centroid of the LV.
    3. Slice the LV perpendicular to the long axis into N equal disks.
    4. Volume = sum_i (pi * (d_i / 2)^2 * h), with d_i the disk diameter.
    5. EF = (V_ED - V_ES) / V_ED.
"""
from __future__ import annotations

import numpy as np

LV_ENDO = 1
LA_CLASS = 3


def _lv_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.where(mask == LV_ENDO)
    if ys.size == 0:
        return None
    return float(ys.mean()), float(xs.mean())


def _la_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.where(mask == LA_CLASS)
    if ys.size == 0:
        return None
    return float(ys.mean()), float(xs.mean())


def _lv_apex(mask: np.ndarray, la_center: tuple[float, float]) -> tuple[float, float] | None:
    ys, xs = np.where(mask == LV_ENDO)
    if ys.size == 0:
        return None
    cy, cx = la_center
    d2 = (ys - cy) ** 2 + (xs - cx) ** 2
    idx = int(np.argmax(d2))
    return float(ys[idx]), float(xs[idx])


def lv_volume_simpson(
    mask: np.ndarray,
    pixel_spacing_mm: tuple[float, float],
    n_disks: int = 20,
) -> float | None:
    """Return LV volume in milliliters from a single-plane mask."""
    lv = mask == LV_ENDO
    if lv.sum() < 50:
        return None

    la_c = _la_centroid(mask)
    if la_c is None:
        return None
    apex = _lv_apex(mask, la_c)
    if apex is None:
        return None

    ay, ax = apex
    ly, lx = la_c

    axis_dy = ay - ly
    axis_dx = ax - lx
    axis_len = float(np.hypot(axis_dy, axis_dx))
    if axis_len < 1e-3:
        return None
    axis_dy /= axis_len
    axis_dx /= axis_len
    perp_dy, perp_dx = -axis_dx, axis_dy

    ys, xs = np.where(lv)
    rel_y = ys - ly
    rel_x = xs - lx
    proj = rel_y * axis_dy + rel_x * axis_dx
    valid = proj >= 0
    if valid.sum() < 50:
        return None
    proj = proj[valid]
    rel_y = rel_y[valid]
    rel_x = rel_x[valid]

    perp = rel_y * perp_dy + rel_x * perp_dx

    long_axis_pixel = float(proj.max())
    if long_axis_pixel < 1e-3:
        return None
    edges = np.linspace(0.0, long_axis_pixel, n_disks + 1)
    sx, sy = pixel_spacing_mm
    iso_pixel_mm = (sx + sy) * 0.5
    h_mm = (long_axis_pixel / n_disks) * iso_pixel_mm

    volume_mm3 = 0.0
    for i in range(n_disks):
        in_disk = (proj >= edges[i]) & (proj < edges[i + 1])
        if not in_disk.any():
            continue
        diam_pixel = float(perp[in_disk].max() - perp[in_disk].min())
        diam_mm = diam_pixel * iso_pixel_mm
        radius_mm = diam_mm * 0.5
        volume_mm3 += float(np.pi) * radius_mm * radius_mm * h_mm
    return volume_mm3 / 1000.0  # mm³ -> mL


def ef_from_masks(
    mask_ed: np.ndarray,
    mask_es: np.ndarray,
    pixel_spacing_mm: tuple[float, float],
    n_disks: int = 20,
) -> dict | None:
    v_ed = lv_volume_simpson(mask_ed, pixel_spacing_mm, n_disks)
    v_es = lv_volume_simpson(mask_es, pixel_spacing_mm, n_disks)
    if v_ed is None or v_es is None or v_ed <= 0:
        return None
    return {
        "lv_edv_ml": v_ed,
        "lv_esv_ml": v_es,
        "lv_sv_ml": v_ed - v_es,
        "lvef_pct": 100.0 * (v_ed - v_es) / v_ed,
    }
