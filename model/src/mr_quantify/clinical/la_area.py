"""Left atrium area from a multi-class segmentation mask.

Bonus inference (1) of the plan: LA enlargement is itself a clinical marker
of chronic mitral regurgitation severity, and the LA area is the denominator
of the Regurgitant Fraction used for severity classification (Liu et al. 2024,
cited as §3.2 of the article).
"""
from __future__ import annotations

import numpy as np

LA_CLASS = 3


def la_area_pixels(mask: np.ndarray) -> int:
    return int((mask == LA_CLASS).sum())


def la_area_cm2(mask: np.ndarray, pixel_spacing_mm: tuple[float, float]) -> float:
    """Convert pixel area to cm² using the NIfTI spacing (mm/pixel)."""
    px = la_area_pixels(mask)
    sx, sy = pixel_spacing_mm
    return float(px * sx * sy / 100.0)
