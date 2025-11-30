"""Thin wrapper over MONAI's 2D U-Net for CAMUS multi-class segmentation.

Architecture choices follow §4.1 of the article (U-Net) and were instantiated
with channels (32, 64, 128, 256, 512), strides (2,2,2,2), and 2 residual units
per block.
"""
from __future__ import annotations

from typing import Sequence

from monai.networks.nets import UNet


def build_unet(
    num_classes: int = 4,
    channels: Sequence[int] = (32, 64, 128, 256, 512),
    strides: Sequence[int] = (2, 2, 2, 2),
    num_res_units: int = 2,
    dropout: float = 0.1,
) -> UNet:
    return UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=num_classes,
        channels=tuple(channels),
        strides=tuple(strides),
        num_res_units=num_res_units,
        dropout=dropout,
    )


def build_doppler_unet(
    in_channels: int = 3,
    channels: Sequence[int] = (16, 32, 64, 128),
    strides: Sequence[int] = (2, 2, 2),
    num_res_units: int = 0,
) -> UNet:
    """Stage-2 jet-segmentation U-Net.

    Matches the architecture of the original mitral-ai-tcc POC checkpoint
    (RGB input, binary output, plain MONAI UNet without residual units) so
    that the reference weights can be loaded as-is. Keep this separate from
    :func:`build_unet` (which is configured for the CAMUS multi-class Stage 1).
    """
    return UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=1,
        channels=tuple(channels),
        strides=tuple(strides),
        num_res_units=num_res_units,
    )
