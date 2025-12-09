"""Combined Dice + CrossEntropy loss for multi-class segmentation.

The article specifies Dice + BCE for the binary jet-segmentation case (§4.2).
For the multi-class CAMUS POC we use Dice + CrossEntropy as the standard
generalization. The total loss is L_total = w_dice * L_dice + w_ce * L_ce.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss


class DiceCELoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        include_background_in_dice: bool = False,
        smooth: float = 1.0e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice = DiceLoss(
            include_background=include_background_in_dice,
            to_onehot_y=True,
            softmax=True,
            smooth_nr=smooth,
            smooth_dr=smooth,
        )
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """logits: (B, C, H, W); target: (B, H, W) long."""
        target_dice = target.unsqueeze(1)  # (B, 1, H, W) for MONAI DiceLoss
        l_dice = self.dice(logits, target_dice)
        l_ce = self.ce(logits, target)
        total = self.dice_weight * l_dice + self.ce_weight * l_ce
        return total, {"dice": l_dice.detach(), "ce": l_ce.detach()}
