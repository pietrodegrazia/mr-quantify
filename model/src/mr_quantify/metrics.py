"""Segmentation metrics: per-class Dice, IoU/Jaccard, pixel accuracy.

Implementations are vectorized over the batch and operate on label tensors
(not logits). Use :func:`predict_classes` to convert logits to labels first.
"""
from __future__ import annotations

import torch


def predict_classes(logits: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) logits -> (B, H, W) class indices."""
    return logits.argmax(dim=1)


def _confusion_per_class(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (intersection, pred_sum, target_sum) tensors of shape (num_classes,) summed over batch."""
    inter = torch.zeros(num_classes, device=pred.device)
    psum = torch.zeros(num_classes, device=pred.device)
    tsum = torch.zeros(num_classes, device=pred.device)
    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)
        inter[c] = (p & t).sum()
        psum[c] = p.sum()
        tsum[c] = t.sum()
    return inter, psum, tsum


def dice_per_class(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1.0e-6
) -> torch.Tensor:
    inter, psum, tsum = _confusion_per_class(pred, target, num_classes)
    return (2 * inter + eps) / (psum + tsum + eps)


def iou_per_class(
    pred: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1.0e-6
) -> torch.Tensor:
    inter, psum, tsum = _confusion_per_class(pred, target, num_classes)
    union = psum + tsum - inter
    return (inter + eps) / (union + eps)


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred == target).float().mean()


class MetricAccumulator:
    """Aggregate per-class metrics across batches without growing memory."""

    def __init__(self, num_classes: int, device: torch.device | str = "cpu") -> None:
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.reset()

    def reset(self) -> None:
        z = lambda: torch.zeros(self.num_classes, device=self.device)
        self._inter = z()
        self._psum = z()
        self._tsum = z()
        self._correct = torch.zeros((), device=self.device)
        self._total = torch.zeros((), device=self.device)

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        pred = pred.to(self.device)
        target = target.to(self.device)
        i, p, t = _confusion_per_class(pred, target, self.num_classes)
        self._inter += i
        self._psum += p
        self._tsum += t
        self._correct += (pred == target).sum()
        self._total += target.numel()

    def compute(self, eps: float = 1.0e-6) -> dict:
        dice = (2 * self._inter + eps) / (self._psum + self._tsum + eps)
        union = self._psum + self._tsum - self._inter
        iou = (self._inter + eps) / (union + eps)
        # Mean over foreground classes (exclude background = class 0)
        return {
            "dice_per_class": dice.cpu(),
            "iou_per_class": iou.cpu(),
            "mean_dice_fg": dice[1:].mean().item() if self.num_classes > 1 else dice[0].item(),
            "mean_iou_fg": iou[1:].mean().item() if self.num_classes > 1 else iou[0].item(),
            "pixel_accuracy": (self._correct / self._total.clamp_min(1)).item(),
        }
