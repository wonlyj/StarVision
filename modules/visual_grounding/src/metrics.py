"""Bounding-box metrics for visual grounding."""

from __future__ import annotations

from typing import Dict

import torch


def aligned_box_iou(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compute IoU for aligned xyxy box pairs."""
    if predicted.shape != target.shape or predicted.shape[-1] != 4:
        raise ValueError("predicted and target must have matching [..., 4] shape")
    top_left = torch.maximum(predicted[..., :2], target[..., :2])
    bottom_right = torch.minimum(predicted[..., 2:], target[..., 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0.0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    predicted_size = (predicted[..., 2:] - predicted[..., :2]).clamp_min(0.0)
    target_size = (target[..., 2:] - target[..., :2]).clamp_min(0.0)
    predicted_area = predicted_size[..., 0] * predicted_size[..., 1]
    target_area = target_size[..., 0] * target_size[..., 1]
    union = predicted_area + target_area - intersection
    return intersection / union.clamp_min(torch.finfo(predicted.dtype).eps)


def generalized_box_iou_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return mean aligned generalized-IoU loss."""
    iou = aligned_box_iou(predicted, target)
    enclosing_top_left = torch.minimum(
        predicted[..., :2],
        target[..., :2],
    )
    enclosing_bottom_right = torch.maximum(
        predicted[..., 2:],
        target[..., 2:],
    )
    enclosing_size = (
        enclosing_bottom_right - enclosing_top_left
    ).clamp_min(0.0)
    enclosing_area = enclosing_size[..., 0] * enclosing_size[..., 1]

    predicted_size = (predicted[..., 2:] - predicted[..., :2]).clamp_min(0.0)
    target_size = (target[..., 2:] - target[..., :2]).clamp_min(0.0)
    intersection_size = (
        torch.minimum(predicted[..., 2:], target[..., 2:])
        - torch.maximum(predicted[..., :2], target[..., :2])
    ).clamp_min(0.0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    union = (
        predicted_size[..., 0] * predicted_size[..., 1]
        + target_size[..., 0] * target_size[..., 1]
        - intersection
    )
    giou = iou - (
        enclosing_area - union
    ) / enclosing_area.clamp_min(torch.finfo(predicted.dtype).eps)
    return (1.0 - giou).mean()


class GroundingMetricAccumulator:
    """Accumulate Acc@0.5, Acc@0.7, Mean IoU, and uniqueness accuracy."""

    def __init__(self) -> None:
        self.count = 0
        self.iou_sum = 0.0
        self.acc_05 = 0
        self.acc_07 = 0
        self.unique_correct = 0

    def update(
        self,
        predicted_bbox: torch.Tensor,
        target_bbox: torch.Tensor,
        predicted_unique: torch.Tensor,
        target_unique: torch.Tensor,
    ) -> None:
        ious = aligned_box_iou(
            predicted_bbox.detach().float().cpu(),
            target_bbox.detach().float().cpu(),
        )
        unique = predicted_unique.detach().float().cpu() >= 0.5
        target = target_unique.detach().float().cpu() >= 0.5
        self.count += int(ious.numel())
        self.iou_sum += float(ious.sum().item())
        self.acc_05 += int((ious >= 0.5).sum().item())
        self.acc_07 += int((ious >= 0.7).sum().item())
        self.unique_correct += int((unique == target).sum().item())

    def compute(self) -> Dict[str, float | int]:
        if self.count == 0:
            raise ValueError("No samples were accumulated")
        return {
            "samples": self.count,
            "acc_at_0.5": self.acc_05 / self.count,
            "acc_at_0.7": self.acc_07 / self.count,
            "mean_iou": self.iou_sum / self.count,
            "uniqueness_accuracy": self.unique_correct / self.count,
        }
