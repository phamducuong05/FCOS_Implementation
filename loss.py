"""Separate FCOS losses and their connection to head outputs and assigned targets."""

import torch
from torch import nn
from torch.nn import functional as F


LEVEL_NAMES = ("p3", "p4", "p5", "p6", "p7")


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Return elementwise focal loss for logits and same-shaped binary targets.

    This function does not reduce the result or apply assignment masks.
    BCEWithLogits avoids taking log(sigmoid(logits)) explicitly.
    """
    logits = logits.float()
    targets = targets.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    p_t = targets * probability + (1 - targets) * (1 - probability)
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    return alpha_t * (1 - p_t).pow(gamma) * bce


def classification_loss(logits, labels, alpha=0.25, gamma=2.0):
    """Focal loss for [B, P, C] logits and [B, P] integer labels.

    Labels 1..C select foreground channels 0..C-1, 0 means background,
    and -1 is ignored. Normalize by positive points, with a minimum of 1.
    """
    # Remove padding before computing loss. Background remains valid supervision.
    valid = labels >= 0
    valid_logits = logits[valid].float()
    valid_labels = labels[valid]

    # Background has an all-zero vector; a positive has one target channel set to 1.
    binary_targets = torch.zeros_like(valid_logits)
    positive_rows = (valid_labels > 0).nonzero(as_tuple=True)[0]
    binary_targets[positive_rows, valid_labels[positive_rows] - 1] = 1

    normalizer = (labels > 0).sum().clamp_min(1)
    return sigmoid_focal_loss(valid_logits, binary_targets, alpha, gamma).sum() / normalizer


def giou_loss_ltrb(prediction, target, eps=1e-7):
    """Return [N] GIoU losses for positive [N, 4] (l, t, r, b) boxes.

    Each predicted box and its target share the SAME reference point and
    have positive distances. Translation cancels, so explicit xyxy coordinates
    are unnecessary. This helper expects positives, not background placeholders.
    """
    prediction, target = prediction.float(), target.float()
    pl, pt, pr, pb = prediction.unbind(dim=-1)
    tl, tt, tr, tb = target.unbind(dim=-1)
    pred_area = (pl + pr) * (pt + pb)
    target_area = (tl + tr) * (tt + tb)

    # Both boxes contain their reference point, so their intersection width
    # is min(left distances) + min(right distances), likewise for height.
    intersection = (torch.minimum(pl, tl) + torch.minimum(pr, tr)) * (
        torch.minimum(pt, tt) + torch.minimum(pb, tb)
    )
    union = pred_area + target_area - intersection
    enclosing_area = (torch.maximum(pl, tl) + torch.maximum(pr, tr)) * (
        torch.maximum(pt, tt) + torch.maximum(pb, tb)
    )
    iou = intersection / union.clamp_min(eps)
    giou = iou - (enclosing_area - union) / enclosing_area.clamp_min(eps)
    return 1 - giou


def regression_loss(prediction, target, centerness_target, positive_mask):
    """Centerness-weighted GIoU, computed ONLY on positive [B, P, 4] boxes."""
    # Filter BEFORE box arithmetic: zero placeholders are not valid GT boxes.
    prediction = prediction[positive_mask]
    target = target[positive_mask]
    weights = centerness_target[positive_mask].float()
    losses = giou_loss_ltrb(prediction, target)

    # Empty sums produce a differentiable zero when there are no positives.
    return (losses * weights).sum() / weights.sum().clamp_min(1e-7)


def centerness_loss(logits, targets, positive_mask):
    """BCEWithLogits on positive [B, P] locations, normalized by positive count."""
    # Pass raw logits to BCEWithLogits; do not sigmoid them beforehand.
    loss = F.binary_cross_entropy_with_logits(
        logits[positive_mask].float(), targets[positive_mask].float(), reduction="sum"
    )
    return loss / positive_mask.sum().clamp_min(1)


def flatten_predictions(predictions):
    """Convert the head's three P3-P7 dictionaries to [B,P,C], [B,P,4], [B,P]."""
    classification, regression, centerness = predictions
    batch_size, num_classes = classification["p3"].shape[:2]
    flat_classification, flat_regression, flat_centerness = [], [], []
    for name in LEVEL_NAMES:
        cls, box, ctr = classification[name], regression[name], centerness[name]
        if cls.ndim != 4 or cls.shape[:2] != (batch_size, num_classes):
            raise ValueError("classification levels must have shape [B, C, H, W]")
        height, width = cls.shape[-2:]
        if box.shape != (batch_size, 4, height, width) or ctr.shape != (batch_size, 1, height, width):
            raise ValueError("regression and centerness must match each classification level")

        # Move channels LAST before flattening: traverse rows/columns in the
        # same order as generate_points, then concatenate P3 through P7.
        flat_classification.append(cls.permute(0, 2, 3, 1).reshape(batch_size, -1, num_classes))
        flat_regression.append(box.permute(0, 2, 3, 1).reshape(batch_size, -1, 4))
        flat_centerness.append(ctr.permute(0, 2, 3, 1).reshape(batch_size, -1))
    return (
        torch.cat(flat_classification, dim=1),
        torch.cat(flat_regression, dim=1),
        torch.cat(flat_centerness, dim=1),
    )


class FCOSLoss(nn.Module):
    """Compute three scalar losses from FCOSHead output and TargetAssigner output.

    Usage: losses = FCOSLoss()(head(features), assigned_targets)
    Sum losses.values() for the total loss, then call backward on that sum.
    All three loss weights are 1. Normalization is local to this batch;
    distributed multi-process normalization is not implemented here.
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        if not 0 <= alpha <= 1 or gamma < 0:
            raise ValueError("alpha must be in [0, 1] and gamma must be nonnegative")
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions, assigned_targets):
        classification, regression, centerness = flatten_predictions(predictions)
        labels = assigned_targets["labels"]
        positive_mask = assigned_targets["positive_mask"]
        target_regression = assigned_targets["regression"]
        target_centerness = assigned_targets["centerness"]

        # Matching total length alone is insufficient if points moved between levels.
        counts = tuple(predictions[0][name].shape[-2] * predictions[0][name].shape[-1] for name in LEVEL_NAMES)
        if counts != tuple(assigned_targets["num_points_per_level"]):
            raise ValueError("prediction level sizes must match target assignment")
        if labels.shape != classification.shape[:2] or labels.dtype != torch.int64:
            raise ValueError("labels must be int64 [B, P] matching predictions")
        if target_regression.shape != regression.shape or target_centerness.shape != centerness.shape:
            raise ValueError("regression and centerness targets must match prediction shapes")
        if (labels < -1).any() or (labels > classification.shape[-1]).any():
            raise ValueError("labels must be -1 (ignore), 0 (background), or 1..C")
        if positive_mask.dtype != torch.bool or not torch.equal(positive_mask, labels > 0):
            raise ValueError("positive_mask must equal labels > 0")

        return {
            "classification": classification_loss(classification, labels, self.alpha, self.gamma),
            "regression": regression_loss(regression, target_regression, target_centerness, positive_mask),
            "centerness": centerness_loss(centerness, target_centerness, positive_mask),
        }
