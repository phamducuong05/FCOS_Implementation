"""FCOS prediction head shared across FPN levels P3-P7."""

import math

import torch
from torch import nn
import config


class FCOSHead(nn.Module):
    """Predict class logits, box distances and centerness logits per level.

    Input: a dict p3..p7 with tensors [B, in_channels, H_level, W_level].
    Return: (class_logits, box_regression, centerness_logits), three dicts
    keyed p3..p7. Each level preserves H/W and has C, 4, 1 channels.

    Classification and regression use separate four-layer towers. All five
    levels share the same towers and output convolutions. Only the learned
    scalar before regression exp is specific to each level.

    This version predicts pixel distances with exp(scale * raw_regression),
    matching TargetAssigner's unnormalized (l, t, r, b) targets. Centerness
    uses the classification tower, following the original FCOS arrangement.
    Classification/centerness stay as logits for the future loss functions.
    """

    level_names = ("p3", "p4", "p5", "p6", "p7")

    def __init__(self, in_channels=256, num_classes=None, prior_probability=0.01):
        super().__init__()
        num_classes = config.NUM_CLASSES if num_classes is None else num_classes
        if in_channels <= 0 or in_channels % 32 != 0:
            raise ValueError("in_channels must be positive and divisible by 32 for GroupNorm")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive and exclude background")
        if not 0 < prior_probability < 1:
            raise ValueError("prior_probability must be between 0 and 1")

        self.cls_tower = self._make_tower(in_channels)
        self.box_tower = self._make_tower(in_channels)

        # Each predictor is one convolution; the towers first refine FPN features.
        # All convolutions use stride=1 and padding=1 to preserve spatial size.
        self.cls_logits = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)
        self.box_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        # Five trainable scalars, initialized to 1: one each for P3, P4, P5, P6, P7.
        # These are learned parameters, not the feature map strides.
        self.scales = nn.Parameter(torch.ones(len(self.level_names)))

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        # Start classification with a small foreground probability because most
        # locations are background. sigmoid(this bias) equals prior_probability.
        bias = math.log(prior_probability / (1 - prior_probability))
        nn.init.constant_(self.cls_logits.bias, bias)

    def _make_tower(self, in_channels):
        layers = []
        for _ in range(4):
            layers.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def forward(self, features):
        class_logits = {}
        box_regression = {}
        centerness_logits = {}

        # Reuse the SAME modules at every level; do not create new layers here.
        for index, name in enumerate(self.level_names):
            feature = features[name]
            cls_feature = self.cls_tower(feature)
            box_feature = self.box_tower(feature)

            class_logits[name] = self.cls_logits(cls_feature)
            centerness_logits[name] = self.centerness(cls_feature)

            # exp makes the four (l, t, r, b) predictions positive. Use float32
            # for the scale/exp calculation when convolutions run under AMP.
            raw_regression = self.box_pred(box_feature).float()
            box_regression[name] = torch.exp(self.scales[index] * raw_regression)

        return class_logits, box_regression, centerness_logits
