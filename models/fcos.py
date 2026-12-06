"""Combine the ResNet-50 backbone, feature pyramid and FCOS prediction head."""

from torch import nn
import config

from .fpn import FPN
from .head import FCOSHead
from .resnet50 import ResNet50


class FCOS(nn.Module):
    """Run the complete feature extraction and prediction path.

    Input: normalized, padded images [B, 3, H, W] from batch_images().
    Return: (predictions, features).
      predictions: the head's (class_logits, box_regression, centerness_logits)
        tuple, each item a dictionary keyed p3 through p7.
      features: FPN tensors p3 through p7, used by TargetAssigner to build grids.

    Both train and eval modes return this same structure. Padding, target
    assignment, loss, box decoding and NMS are handled outside this module.
    pretrained_backbone loads ImageNet weights only into ResNet-50; FPN and
    head start with new weights. Backbone BatchNorm and early stage freezing
    default to config.FREEZE_BACKBONE_BN and config.FREEZE_BACKBONE_STAGES.
    """

    def __init__(self, num_classes=None, pretrained_backbone=False,
                 prior_probability=0.01, progress=True, *,
                 freeze_backbone_bn=None, freeze_backbone_stages=None):
        super().__init__()

        freeze_backbone_bn = (
            config.FREEZE_BACKBONE_BN if freeze_backbone_bn is None else freeze_backbone_bn
        )
        freeze_backbone_stages = (
            config.FREEZE_BACKBONE_STAGES if freeze_backbone_stages is None else freeze_backbone_stages
        )
        # Register all three parts as child modules so parameters(), to(),
        # train(), eval() and state_dict() apply to the complete model.
        self.backbone = ResNet50(
            pretrained=pretrained_backbone,
            progress=progress,
            freeze_bn=freeze_backbone_bn,
            freeze_stages=freeze_backbone_stages,
        )
        self.fpn = FPN()
        self.head = FCOSHead(
            in_channels=self.fpn.out_channels,
            num_classes=config.NUM_CLASSES if num_classes is None else num_classes,
            prior_probability=prior_probability,
        )

    def forward(self, images):
        backbone_features = self.backbone(images)  # C3, C4, C5.
        features = self.fpn(backbone_features)     # P3, P4, P5, P6, P7.
        predictions = self.head(features)         # Three prediction branches.
        return predictions, features
