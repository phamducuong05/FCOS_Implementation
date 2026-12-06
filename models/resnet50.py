"""ResNet-50 backbone built from scratch, with optional ImageNet weights."""

from torch import nn


class Bottleneck(nn.Module):
    """Residual block whose final output has out_channels channels.

    The two inner convolutions use out_channels // 4 channels. As in
    torchvision ResNet V1.5, spatial downsampling happens in the 3x3 conv.
    Supply a downsample module when the shortcut needs to change shape.
    """

    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        if out_channels <= 0 or out_channels % self.expansion != 0:
            raise ValueError("out_channels must be positive and divisible by 4")
        mid_channels = out_channels // self.expansion

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu(out)


class ResNet50(nn.Module):
    """Return C3/C4/C5 features for an FCOS feature pyramid.

    Input: a normalized, padded tensor [N, 3, H, W].
    Output: a dict with keys c3, c4, c5, containing 512, 1024, 2048
    channels at strides 8, 16, 32. No normalization is applied here.

    Set pretrained=True to load torchvision's ImageNet V1 weights.
    They are downloaded if absent from the torch cache. Use freeze_bn=True to
    keep all BatchNorm2d layers frozen in eval mode (important for small batch
    sizes), and freeze_stages (0..5) to freeze early stages (2 freezes stem
    conv1/bn1 and layer1 while fine-tuning layer2..layer4).
    """

    def __init__(self, pretrained=False, progress=True, *, freeze_bn=False, freeze_stages=0):
        super().__init__()
        if not isinstance(freeze_bn, bool):
            raise ValueError("freeze_bn must be a boolean")
        if isinstance(freeze_stages, bool) or not isinstance(freeze_stages, int) or not 0 <= freeze_stages <= 5:
            raise ValueError("freeze_stages must be an integer in [0, 5]")
        self.freeze_bn = freeze_bn
        self.freeze_stages = freeze_stages
        self.in_channels = 64

        # Stem: reduce spatial resolution by a factor of four.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # out_channels denotes the final channel count, not the bottleneck width.
        self.layer1 = self._make_layer(out_channels=256, blocks=3, stride=1)
        self.layer2 = self._make_layer(out_channels=512, blocks=4, stride=2)
        self.layer3 = self._make_layer(out_channels=1024, blocks=6, stride=2)
        self.layer4 = self._make_layer(out_channels=2048, blocks=3, stride=2)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        if pretrained:
            self.load_pretrained(progress=progress)
        self._freeze_parameters()
        self._apply_eval_to_frozen()

    def _frozen_stage_modules(self):
        stages = (
            (self.conv1, self.bn1),
            (self.layer1,),
            (self.layer2,),
            (self.layer3,),
            (self.layer4,),
        )
        return [module for stage in stages[:self.freeze_stages] for module in stage]

    def _freeze_parameters(self):
        for module in self._frozen_stage_modules():
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        if self.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)

    def _apply_eval_to_frozen(self):
        for module in self._frozen_stage_modules():
            module.eval()
        if self.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._apply_eval_to_frozen()
        return self

    def _make_layer(self, out_channels, blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        # Only the first block can change channel count or spatial resolution.
        layers = [Bottleneck(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def load_pretrained(self, progress=True):
        """Load every backbone parameter and BN buffer; discard only the FC head."""
        from torchvision.models import ResNet50_Weights

        state_dict = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(
            progress=progress, check_hash=True
        )
        state_dict.pop("fc.weight")
        state_dict.pop("fc.bias")
        self.load_state_dict(state_dict, strict=True)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"c3": c3, "c4": c4, "c5": c5}
