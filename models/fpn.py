"""Feature pyramid for FCOS, with P6 built directly from backbone C5."""

from torch import nn
from torch.nn import functional as F


class FPN(nn.Module):
    """Turn ResNet C3/C4/C5 into P3/P4/P5/P6/P7.

    Input: a dict with c3, c4, c5 tensors, as returned by ResNet50.
    Output: a dict ordered p3 through p7, all with out_channels channels.
    Their strides relative to the input image are 8, 16, 32, 64, 128.

    Lateral 1x1 convolutions align channel counts. Top-down features are
    merged BEFORE the output 3x3 convolutions. No BN or activation is
    applied to P3-P6; only the input to the P7 convolution uses ReLU.
    """

    def __init__(self, in_channels=(512, 1024, 2048), out_channels=256):
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("in_channels must contain channel counts for C3, C4, C5")
        self.out_channels = out_channels

        self.lateral_convs = nn.ModuleDict({
            name: nn.Conv2d(channels, out_channels, kernel_size=1)
            for name, channels in zip(("c3", "c4", "c5"), in_channels)
        })
        self.output_convs = nn.ModuleDict({
            name: nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for name in ("p3", "p4", "p5")
        })
        self.p6 = nn.Conv2d(in_channels[2], out_channels, kernel_size=3, stride=2, padding=1)
        self.p7 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, a=1)
                nn.init.zeros_(module.bias)

    def forward(self, features):
        c3, c4, c5 = features["c3"], features["c4"], features["c5"]

        # M denotes the intermediate feature used by the top-down path.
        m5 = self.lateral_convs["c5"](c5)
        m4 = self.lateral_convs["c4"](c4) + F.interpolate(
            m5, size=c4.shape[-2:], mode="nearest"
        )
        m3 = self.lateral_convs["c3"](c3) + F.interpolate(
            m4, size=c3.shape[-2:], mode="nearest"
        )

        # Output convolutions preserve spatial size with stride=1, padding=1.
        p3 = self.output_convs["p3"](m3)
        p4 = self.output_convs["p4"](m4)
        p5 = self.output_convs["p5"](m5)
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))

        return {"p3": p3, "p4": p4, "p5": p5, "p6": p6, "p7": p7}
