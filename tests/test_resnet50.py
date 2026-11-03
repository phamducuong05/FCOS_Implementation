from pathlib import Path
import unittest

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from models.resnet50 import Bottleneck, ResNet50


class ResNet50Tests(unittest.TestCase):
    def test_bottleneck_shortcuts_and_backward(self):
        for in_channels, out_channels, stride in ((64, 64, 1), (64, 256, 1), (256, 512, 2)):
            with self.subTest(in_channels=in_channels, out_channels=out_channels, stride=stride):
                downsample = None
                if stride != 1 or in_channels != out_channels:
                    downsample = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(out_channels),
                    )
                block = Bottleneck(in_channels, out_channels, stride, downsample)
                image = torch.randn(2, in_channels, 8, 12, requires_grad=True)
                output = block(image)
                self.assertEqual(output.shape, (2, out_channels, 8 // stride, 12 // stride))
                output.square().mean().backward()
                self.assertIsNotNone(image.grad)
                self.assertTrue(torch.isfinite(image.grad).all().item())
                self.assertIsNotNone(block.conv1.weight.grad)
                if downsample is not None:
                    self.assertIsNotNone(downsample[0].weight.grad)

    def test_feature_shapes(self):
        model = ResNet50().eval()
        with torch.no_grad():
            features = model(torch.randn(1, 3, 64, 96))
        self.assertEqual(list(features), ["c3", "c4", "c5"])
        self.assertEqual(features["c3"].shape, (1, 512, 8, 12))
        self.assertEqual(features["c4"].shape, (1, 1024, 4, 6))
        self.assertEqual(features["c5"].shape, (1, 2048, 2, 3))

    def test_cached_pretrained_matches_torchvision(self):
        weights = ResNet50_Weights.IMAGENET1K_V1
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
        if not checkpoint.is_file():
            self.skipTest("ImageNet V1 checkpoint is not cached; no download during tests")

        model = ResNet50(pretrained=True, progress=False).eval()
        reference = resnet50(weights=weights, progress=False).eval()
        reference_state = reference.state_dict()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reference_state[key], rtol=0, atol=0)

        # Odd dimensions also exercise padding and stride rounding.
        image = torch.randn(1, 3, 65, 97)
        with torch.no_grad():
            actual = model(image)
            x = reference.maxpool(reference.relu(reference.bn1(reference.conv1(image))))
            x = reference.layer1(x)
            for key, layer in (("c3", reference.layer2), ("c4", reference.layer3), ("c5", reference.layer4)):
                x = layer(x)
                torch.testing.assert_close(actual[key], x, rtol=0, atol=0)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
