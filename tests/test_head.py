import math
import unittest

import torch

from models.fpn import FPN
from models.head import FCOSHead
from models.resnet50 import ResNet50
from target_assignments import TargetAssigner


def make_features():
    return {
        name: torch.randn(2, 256, height, width)
        for name, (height, width) in zip(
            FCOSHead.level_names, ((9, 13), (5, 7), (3, 4), (2, 2), (1, 1))
        )
    }


class FCOSHeadTests(unittest.TestCase):
    def test_output_shapes_preserve_every_level(self):
        features = make_features()
        # Input dictionary order must not determine the output level order.
        features = dict(reversed(list(features.items())))
        head = FCOSHead()
        with torch.no_grad():
            classification, regression, centerness = head(features)

        for branch, channels in ((classification, 80), (regression, 4), (centerness, 1)):
            self.assertEqual(tuple(branch), head.level_names)
            for name in head.level_names:
                self.assertEqual(branch[name].shape, (2, channels, *features[name].shape[-2:]))
                self.assertTrue(torch.isfinite(branch[name]).all().item())
        for distances in regression.values():
            self.assertTrue((distances > 0).all().item())

    def test_zero_features_have_initial_prior_and_raw_centerness_logits(self):
        head = FCOSHead(prior_probability=0.01)
        features = {name: torch.zeros(1, 256, 1, 1) for name in head.level_names}
        with torch.no_grad():
            classification, regression, centerness = head(features)
        for name in head.level_names:
            torch.testing.assert_close(classification[name].sigmoid(), torch.full_like(classification[name], 0.01))
            torch.testing.assert_close(regression[name], torch.ones_like(regression[name]))
            torch.testing.assert_close(centerness[name], torch.zeros_like(centerness[name]))

    def test_weights_are_shared_but_regression_scales_are_level_specific(self):
        head = FCOSHead()
        feature = torch.randn(1, 256, 2, 3)
        features = {name: feature for name in head.level_names}
        with torch.no_grad():
            classification, regression, centerness = head(features)
            for name in head.level_names:
                torch.testing.assert_close(classification[name], classification["p3"], rtol=0, atol=0)
                torch.testing.assert_close(regression[name], regression["p3"], rtol=0, atol=0)
                torch.testing.assert_close(centerness[name], centerness["p3"], rtol=0, atol=0)

            head.box_pred.weight.zero_()
            head.box_pred.bias.fill_(0.25)
            head.scales.copy_(torch.arange(1, 6))
            _, regression, _ = head(features)
            for index, name in enumerate(head.level_names):
                expected = math.exp((index + 1) * 0.25)
                torch.testing.assert_close(regression[name], torch.full_like(regression[name], expected))

    def test_resnet_fpn_head_backward_and_target_alignment(self):
        backbone = ResNet50().eval()
        fpn = FPN()
        head = FCOSHead()
        image = torch.randn(1, 3, 65, 97, requires_grad=True)
        features = fpn(backbone(image))
        classification, regression, centerness = head(features)
        targets = [{"boxes": torch.tensor([[0., 0., 32., 32.]]), "labels": torch.tensor([1])}]
        assigned = TargetAssigner()(features, targets, [(65, 97)])

        # Flatten in the same P3-P7, then row-major order as TargetAssigner.
        flattened = []
        for branch, channels in ((classification, 80), (regression, 4), (centerness, 1)):
            flat = torch.cat([
                branch[name].permute(0, 2, 3, 1).reshape(1, -1, channels)
                for name in head.level_names
            ], dim=1)
            self.assertEqual(flat.shape, (1, assigned["labels"].shape[1], channels))
            flattened.append(flat)

        # A synthetic scalar checks gradient flow without implementing FCOS losses.
        loss = flattened[0].sigmoid().mean() + flattened[1].mean() + flattened[2].sigmoid().mean()
        loss.backward()
        self.assertIsNotNone(image.grad)
        self.assertTrue(torch.isfinite(image.grad).all().item())
        self.assertIsNotNone(backbone.layer2[0].conv1.weight.grad)
        for name, parameter in head.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())


if __name__ == "__main__":
    unittest.main()
