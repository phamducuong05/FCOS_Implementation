import unittest

import torch
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from models.fpn import FPN
from models.resnet50 import ResNet50


class FPNTests(unittest.TestCase):
    def test_output_shapes_with_even_and_odd_spatial_sizes(self):
        model = FPN()
        cases = (
            ((8, 12), (4, 6), (2, 3), (1, 2), (1, 1)),
            ((9, 13), (5, 7), (3, 4), (2, 2), (1, 1)),
        )
        for sizes in cases:
            with self.subTest(sizes=sizes):
                features = {
                    name: torch.randn(1, channels, *size)
                    for name, channels, size in zip(
                        ("c3", "c4", "c5"), (512, 1024, 2048), sizes[:3]
                    )
                }
                with torch.no_grad():
                    outputs = model(features)
                self.assertEqual(list(outputs), ["p3", "p4", "p5", "p6", "p7"])
                for output, size in zip(outputs.values(), sizes):
                    self.assertEqual(output.shape, (1, 256, *size))

    def test_values_match_torchvision_with_p6_from_c5(self):
        model = FPN()
        reference = FeaturePyramidNetwork(
            [512, 1024, 2048], 256, extra_blocks=LastLevelP6P7(2048, 256)
        )
        for index, (c_name, p_name) in enumerate(zip(("c3", "c4", "c5"), ("p3", "p4", "p5"))):
            reference.inner_blocks[index][0].load_state_dict(model.lateral_convs[c_name].state_dict())
            reference.layer_blocks[index][0].load_state_dict(model.output_convs[p_name].state_dict())
        reference.extra_blocks.p6.load_state_dict(model.p6.state_dict())
        reference.extra_blocks.p7.load_state_dict(model.p7.state_dict())
        features = {
            "c3": torch.randn(1, 512, 9, 13),
            "c4": torch.randn(1, 1024, 5, 7),
            "c5": torch.randn(1, 2048, 3, 4),
        }
        original = {key: value.clone() for key, value in features.items()}
        with torch.no_grad():
            actual = model(features)
            expected = reference(features)
        for p_name, ref_name in zip(actual, ("c3", "c4", "c5", "p6", "p7")):
            torch.testing.assert_close(actual[p_name], expected[ref_name], rtol=0, atol=0)
        for key in features:
            torch.testing.assert_close(features[key], original[key], rtol=0, atol=0)

    def test_backward_through_fpn_and_resnet(self):
        backbone = ResNet50().eval()
        pyramid = FPN()
        image = torch.randn(1, 3, 65, 97, requires_grad=True)
        outputs = pyramid(backbone(image))
        loss = sum(output.square().mean() for output in outputs.values())
        loss.backward()

        self.assertIsNotNone(image.grad)
        self.assertTrue(torch.isfinite(image.grad).all().item())
        self.assertIsNotNone(backbone.layer2[0].conv1.weight.grad)
        for name, parameter in pyramid.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())


if __name__ == "__main__":
    unittest.main()
