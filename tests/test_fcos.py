import unittest

import torch

from loss import FCOSLoss
from models.fcos import FCOS
from target_assignments import TargetAssigner
from utils import batch_images


class FCOSTests(unittest.TestCase):
    def test_forward_returns_predictions_and_fpn_features(self):
        model = FCOS(num_classes=3).eval()
        self.assertTrue(all(not module.training for module in model.modules()))
        with torch.no_grad():
            predictions, features = model(torch.randn(1, 3, 64, 96))

        names = ("p3", "p4", "p5", "p6", "p7")
        sizes = ((8, 12), (4, 6), (2, 3), (1, 2), (1, 1))
        self.assertEqual(tuple(features), names)
        self.assertEqual(len(predictions), 3)
        for name, size in zip(names, sizes):
            self.assertEqual(features[name].shape, (1, 256, *size))
        for branch, channels in zip(predictions, (3, 4, 1)):
            self.assertEqual(tuple(branch), names)
            for name, size in zip(names, sizes):
                self.assertEqual(branch[name].shape, (1, channels, *size))
                self.assertTrue(torch.isfinite(branch[name]).all())

    def test_real_loss_and_optimizer_update_all_three_model_parts(self):
        model = FCOS(freeze_backbone_bn=False, freeze_backbone_stages=0).to("cpu").train()
        self.assertTrue(all(module.training for module in model.modules()))
        images, image_sizes = batch_images([
            torch.randn(3, 48, 64), torch.randn(3, 64, 40),
        ])
        targets = [
            {"boxes": torch.tensor([[0., 0., 32., 32.]]), "labels": torch.tensor([1])},
            {"boxes": torch.tensor([[0., 0., 24., 32.]]), "labels": torch.tensor([13])},
        ]
        tracked = {
            "backbone": model.backbone.conv1.weight,
            "fpn": model.fpn.lateral_convs["c3"].weight,
            "head": model.head.cls_logits.bias,
        }
        before = {name: parameter.detach().clone() for name, parameter in tracked.items()}
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        predictions, features = model(images)
        assigned = TargetAssigner()(features, targets, image_sizes)
        losses = FCOSLoss()(predictions, assigned)
        total_loss = sum(losses.values())
        self.assertTrue(torch.isfinite(total_loss).item())
        self.assertGreater(total_loss.item(), 0)
        total_loss.backward()
        optimizer.step()

        for name, parameter in tracked.items():
            with self.subTest(model_part=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertTrue(torch.isfinite(parameter).all())
                self.assertFalse(torch.equal(parameter.detach(), before[name]))

    def test_default_fcos_freezes_backbone_bn_and_early_stages_while_training_deeper_layers(self):
        model = FCOS().to("cpu").train()
        self.assertFalse(model.backbone.conv1.weight.requires_grad)
        self.assertFalse(model.backbone.layer1[0].conv1.weight.requires_grad)
        self.assertTrue(all(
            not module.training and all(not p.requires_grad for p in module.parameters())
            for module in model.backbone.modules() if isinstance(module, torch.nn.BatchNorm2d)
        ))
        self.assertTrue(model.backbone.layer2[0].conv1.weight.requires_grad)
        self.assertTrue(model.fpn.lateral_convs["c3"].weight.requires_grad)
        self.assertTrue(model.head.cls_logits.bias.requires_grad)


if __name__ == "__main__":
    unittest.main()
