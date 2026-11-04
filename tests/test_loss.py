import math
import unittest

import torch
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss as reference_focal

from loss import (
    FCOSLoss,
    centerness_loss,
    classification_loss,
    flatten_predictions,
    giou_loss_ltrb,
    regression_loss,
    sigmoid_focal_loss,
)
from models.fpn import FPN
from models.head import FCOSHead
from models.resnet50 import ResNet50
from target_assignments import TargetAssigner


def make_predictions():
    shapes = ((2, 1, 1), (4, 1, 1), (1, 1, 1))
    return tuple({
        name: torch.full((1, *shape), 1.0 if branch == 1 else 0.0, requires_grad=True)
        for name in FCOSHead.level_names
    } for branch, shape in enumerate(shapes))


def make_assignment(values):
    labels = torch.tensor([values], dtype=torch.int64)
    regression = torch.zeros(1, 5, 4)
    regression[labels > 0] = 4
    centerness = (labels > 0).float()
    return {
        "labels": labels,
        "positive_mask": labels > 0,
        "regression": regression,
        "centerness": centerness,
        "num_points_per_level": (1, 1, 1, 1, 1),
    }


class FCOSLossTests(unittest.TestCase):
    def test_focal_values_and_gradients_match_torchvision_even_for_extreme_logits(self):
        logits = torch.tensor([[-1000., -2., 0.], [0.5, 3., 1000.]], requires_grad=True)
        reference_logits = logits.detach().clone().requires_grad_()
        targets = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
        actual = sigmoid_focal_loss(logits, targets)
        expected = reference_focal(reference_logits, targets, reduction="none")
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.isfinite(actual).all())
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad, reference_logits.grad)

    def test_classification_includes_background_and_excludes_padding(self):
        logits = torch.zeros(1, 3, 2, requires_grad=True)
        labels = torch.tensor([[2, 0, -1]])
        loss = classification_loss(logits, labels)
        # At p=0.5, focal factor is 0.25. The four valid class entries have
        # alpha weights 0.75, 0.25, 0.75, 0.75, normalized by one positive.
        self.assertAlmostEqual(loss.item(), 2.5 * 0.25 * math.log(2), places=6)
        loss.backward()
        self.assertLess(logits.grad[0, 0, 1].item(), 0)
        self.assertTrue((logits.grad[0, 1] > 0).all())
        torch.testing.assert_close(logits.grad[0, 2], torch.zeros(2))

    def test_giou_values_and_gradients_match_xyxy_reference(self):
        prediction = torch.tensor([[10., 20., 30., 40.], [5., 7., 9., 11.]], requires_grad=True)
        reference_prediction = prediction.detach().clone().requires_grad_()
        target = torch.tensor([[12., 18., 25., 45.], [9., 3., 7., 15.]])

        def xyxy(distances):
            center = torch.full((len(distances), 2), 100.)
            return torch.cat((center - distances[:, :2], center + distances[:, 2:]), dim=-1)

        actual = giou_loss_ltrb(prediction, target)
        expected = generalized_box_iou_loss(xyxy(reference_prediction), xyxy(target), reduction="none")
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(prediction.grad, reference_prediction.grad)

    def test_perfect_boxes_have_zero_regression_loss(self):
        prediction = torch.tensor([[[4., 8., 12., 16.]]], requires_grad=True)
        loss = regression_loss(prediction, prediction.detach(), torch.tensor([[0.5]]), torch.tensor([[True]]))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_regression_uses_centerness_weights_and_masks_before_arithmetic(self):
        prediction = torch.tensor([[[2., 2., 2., 2.], [4., 4., 4., 4.],
                                    [float("nan")] * 4]], requires_grad=True)
        target = torch.tensor([[[4., 4., 4., 4.], [4., 4., 4., 4.], [0., 0., 0., 0.]]])
        mask = torch.tensor([[True, True, False]])
        loss = regression_loss(prediction, target, torch.tensor([[0.25, 0.75, 0.]]), mask)
        # First box has IoU=1/4 and loss=3/4; the second box is perfect.
        self.assertAlmostEqual(loss.item(), 0.25 * 0.75, places=6)
        loss.backward()
        torch.testing.assert_close(prediction.grad[0, 2], torch.zeros(4))
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_centerness_uses_logits_and_only_positive_points(self):
        logits = torch.tensor([[0., float("nan"), 50.]], requires_grad=True)
        loss = centerness_loss(logits, torch.tensor([[0.75, 0., 0.]]), torch.tensor([[True, False, False]]))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0., 0.]]))

    def test_flatten_preserves_level_then_row_column_order(self):
        predictions = make_predictions()
        predictions[0]["p3"] = torch.tensor([[[[0., 1.], [2., 3.]], [[10., 11.], [12., 13.]]]])
        predictions[1]["p3"] = torch.ones(1, 4, 2, 2)
        predictions[2]["p3"] = torch.zeros(1, 1, 2, 2)
        with torch.no_grad():
            predictions[0]["p4"].fill_(20)
            predictions[0]["p5"].fill_(30)
        classification, regression, centerness = flatten_predictions(predictions)
        expected = torch.tensor([[0., 10.], [1., 11.], [2., 12.], [3., 13.], [20., 20.], [30., 30.]])
        torch.testing.assert_close(classification[0, :6], expected)
        self.assertEqual(regression.shape, (1, 8, 4))
        self.assertEqual(centerness.shape, (1, 8))

    def test_no_positives_still_train_background_classification(self):
        predictions = make_predictions()
        losses = FCOSLoss()(predictions, make_assignment([0, 0, 0, 0, 0]))
        self.assertGreater(losses["classification"].item(), 0)
        self.assertEqual(losses["regression"].item(), 0)
        self.assertEqual(losses["centerness"].item(), 0)
        sum(losses.values()).backward()
        for level in FCOSHead.level_names:
            self.assertTrue((predictions[0][level].grad > 0).all())
            torch.testing.assert_close(predictions[1][level].grad, torch.zeros_like(predictions[1][level]))
            torch.testing.assert_close(predictions[2][level].grad, torch.zeros_like(predictions[2][level]))

    def test_all_ignored_points_return_differentiable_zero(self):
        predictions = make_predictions()
        losses = FCOSLoss()(predictions, make_assignment([-1, -1, -1, -1, -1]))
        total = sum(losses.values())
        self.assertEqual(total.item(), 0)
        total.backward()
        for branch in predictions:
            for tensor in branch.values():
                torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_misaligned_levels_and_invalid_labels_or_masks_are_rejected(self):
        for case in ("levels", "labels", "mask"):
            with self.subTest(case=case):
                assignment = make_assignment([1, 0, 0, 0, 0])
                if case == "levels":
                    assignment["num_points_per_level"] = (2, 0, 1, 1, 1)
                elif case == "labels":
                    assignment["labels"][0, 0] = 3  # Predictions have only two classes.
                else:
                    assignment["positive_mask"].zero_()
                with self.assertRaises(ValueError):
                    FCOSLoss()(make_predictions(), assignment)

    def test_real_loss_backpropagates_through_head_fpn_and_backbone(self):
        backbone = ResNet50().eval()
        fpn = FPN()
        head = FCOSHead()
        image = torch.randn(1, 3, 65, 97, requires_grad=True)
        features = fpn(backbone(image))
        targets = [{"boxes": torch.tensor([[0., 0., 32., 32.]]), "labels": torch.tensor([13])}]
        assigned = TargetAssigner()(features, targets, [(65, 97)])
        losses = FCOSLoss()(head(features), assigned)
        self.assertEqual(set(losses), {"classification", "regression", "centerness"})
        for value in losses.values():
            self.assertTrue(torch.isfinite(value).item())
            self.assertGreater(value.item(), 0)
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertIsNotNone(backbone.layer2[0].conv1.weight.grad)
        for model in (fpn, head):
            for name, parameter in model.named_parameters():
                with self.subTest(parameter=name):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
