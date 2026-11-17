import math
import unittest

import torch
from torchvision.ops import batched_nms as reference_batched_nms
from torchvision.ops import box_iou as reference_box_iou

from models.fcos import FCOS
from post_process import FCOSPostProcessor, batched_nms, box_iou, decode_ltrb, nms
from utils import batch_images


def logit(probability):
    return math.log(probability / (1 - probability))


def make_predictions(batch_size=1, classes=2, p3_size=(2, 2), dtype=torch.float32):
    sizes = (p3_size, (1, 1), (1, 1), (1, 1), (1, 1))
    classification, regression, centerness = {}, {}, {}
    for name, (height, width) in zip(FCOSPostProcessor.level_names, sizes):
        classification[name] = torch.full((batch_size, classes, height, width), -30., dtype=dtype)
        regression[name] = torch.full((batch_size, 4, height, width), 2., dtype=dtype)
        centerness[name] = torch.full((batch_size, 1, height, width), -30., dtype=dtype)
    return classification, regression, centerness


class NmsTests(unittest.TestCase):
    def test_iou_formula_and_empty_shapes_match_torchvision(self):
        first = torch.tensor([[0., 0., 2., 2.], [5., 5., 7., 7.]])
        second = torch.tensor([[1., 1., 3., 3.], [0., 0., 2., 2.]])
        actual = box_iou(first, second)
        torch.testing.assert_close(actual, reference_box_iou(first, second))
        self.assertAlmostEqual(actual[0, 0].item(), 1 / 7)
        self.assertEqual(actual[0, 1].item(), 1)
        self.assertEqual(actual[1, 0].item(), 0)
        self.assertEqual(box_iou(first[:0], second).shape, (0, 2))
        self.assertEqual(box_iou(first, second[:0]).shape, (2, 0))
        self.assertEqual(box_iou(first.half(), second.half()).dtype, torch.float32)

    def test_greedy_nms_does_not_let_suppressed_boxes_suppress_others(self):
        # A overlaps B, B overlaps C, but A does not overlap C enough.
        # A wins, B is removed, and C must survive.
        boxes = torch.tensor([[6., 0., 16., 10.], [0., 0., 10., 10.], [3., 0., 13., 10.]])
        scores = torch.tensor([0.7, 0.9, 0.8])
        self.assertEqual(nms(boxes, scores, 0.5).tolist(), [1, 0])

    def test_iou_equal_to_threshold_is_kept(self):
        boxes = torch.tensor([[0., 0., 2., 1.], [0., 0., 1., 1.]])
        scores = torch.tensor([0.9, 0.8])
        self.assertEqual(nms(boxes, scores, 0.5).tolist(), [0, 1])
        self.assertEqual(nms(boxes, scores, 0.49).tolist(), [0])

    def test_classwise_nms_matches_torchvision_with_distinct_scores(self):
        generator = torch.Generator().manual_seed(42)
        corners = torch.rand(60, 2, generator=generator) * 20
        sizes = torch.rand(60, 2, generator=generator) * 20 + 5
        boxes = torch.cat((corners, corners + sizes), dim=-1)
        scores = torch.linspace(0.01, 0.99, 60)[torch.randperm(60, generator=generator)]
        labels = torch.randint(0, 4, (60,), generator=generator)
        for threshold in (0.0, 0.5, 1.0):
            with self.subTest(threshold=threshold):
                actual = batched_nms(boxes, scores, labels, threshold)
                expected = reference_batched_nms(boxes, scores, labels, threshold)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_equal_score_ties_and_empty_inputs(self):
        boxes = torch.tensor([[0., 0., 10., 10.]]).repeat(3, 1)
        scores = torch.full((3,), 0.9)
        labels = torch.tensor([1, 1, 2])
        self.assertEqual(batched_nms(boxes, scores, labels, 0.5).tolist(), [0, 2])
        for kept in (nms(boxes[:0], scores[:0], 0.5),
                     batched_nms(boxes[:0], scores[:0], labels[:0], 0.5)):
            self.assertEqual(kept.shape, (0,))
            self.assertEqual(kept.dtype, torch.int64)
            self.assertEqual(kept.device, boxes.device)


class PostProcessTests(unittest.TestCase):
    def test_decode_pixel_distances_without_another_exp_or_stride(self):
        boxes = decode_ltrb(torch.tensor([[40., 50.]]), torch.tensor([[20., 20., 60., 40.]]))
        torch.testing.assert_close(boxes, torch.tensor([[20., 30., 100., 90.]]))

    def test_score_uses_class_and_centerness_and_filters_the_combination(self):
        predictions = make_predictions()
        cls, _, ctr = predictions
        cls["p3"][0, 0, 0, 0] = logit(0.81)
        ctr["p3"][0, 0, 0, 0] = logit(0.25)
        cls["p3"][0, 0, 0, 1] = logit(0.99)
        ctr["p3"][0, 0, 0, 1] = logit(0.01)
        cls["p3"][0, 0, 1, 0] = logit(0.01)
        ctr["p3"][0, 0, 1, 0] = logit(0.99)
        result = FCOSPostProcessor(score_threshold=0.3)(predictions, [(16, 16)])[0]
        torch.testing.assert_close(result["boxes"], torch.tensor([[2., 2., 6., 6.]]))
        torch.testing.assert_close(result["scores"], torch.tensor([0.45]))
        self.assertEqual(result["labels"].tolist(), [1])

    def test_nms_suppresses_same_class_across_levels_but_keeps_other_classes(self):
        predictions = make_predictions()
        cls, reg, ctr = predictions
        cls["p3"][0, :, 0, 0] = torch.tensor([logit(0.95), logit(0.7)])
        ctr["p3"][0, 0, 0, 0] = logit(0.9)
        reg["p3"][0, :, 0, 0] = torch.tensor([4., 4., 12., 12.])
        cls["p3"][0, 0, 0, 1] = logit(0.8)
        ctr["p3"][0, 0, 0, 1] = logit(0.9)
        reg["p3"][0, :, 0, 1] = torch.tensor([12., 4., 4., 12.])
        cls["p4"][0, 0, 0, 0] = logit(0.6)
        ctr["p4"][0, 0, 0, 0] = logit(0.9)
        reg["p4"][0, :, 0, 0] = 8
        result = FCOSPostProcessor(score_threshold=0.3)(predictions, [(32, 32)])[0]
        self.assertEqual(result["labels"].tolist(), [1, 2])
        torch.testing.assert_close(result["boxes"], torch.tensor([[0., 0., 16., 16.]]).expand(2, 4))
        self.assertTrue((result["scores"][:-1] >= result["scores"][1:]).all())

    def test_pre_nms_topk_is_per_level_and_final_limit_is_per_image(self):
        predictions = make_predictions(classes=1, p3_size=(1, 3))
        cls, reg, ctr = predictions
        cls["p3"][0, 0, 0] = torch.tensor([logit(0.9), logit(0.8), logit(0.7)])
        ctr["p3"].fill_(logit(0.9))
        cls["p4"].fill_(logit(0.95))
        ctr["p4"].fill_(logit(0.95))
        for tensor in reg.values():
            tensor.fill_(1)
        before_limit = FCOSPostProcessor(score_threshold=0.3, pre_nms_topk=2, max_detections=10)(
            predictions, [(32, 32)]
        )[0]
        self.assertEqual(len(before_limit["scores"]), 3)
        result = FCOSPostProcessor(score_threshold=0.3, pre_nms_topk=2, max_detections=2)(
            predictions, [(32, 32)]
        )[0]
        torch.testing.assert_close(result["scores"], torch.tensor([0.95, 0.9]))
        torch.testing.assert_close(result["boxes"], torch.tensor([[7., 7., 9., 9.], [3., 3., 5., 5.]]))

    def test_padding_image_isolation_and_optional_original_coordinates(self):
        predictions = make_predictions(batch_size=2, classes=1, p3_size=(1, 2))
        cls, reg, ctr = predictions
        cls["p3"][:, 0, 0, 0] = logit(0.8)
        cls["p3"][:, 0, 0, 1] = logit(0.99)
        ctr["p3"].fill_(logit(0.9))
        reg["p3"].fill_(3)
        results = FCOSPostProcessor(score_threshold=0.3)(
            predictions, [(8, 8), (8, 16)], original_sizes=[(16, 24), (8, 16)]
        )
        self.assertEqual(len(results[0]["boxes"]), 1)
        self.assertEqual(len(results[1]["boxes"]), 2)
        torch.testing.assert_close(results[0]["boxes"], torch.tensor([[3., 2., 21., 14.]]))
        torch.testing.assert_close(results[1]["boxes"][0], torch.tensor([9., 1., 15., 7.]))

    def test_clipping_and_rejecting_nonfinite_negative_or_zero_area_boxes(self):
        predictions = make_predictions(classes=1, p3_size=(1, 4))
        cls, reg, ctr = predictions
        cls["p3"].fill_(logit(0.9))
        ctr["p3"].fill_(logit(0.9))
        reg["p3"][0, :, 0, 0] = 20
        reg["p3"][0, :, 0, 1] = -1
        reg["p3"][0, :, 0, 2] = float("nan")
        reg["p3"][0, :, 0, 3] = 0
        result = FCOSPostProcessor(score_threshold=0.3)(predictions, [(8, 32)])[0]
        torch.testing.assert_close(result["boxes"], torch.tensor([[0., 0., 24., 8.]]))
        too_small = FCOSPostProcessor(score_threshold=0.3, min_box_size=10)(predictions, [(8, 32)])[0]
        self.assertEqual(too_small["boxes"].shape, (0, 4))

    def test_empty_results_have_correct_shapes_and_dtypes_for_half_inputs(self):
        result = FCOSPostProcessor(score_threshold=0.3)(
            make_predictions(dtype=torch.float16), [(16, 16)]
        )[0]
        self.assertEqual(result["boxes"].shape, (0, 4))
        self.assertEqual(result["scores"].shape, (0,))
        self.assertEqual(result["labels"].shape, (0,))
        self.assertEqual(result["boxes"].dtype, torch.float32)
        self.assertEqual(result["scores"].dtype, torch.float32)
        self.assertEqual(result["labels"].dtype, torch.int64)

    def test_real_model_outputs_are_detached_and_clipped_per_image(self):
        model = FCOS(num_classes=2).eval()
        images, sizes = batch_images([torch.randn(3, 48, 64), torch.randn(3, 64, 40)])
        predictions, _ = model(images)
        results = FCOSPostProcessor(score_threshold=0.0, pre_nms_topk=10, max_detections=5)(
            predictions, sizes
        )
        self.assertEqual(len(results), 2)
        for result, (height, width) in zip(results, sizes):
            self.assertGreater(len(result["boxes"]), 0)
            self.assertLessEqual(len(result["boxes"]), 5)
            self.assertTrue((result["boxes"][:, 0::2] >= 0).all())
            self.assertTrue((result["boxes"][:, 0::2] <= width).all())
            self.assertTrue((result["boxes"][:, 1::2] >= 0).all())
            self.assertTrue((result["boxes"][:, 1::2] <= height).all())
            self.assertTrue(((result["labels"] >= 1) & (result["labels"] <= 2)).all())
            self.assertTrue(all(not value.requires_grad for value in result.values()))


if __name__ == "__main__":
    unittest.main()
