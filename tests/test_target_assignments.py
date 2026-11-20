import math
import unittest

import torch

from models.fpn import FPN
from models.resnet50 import ResNet50
from target_assignments import TargetAssigner
from utils import COCO_CATEGORY_IDS, coco_labels_to_contiguous, generate_points


def make_features(batch_size=1, height=128, width=128):
    return {
        name: torch.zeros(batch_size, 1, math.ceil(height / stride), math.ceil(width / stride))
        for name, stride in zip(TargetAssigner.level_names, TargetAssigner.strides)
    }


def make_target(boxes=(), labels=()):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def point_index(result, x, y):
    indices = (result["points"] == result["points"].new_tensor([x, y])).all(dim=1).nonzero()
    if len(indices) != 1:
        raise AssertionError("Expected exactly one matching FPN point")
    return indices[0, 0].item()


class TargetAssignmentTests(unittest.TestCase):
    def test_points_are_xy_centers_in_row_major_order(self):
        points = generate_points(2, 3, 8)
        expected = torch.tensor([[4, 4], [12, 4], [20, 4], [4, 12], [12, 12], [20, 12]], dtype=torch.float32)
        torch.testing.assert_close(points, expected)

    def test_single_box_targets_and_coco_label_mapping(self):
        target = make_target([[0, 0, 16, 16]], [13])
        boxes_before = target["boxes"].clone()
        result = TargetAssigner(category_ids=COCO_CATEGORY_IDS)(make_features(), [target], [(128, 128)])
        index = point_index(result, 4, 4)
        self.assertEqual(result["labels"][0, index].item(), 12)
        torch.testing.assert_close(result["regression"][0, index], torch.tensor([4., 4., 12., 12.]))
        self.assertAlmostEqual(result["centerness"][0, index].item(), 1 / 3)
        self.assertEqual(result["positive_mask"].sum().item(), 4)
        background = result["labels"] == 0
        self.assertTrue((result["regression"][background] == 0).all())
        self.assertTrue((result["centerness"][background] == 0).all())
        torch.testing.assert_close(target["boxes"], boxes_before)
        self.assertEqual(target["labels"].item(), 13)

    def test_smallest_valid_box_wins(self):
        target = make_target([[0, 0, 64, 64], [16, 16, 8, 8]], [1, 90])
        result = TargetAssigner(category_ids=COCO_CATEGORY_IDS)(make_features(), [target], [(128, 128)])
        index = point_index(result, 20, 20)
        self.assertEqual(result["labels"][0, index].item(), 80)
        torch.testing.assert_close(result["regression"][0, index], torch.full((4,), 4.))
        self.assertEqual(result["centerness"][0, index].item(), 1.0)

    def test_regression_range_is_filtered_before_minimum_area(self):
        # At P4 point (8, 8), the small box fails the lower bound of 64.
        # Selecting it before filtering would incorrectly discard the big GT.
        target = make_target([[0, 0, 16, 16], [0, 0, 100, 100]], [2, 1])
        result = TargetAssigner()(make_features(), [target], [(128, 128)])
        index = point_index(result, 8, 8)
        self.assertEqual(result["labels"][0, index].item(), 1)
        torch.testing.assert_close(result["regression"][0, index], torch.tensor([8., 8., 92., 92.]))

    def test_regression_range_boundaries(self):
        result = TargetAssigner()(
            make_features(batch_size=2),
            [make_target([[0, 0, 68, 68]], [1]), make_target([[0, 0, 72, 72]], [1])],
            [(128, 128), (128, 128)],
        )
        p3 = point_index(result, 4, 4)
        p4 = point_index(result, 8, 8)
        self.assertEqual(result["labels"][:, p3].tolist(), [1, 0])  # max = 64, 68
        self.assertEqual(result["labels"][:, p4].tolist(), [0, 1])  # max = 60, 64

    def test_box_boundary_is_background(self):
        result = TargetAssigner()(
            make_features(), [make_target([[4, 4, 16, 16]], [1])], [(128, 128)]
        )
        self.assertEqual(result["labels"][0, point_index(result, 4, 12)].item(), 0)
        self.assertEqual(result["labels"][0, point_index(result, 12, 12)].item(), 1)

    def test_center_sampling_is_optional(self):
        target = make_target([[0, 0, 64, 64]], [1])
        full = TargetAssigner()(make_features(), [target], [(128, 128)])
        centered = TargetAssigner(center_sampling_radius=1.0)(
            make_features(), [target], [(128, 128)]
        )
        corner = point_index(full, 4, 4)
        center = point_index(full, 28, 28)
        self.assertEqual(full["labels"][0, corner].item(), 1)
        self.assertEqual(centered["labels"][0, corner].item(), 0)
        self.assertEqual(centered["labels"][0, center].item(), 1)

    def test_empty_images_and_padding_have_different_labels(self):
        result = TargetAssigner()(
            make_features(batch_size=2),
            [make_target([[0, 0, 128, 128]], [1]), make_target()],
            [(12, 12), (128, 128)],
        )
        padded = point_index(result, 12, 4)
        valid = point_index(result, 4, 4)
        self.assertEqual(result["labels"][0, padded].item(), -1)
        self.assertEqual(result["labels"][1, valid].item(), 0)
        self.assertFalse(result["positive_mask"][1].any())
        nonpositive = ~result["positive_mask"]
        self.assertTrue((result["regression"][nonpositive] == 0).all())
        self.assertTrue(torch.isfinite(result["centerness"]).all())

    def test_all_coco_ids_map_to_eighty_classes_and_invalid_ids_fail(self):
        raw = torch.tensor(COCO_CATEGORY_IDS, dtype=torch.int64)
        torch.testing.assert_close(coco_labels_to_contiguous(raw), torch.arange(1, 81))
        for invalid in (0, 12, 26, 91):
            with self.subTest(category_id=invalid), self.assertRaises(ValueError):
                coco_labels_to_contiguous(torch.tensor([invalid]))

    def test_resnet_fpn_integration_and_no_target_gradients(self):
        backbone = ResNet50().eval()
        fpn = FPN()
        with torch.no_grad():
            features = fpn(backbone(torch.randn(1, 3, 65, 97)))
        target = make_target([[0, 0, 32, 32]], [1])
        target["boxes"].requires_grad_(True)
        result = TargetAssigner()(features, [target], [(65, 97)])
        expected_count = sum(feature.shape[-2] * feature.shape[-1] for feature in features.values())
        self.assertEqual(result["labels"].shape, (1, expected_count))
        self.assertEqual(result["regression"].shape, (1, expected_count, 4))
        self.assertEqual(sum(result["num_points_per_level"]), expected_count)
        self.assertGreater(result["positive_mask"].sum().item(), 0)
        self.assertFalse(result["regression"].requires_grad)
        self.assertFalse(result["centerness"].requires_grad)


if __name__ == "__main__":
    unittest.main()
