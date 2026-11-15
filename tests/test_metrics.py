import json
import tempfile
import unittest
from pathlib import Path

import torch

from metrics import COCOMetrics


def make_detection(boxes=(), scores=(), labels=()):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


class COCOMetricsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.annotation_file = Path(self.directory.name) / "instances.json"
        # Three regular objects cover all COCO size groups. The fourth image
        # has no GT. Category IDs deliberately contain gaps in COCO numbering.
        dataset = {
            "images": [{"id": image_id, "height": 256, "width": 256}
                       for image_id in (11, 22, 33, 44)],
            # Deliberately not sorted: precision's class axis follows COCOeval.
            "categories": [{"id": category_id, "name": name} for category_id, name in
                           ((90, "toothbrush"), (1, "person"), (13, "stop sign"))],
            "annotations": [
                {"id": 1, "image_id": 11, "category_id": 1,
                 "bbox": [10, 20, 10, 10], "area": 100, "iscrowd": 0},
                {"id": 2, "image_id": 22, "category_id": 13,
                 "bbox": [30, 40, 40, 40], "area": 1600, "iscrowd": 0},
                {"id": 3, "image_id": 33, "category_id": 90,
                 "bbox": [50, 60, 100, 100], "area": 10000, "iscrowd": 0},
                {"id": 4, "image_id": 11, "category_id": 13,
                 "bbox": [100, 100, 40, 40], "area": 1600, "iscrowd": 1},
            ],
        }
        self.annotation_file.write_text(json.dumps(dataset), encoding="utf-8")
        self.metrics = COCOMetrics(self.annotation_file)
        self.perfect = [
            make_detection([[10, 20, 20, 30]], [.9], [1]),
            make_detection([[30, 40, 70, 80]], [.8], [12]),  # COCO category 13.
            make_detection([[50, 60, 150, 160]], [.7], [80]),  # COCO category 90.
        ]

    def test_perfect_predictions_map_labels_and_xyxy_and_score_all_sizes(self):
        # A [3] tensor of IDs yields the scalar tensors accepted by update().
        self.metrics.update(self.perfect, torch.tensor([11, 22, 33]))
        results = self.metrics.compute()
        self.assertEqual(set(results), set(self.metrics.metric_names) | {"per_class"})
        for name in self.metrics.metric_names:
            value = results[name]
            self.assertIsInstance(value, float)
            self.assertAlmostEqual(value, 1.0, places=7, msg=name)
        self.assertEqual(set(results["per_class"]), {1, 13, 90})
        for category_id, name in ((1, "person"), (13, "stop sign"), (90, "toothbrush")):
            values = results["per_class"][category_id]
            self.assertEqual(values["name"], name)
            self.assertAlmostEqual(values["ap"], 1.)
            self.assertAlmostEqual(values["ap_50"], 1.)

    def test_high_score_false_positive_before_true_positive_gives_half_ap(self):
        detection = make_detection(
            [[180, 180, 190, 190], [10, 20, 20, 30]], [.99, .9], [1, 1],
        )
        self.metrics.update([detection], [11])
        results = self.metrics.compute()
        self.assertAlmostEqual(results["map"], .5)
        self.assertAlmostEqual(results["map_50"], .5)
        self.assertAlmostEqual(results["mar_1"], 0.)
        self.assertAlmostEqual(results["mar_100"], 1.)

    def test_empty_predictions_are_counted_as_missed_objects(self):
        self.metrics.update([self.perfect[0], make_detection()], [11, 22])
        results = self.metrics.compute()
        self.assertAlmostEqual(results["map"], .5)
        self.assertAlmostEqual(results["map_small"], 1.)
        self.assertAlmostEqual(results["map_medium"], 0.)
        self.assertEqual(results["map_large"], -1.)

    def test_all_empty_predictions_return_zero_for_defined_metrics(self):
        self.metrics.update([make_detection()] * 3, [11, 22, 33])
        results = self.metrics.compute()
        self.assertTrue(all(results[name] == 0. for name in self.metrics.metric_names))
        self.assertTrue(all(values["ap"] == values["ap_50"] == 0.
                            for values in results["per_class"].values()))

    def test_evaluation_subset_and_image_with_no_gt(self):
        # Unseen images 22/33 must not lower this subset's score.
        self.metrics.update([self.perfect[0]], [11])
        self.assertAlmostEqual(self.metrics.compute()["map"], 1.)
        # A high-score FP in a GT-free image must still enter dataset precision.
        self.metrics.update([make_detection([[10, 20, 20, 30]], [.99], [1])], [44])
        self.assertAlmostEqual(self.metrics.compute()["map"], .5)

    def test_no_eligible_gt_preserves_undefined_sentinel(self):
        self.metrics.update([make_detection()], [44])
        results = self.metrics.compute()
        self.assertTrue(all(results[name] == -1. for name in self.metrics.metric_names))
        self.assertTrue(all(values["ap"] == values["ap_50"] == -1.
                            for values in results["per_class"].values()))

    def test_class_ap_differs_from_ap50_and_uses_original_category_ids(self):
        # First box has IoU .64: it passes .50/.55/.60, but fails .65..95.
        partial = make_detection([[10, 20, 18, 28]], [.9], [1])
        self.metrics.update([partial, self.perfect[1], make_detection()], [11, 22, 33])
        results = self.metrics.compute()
        classes = results["per_class"]
        self.assertAlmostEqual(classes[1]["ap"], .3)
        self.assertAlmostEqual(classes[1]["ap_50"], 1.)
        self.assertAlmostEqual(classes[13]["ap"], 1.)
        self.assertEqual(classes[90]["ap"], 0.)
        self.assertAlmostEqual(results["map"], (.3 + 1 + 0) / 3)
        self.assertAlmostEqual(results["map_50"], (1 + 1 + 0) / 3)

    def test_class_without_regular_gt_in_subset_is_undefined(self):
        # Category 13 has only crowd GT in image 11; category 90 is absent.
        self.metrics.update([self.perfect[0]], [11])
        classes = self.metrics.compute()["per_class"]
        self.assertAlmostEqual(classes[1]["ap"], 1.)
        for category_id in (13, 90):
            self.assertEqual(classes[category_id]["ap"], -1.)
            self.assertEqual(classes[category_id]["ap_50"], -1.)

    def test_crowd_detection_does_not_reduce_precision(self):
        self.perfect[0] = make_detection(
            [[10, 20, 20, 30], [100, 100, 140, 140]], [.9, .99], [1, 12],
        )
        self.metrics.update(self.perfect, [11, 22, 33])
        self.assertAlmostEqual(self.metrics.compute()["map"], 1.)

    def test_batches_are_accumulated_and_predictions_are_snapshotted(self):
        detection = self.perfect[0]
        detection["boxes"].requires_grad_()
        detection["scores"].requires_grad_()
        self.metrics.update([detection], [11])
        with torch.no_grad():
            detection["boxes"].add_(100)
            detection["scores"].zero_()
        self.metrics.update(self.perfect[1:], [22, 33])
        first = self.metrics.compute()
        self.assertAlmostEqual(first["map"], 1.)
        self.assertEqual(self.metrics.compute(), first)

    def test_duplicate_unknown_and_invalid_batches_do_not_partially_update(self):
        for detections, image_ids in (
            ([self.perfect[0]], []),
            ([self.perfect[0]], [999]),
            ([self.perfect[0]], [11.0]),
            ([self.perfect[0]], [True]),
            ([self.perfect[0]], [torch.tensor([11])]),
            ([self.perfect[0]] * 2, [11, 11]),
            ([self.perfect[0], make_detection([[1, 1, 2, 2]], [.9], [0])], [11, 22]),
        ):
            with self.subTest(image_ids=image_ids):
                with self.assertRaises(ValueError):
                    self.metrics.update(detections, image_ids)
                with self.assertRaisesRegex(ValueError, "no images"):
                    self.metrics.compute()
        self.metrics.update([self.perfect[0]], [11])
        with self.assertRaisesRegex(ValueError, "already collected"):
            self.metrics.update([self.perfect[0]], [11])
        self.assertAlmostEqual(self.metrics.compute()["map"], 1.)

    def test_invalid_detections_are_rejected(self):
        bad_detections = [
            make_detection([[1, 1, 2, 2]], [.9], [81]),
            make_detection([[1, 1, 2, 2]], [.9], [2]),  # Not in these GT categories.
            make_detection([[1, 1, 1, 2]], [.9], [1]),
            make_detection([[1, 1, float("nan"), 2]], [.9], [1]),
            make_detection([[1, 1, 2, 2]], [float("inf")], [1]),
            make_detection([[1, 1, 2, 2]], [1.1], [1]),
            make_detection([[1, 1, 2, 2]], [], [1]),
            {**self.perfect[0], "labels": torch.tensor([1.])},
            {**self.perfect[0], "boxes": torch.zeros(4)},
            {**self.perfect[0], "boxes": torch.ones(1, 4, dtype=torch.int64)},
        ]
        for detection in bad_detections:
            with self.subTest(detection=detection):
                with self.assertRaises(ValueError):
                    self.metrics.update([detection], [11])

    def test_default_coco_max_detections_is_100(self):
        # The true positive ranks 101st within this image/class, outside maxDets.
        detection = make_detection(
            [[180, 180, 190, 190]] * 100 + [[10, 20, 20, 30]],
            torch.linspace(.99, .1, 100).tolist() + [.01],
            [1] * 101,
        )
        self.metrics.update([detection], [11])
        self.assertEqual(self.metrics.compute()["map"], 0.)

    def test_reset_starts_a_new_pass_without_reusing_previous_predictions(self):
        with self.assertRaisesRegex(ValueError, "no images"):
            self.metrics.compute()
        self.metrics.update([self.perfect[0]], [11])
        self.metrics.reset()
        with self.assertRaisesRegex(ValueError, "no images"):
            self.metrics.compute()
        self.metrics.update([make_detection()], [11])
        self.assertEqual(self.metrics.compute()["map"], 0.)


if __name__ == "__main__":
    unittest.main()
