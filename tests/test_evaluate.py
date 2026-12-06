import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset

import config
from data.dataloader import collate_fn
from data.dataset import COCODataset
from data.read_data import read_data
from data.transforms import Compose, Normalize, RandomResize, ToTensor
from evaluate import evaluate
from inference import predict_image
from metrics import COCOMetrics
from models.fcos import FCOS
from post_process import FCOSPostProcessor
from trainer import Trainer


class KnownPredictionModel(nn.Module):
    """Emit a known box for white images and no detections for black images."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.bn = nn.BatchNorm2d(3)
        self.calls = []

    def forward(self, images):
        self.calls.append((self.training, self.bn.training, torch.is_grad_enabled(), tuple(images.shape)))
        image_features = self.bn(images)
        classification, regression, centerness = {}, {}, {}
        for level, stride in zip(FCOSPostProcessor.level_names, FCOSPostProcessor.strides):
            height = (images.shape[2] + stride - 1) // stride
            width = (images.shape[3] + stride - 1) // stride
            shape = (len(images), 1, height, width)
            classification[level] = images.new_full(shape, -30.) + self.weight * 0
            regression[level] = images.new_full((len(images), 4, height, width), 4.)
            centerness[level] = images.new_full(shape, -30.)
        for index in range(len(images)):
            if image_features[index, 0, 0, 0] > 0:
                classification["p3"][index, 0, 0, 0] = 20.
                centerness["p3"][index, 0, 0, 0] = 20.
        # Assignment only needs each level's spatial shape and device here.
        return (classification, regression, centerness), classification


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "annotations").mkdir()
        image_dir = self.root / "val2017"
        image_dir.mkdir()
        # IDs deliberately differ from filenames, sort order and dataset indices.
        image_specs = [
            ("a.png", 17, 16, 24, "white"),
            ("b.png", 99, 24, 16, "black"),
            ("c.png", 3, 32, 16, "white"),
        ]
        for name, image_id, height, width, color in image_specs:
            Image.new("RGB", (width, height), color).save(image_dir / name)
        dataset = {
            "images": [{"id": image_id, "file_name": name, "height": height, "width": width}
                       for name, image_id, height, width, color in image_specs],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {"id": index + 1, "image_id": image_id, "category_id": 1,
                 "bbox": [0, 0, 16, 16], "area": 256, "iscrowd": 0}
                for index, image_id in enumerate((17, 3))
            ],
        }
        self.annotation_file = self.root / "annotations" / "instances_val2017.json"
        self.annotation_file.write_text(json.dumps(dataset), encoding="utf-8")
        self.dataset = COCODataset(self.root, split="val", augmentation=False)
        # Deterministic resize exercises the coordinate conversion without flips.
        self.dataset.transforms = Compose([
            RandomResize(sizes=(8,), max_size=32), ToTensor(),
            Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        self.loader = DataLoader(self.dataset, batch_size=2, collate_fn=collate_fn)
        self.metrics = COCOMetrics(self.annotation_file)
        self.postprocessor = FCOSPostProcessor(score_threshold=.5)

    def test_dataset_preserves_json_ids_and_original_sizes_through_resize(self):
        expected = [(17, (16, 24), (8, 12)), (99, (24, 16), (12, 8)), (3, (32, 16), (16, 8))]
        for index, (image_id, original_size, resized_size) in enumerate(expected):
            image, target = self.dataset[index]
            self.assertEqual(target["image_id"], image_id)
            self.assertEqual(target["original_size"], original_size)
            self.assertEqual(tuple(image.shape[-2:]), resized_size)
        # The empty-GT image must still have its ID; GT boxes keep training xywh.
        self.assertEqual(self.dataset[1][1]["boxes"].shape, (0, 4))
        torch.testing.assert_close(self.dataset[0][1]["boxes"], torch.tensor([[0., 0., 8., 8.]]))

    def test_read_data_keeps_default_pairs_and_optionally_includes_ids(self):
        pairs = read_data(self.root, "val")
        triples = read_data(self.root, "val", include_image_ids=True)
        self.assertTrue(all(len(sample) == 2 for sample in pairs))
        self.assertEqual([sample[:2] for sample in triples], pairs)
        self.assertEqual([sample[2] for sample in triples], [17, 99, 3])

    def test_complete_pipeline_scores_resized_boxes_and_final_partial_batch(self):
        model = KnownPredictionModel()
        result = evaluate(model, self.loader, self.metrics, postprocessor=self.postprocessor)
        self.assertAlmostEqual(result["map"], 1.)
        self.assertAlmostEqual(result["mar_100"], 1.)
        self.assertEqual([call[3] for call in model.calls], [(2, 3, 32, 32), (1, 3, 32, 32)])
        self.assertTrue(all(call[:3] == (False, False, False) for call in model.calls))
        self.assertTrue(model.training)
        self.assertTrue(model.bn.training)

    def test_parameters_existing_gradients_bn_buffers_and_mixed_modes_are_preserved(self):
        model = KnownPredictionModel().train()
        model.bn.eval()
        model.weight.grad = torch.tensor(.25)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        evaluate(model, self.loader, self.metrics, device="cpu", postprocessor=self.postprocessor)
        self.assertTrue(model.training)
        self.assertFalse(model.bn.training)
        self.assertEqual(model.weight.grad.item(), .25)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertIsNone(model.bn.weight.grad)

    def test_eval_mode_is_restored_and_metrics_reset_on_each_call(self):
        model = KnownPredictionModel().eval()
        first = evaluate(model, self.loader, self.metrics, postprocessor=self.postprocessor)
        second = evaluate(model, self.loader, self.metrics, postprocessor=self.postprocessor)
        self.assertEqual(first, second)
        self.assertFalse(model.training)
        self.assertFalse(model.bn.training)

    def test_missing_metadata_and_empty_or_malformed_loader_raise_and_restore_mode(self):
        for loader, message in (
            ([], "no images"),
            ([([torch.zeros(3, 8, 8)], [{}])], "image_id and original_size"),
            ([([torch.zeros(3, 8, 8)], [])], "same number"),
        ):
            with self.subTest(message=message):
                model = KnownPredictionModel().train()
                model.bn.eval()
                with self.assertRaisesRegex(ValueError, message):
                    evaluate(model, loader, self.metrics)
                self.assertTrue(model.training)
                self.assertFalse(model.bn.training)
                self.assertEqual(model.calls, [])

    def test_model_failure_still_restores_all_training_flags(self):
        class FailingModel(KnownPredictionModel):
            def forward(self, images):
                raise RuntimeError("test model failure")

        model = FailingModel().train()
        model.bn.eval()
        with self.assertRaisesRegex(RuntimeError, "test model failure"):
            evaluate(model, self.loader, self.metrics)
        self.assertTrue(model.training)
        self.assertFalse(model.bn.training)

    def test_random_augmentation_and_dropped_final_batch_are_rejected(self):
        self.dataset.augmentation = True
        subset_loader = DataLoader(Subset(self.dataset, [0]), collate_fn=collate_fn)
        with self.assertRaisesRegex(ValueError, "augmentation=False"):
            evaluate(KnownPredictionModel(), subset_loader, self.metrics)
        self.dataset.augmentation = False
        loader = DataLoader(self.dataset, batch_size=2, drop_last=True, collate_fn=collate_fn)
        with self.assertRaisesRegex(ValueError, "drop_last=False"):
            evaluate(KnownPredictionModel(), loader, self.metrics)

    def test_real_fcos_outputs_work_with_postprocessor(self):
        model = FCOS()
        # Default prior scores are below .5; this should yield no detections.
        result = evaluate(model, self.loader, self.metrics, postprocessor=self.postprocessor)
        self.assertEqual(result["map"], 0.)
        self.assertTrue(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_report_includes_global_step_global_ap_and_class_ap(self):
        result = evaluate(KnownPredictionModel(), self.loader, self.metrics,
                          postprocessor=self.postprocessor, global_step=2000)
        output = self.output.getvalue()
        self.assertIn("Eval @ iter 2000", output)
        self.assertIn("mAP @[0.50:0.95] : 1.0000", output)
        self.assertIn("mAP @0.50       : 1.0000", output)
        self.assertIn("mAP @0.75       : 1.0000", output)
        self.assertRegex(output, r"person\s+\|\s+1\.0000\s+\|\s+1\.0000")
        self.assertEqual(output.count("Eval @"), 1)
        self.assertAlmostEqual(result["per_class"][1]["ap"], 1.)
        self.assertTrue(all(name in result for name in self.metrics.metric_names))

    def test_undefined_ap_is_printed_as_na_and_step_zero_is_shown(self):
        loader = DataLoader(Subset(self.dataset, [1]), collate_fn=collate_fn)
        result = evaluate(KnownPredictionModel(), loader, self.metrics, global_step=0)
        output = self.output.getvalue()
        self.assertIn("Eval @ iter 0", output)
        self.assertIn("N/A", output)
        self.assertNotIn("-1.0000", output)
        self.assertRegex(output, r"person\s+\|\s+N/A\s+\|\s+N/A")
        self.assertEqual(result["map"], -1.)

    def test_report_without_step_and_silent_evaluation_return_same_results(self):
        model = KnownPredictionModel()
        first = evaluate(model, self.loader, self.metrics, postprocessor=self.postprocessor)
        self.assertIn("Eval - detection validation (COCO-style AP)", self.output.getvalue())
        self.assertNotIn("@ iter", self.output.getvalue())
        self.output.seek(0)
        self.output.truncate(0)
        second = evaluate(model, self.loader, self.metrics,
                          postprocessor=self.postprocessor, verbose=False)
        self.assertEqual(first, second)
        self.assertEqual(self.output.getvalue(), "")

    def test_iteration_trainer_runs_real_validation_and_saves_outputs(self):
        directory = self.root / "checkpoints"
        with patch.multiple(config, CHECKPOINT_DIR=directory, MAX_ITERATIONS=2,
                            CHECKPOINT_INTERVAL=1, VALIDATION_INTERVAL=1,
                            TRAIN_LOG_INTERVAL=0, LR_SCHEDULER=None,
                            GRAD_ACCUM_STEPS=1):
            trainer = Trainer(KnownPredictionModel(), self.loader, device="cpu")
            summary = trainer.train(val_loader=self.loader, metrics=self.metrics,
                                    postprocessor=self.postprocessor)
        self.assertEqual(trainer.global_step, 2)
        self.assertEqual(len(trainer.validation_history), 2)
        self.assertAlmostEqual(trainer.best_map, 1.)
        self.assertGreaterEqual(summary["total"], 0.)
        self.assertTrue(trainer.model.training)
        self.assertTrue(all((directory / name).is_file() for name in
                            ("last_checkpoint.pth", "best_weights.pth", "final_weights.pth")))

    def test_predict_image_rescales_detections_back_to_original_size(self):
        image = Image.new("RGB", (24, 16), "white")
        with patch.multiple(config, VAL_RESIZE_SIZE=8, VAL_RESIZE_MAX_SIZE=32):
            annotated, detections = predict_image(
                KnownPredictionModel().eval(), image, self.postprocessor, torch.device("cpu")
            )
        self.assertEqual(annotated.size, (24, 16))
        # Resized (8, 12) prediction [0, 0, 8, 8] rescales by 2x to [0, 0, 16, 16].
        torch.testing.assert_close(detections["boxes"], torch.tensor([[0., 0., 16., 16.]]))


if __name__ == "__main__":
    unittest.main()
