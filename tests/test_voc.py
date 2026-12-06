import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import config
from data.dataset import VOCDataset
from data.voc import read_voc_data, resolve_voc_root
from data.transforms import RandomHorizontalFlip, RandomResize
from metrics import COCOMetrics
from models.fcos import FCOS
from target_assignments import TargetAssigner


def make_voc_fixture(root):
    # Build a tiny on-disk VOC layout so tests need neither Kaggle nor downloads.
    root = Path(root) / "VOC_dataset" / "VOCdevkit"
    for year in (2007, 2012):
        directory = root / f"VOC{year}"
        for folder in ("Annotations", "JPEGImages", "ImageSets/Main"):
            (directory / folder).mkdir(parents=True)
        # Reuse keys across years to check that generated image IDs stay unique.
        keys = [f"{index:06d}" for index in range(1, 5)]
        (directory / "ImageSets/Main/trainval.txt").write_text("\n".join(keys))
        (directory / "ImageSets/Main/test.txt").write_text("000005\n")
        for key in keys + ["000005"]:
            Image.new("RGB", (96, 64), "white").save(directory / "JPEGImages" / f"{key}.jpg")
            # Each image has one regular dog and one difficult tvmonitor.
            # Boxes touch image borders to exercise inclusive VOC coordinates.
            xml = f'''<annotation><filename>{key}.jpg</filename>
            <size><width>96</width><height>64</height></size>
            <object><name>dog</name><difficult>0</difficult><bndbox>
            <xmin>1</xmin><ymin>1</ymin><xmax>32</xmax><ymax>32</ymax>
            </bndbox></object>
            <object><name>tvmonitor</name><difficult>1</difficult><bndbox>
            <xmin>65</xmin><ymin>33</ymin><xmax>96</xmax><ymax>64</ymax>
            </bndbox></object></annotation>'''
            (directory / "Annotations" / f"{key}.xml").write_text(xml)
    return root


class VOCTests(unittest.TestCase):
    def setUp(self):
        # Isolate files and config per test; cleanup also runs after failures.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.mount = Path(temporary.name)
        self.root = make_voc_fixture(self.mount)
        settings = patch.multiple(config, VOC_VAL_FRACTION=.25, VOC_SPLIT_SEED=42,
                                  TRAIN_AUGMENTATION=False, VAL_AUGMENTATION=False,
                                  VAL_RESIZE_SIZE=None)
        settings.start()
        self.addCleanup(settings.stop)

    def test_resolves_kaggle_mount_and_vocdevkit_directory(self):
        self.assertEqual(resolve_voc_root(self.mount), self.root)
        self.assertEqual(resolve_voc_root(self.root), self.root)
        with self.assertRaises(FileNotFoundError):
            resolve_voc_root(self.mount / "missing")

    def test_combined_split_is_deterministic_disjoint_and_preserves_rng(self):
        # Dataset construction must reproduce the split without advancing RNGs.
        python_state = random.getstate()
        torch_state = torch.get_rng_state()
        train, _ = read_voc_data(self.root, "train")
        val, _ = read_voc_data(self.root, "val")
        test, _ = read_voc_data(self.root, "test")
        again, _ = read_voc_data(self.root, "train")
        self.assertEqual(train, again)
        self.assertEqual((len(train), len(val), len(test)), (6, 2, 1))
        train_ids = {sample[2] for sample in train}
        val_ids = {sample[2] for sample in val}
        test_ids = {sample[2] for sample in test}
        self.assertFalse(train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
        self.assertEqual(len(train_ids | val_ids), 8)
        self.assertTrue(any("VOC2007" in sample[0] for sample in train))
        self.assertTrue(any("VOC2012" in sample[0] for sample in train))
        self.assertEqual(python_state, random.getstate())
        torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0, atol=0)

    def test_xml_coordinates_and_voc_categories_reach_dataset_targets(self):
        # Verify the actual tensors consumed by assignment, not just parsed XML.
        dataset = VOCDataset(self.root, "test", augmentation=False)
        image, target = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 64, 96))
        self.assertEqual(target["original_size"], (64, 96))
        self.assertEqual(target["labels"].tolist(), [12])
        self.assertEqual(target["boxes"].tolist(), [[0., 0., 32., 32.]])
        self.assertEqual(target["ignore_boxes"].tolist(), [[64., 32., 32., 32.]])
        self.assertEqual(len(dataset.category_ids), 20)
        self.assertEqual(dataset.annotations["categories"][11]["name"], "dog")
        self.assertEqual(dataset.annotations["annotations"][1]["iscrowd"], 1)

    def test_empty_objects_are_kept_and_missing_files_fail_explicitly(self):
        xml = self.root / "VOC2007/Annotations/000005.xml"
        xml.write_text('<annotation><filename>000005.jpg</filename><size><width>96</width><height>64</height></size></annotation>')
        dataset = VOCDataset(self.root, "test")
        _, target = dataset[0]
        self.assertEqual(tuple(target["boxes"].shape), (0, 4))
        self.assertEqual(tuple(target["ignore_boxes"].shape), (0, 4))
        (self.root / "VOC2007/JPEGImages/000005.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            VOCDataset(self.root, "test")

    def test_invalid_xml_class_and_box_are_rejected(self):
        xml = self.root / "VOC2007/Annotations/000005.xml"
        original = xml.read_text()
        xml.write_text(original.replace("<name>dog</name>", "<name>unknown</name>"))
        with self.assertRaises(ValueError):
            read_voc_data(self.root, "test")
        xml.write_text(original.replace("<xmin>1</xmin>", "<xmin>0</xmin>"))
        with self.assertRaises(ValueError):
            read_voc_data(self.root, "test")

    def test_ignored_boxes_follow_flip_and_resize(self):
        dataset = VOCDataset(self.root, "test")
        _, target = dataset[0]
        image = Image.new("RGB", (96, 64))
        image, target = RandomHorizontalFlip(p=1)(image, target)
        self.assertEqual(target["boxes"].tolist(), [[64., 0., 32., 32.]])
        self.assertEqual(target["ignore_boxes"].tolist(), [[0., 32., 32., 32.]])
        _, target = RandomResize(sizes=(32,), max_size=48)(image, target)
        self.assertEqual(target["boxes"].tolist(), [[32., 0., 16., 16.]])
        self.assertEqual(target["ignore_boxes"].tolist(), [[0., 16., 16., 16.]])

    def test_assignment_keeps_voc_class_12_and_ignores_difficult_regions(self):
        dataset = VOCDataset(self.root, "test")
        _, target = dataset[0]
        features = {name: torch.zeros(1, 1, max(1, 64 // stride), max(1, 96 // stride))
                    for name, stride in zip(TargetAssigner.level_names, TargetAssigner.strides)}
        assigned = TargetAssigner()(features, [target], [(64, 96)])
        self.assertEqual(assigned["labels"][0, 0].item(), 12)
        # P3 has width 12; row 4, column 8 is inside the difficult box.
        self.assertEqual(assigned["labels"][0, 4 * 12 + 8].item(), -1)
        # A difficult region covering the whole image must not erase positives.
        target["ignore_boxes"] = torch.tensor([[0., 0., 96., 64.]])
        assigned = TargetAssigner()(features, [target], [(64, 96)])
        self.assertEqual(assigned["labels"][0, 0].item(), 12)

    def test_coco_style_metrics_use_voc_mapping_and_difficult_ignore(self):
        # A confident detection of difficult GT must not penalize the regular AP.
        dataset = VOCDataset(self.root, "test")
        metrics = COCOMetrics(dataset.annotations, category_ids=dataset.category_ids)
        metrics.update([{"boxes": torch.tensor([[0., 0., 32., 32.], [64., 32., 96., 64.]]),
                         "scores": torch.tensor([.9, .99]), "labels": torch.tensor([12, 20])}],
                       [dataset.samples[0][2]])
        results = metrics.compute()
        self.assertAlmostEqual(results["map"], 1.)
        self.assertEqual(results["per_class"][12]["name"], "dog")
        self.assertEqual(results["per_class"][20]["ap"], -1.)

    def test_default_fcos_has_twenty_class_outputs(self):
        model = FCOS()
        self.assertEqual(model.head.cls_logits.out_channels, 20)

    def test_validation_dataset_resizes_deterministically_while_preserving_original_size(self):
        with patch.multiple(config, VAL_RESIZE_SIZE=128, VAL_RESIZE_MAX_SIZE=192):
            dataset = VOCDataset(self.root, "val", augmentation=False)
            image, target = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 128, 192))
        self.assertEqual(target["original_size"], (64, 96))
        self.assertEqual(target["boxes"].tolist(), [[0., 0., 64., 64.]])
        self.assertEqual(target["ignore_boxes"].tolist(), [[128., 64., 64., 64.]])


if __name__ == "__main__":
    unittest.main()
