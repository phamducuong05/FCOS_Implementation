import unittest
from unittest.mock import patch

import torch
from PIL import Image

import config
from data.transforms import Normalize, get_transform


class NormalizeTests(unittest.TestCase):
    def test_normalizes_channels_without_modifying_image_or_target(self):
        image = torch.tensor([0.25, 0.5, 1.0]).view(3, 1, 1).expand(3, 2, 4).clone()
        original = image.clone()
        target = {
            "boxes": torch.tensor([[0.0, 0.0, 2.0, 1.0]]),
            "labels": torch.tensor([1]),
        }
        original_boxes = target["boxes"].clone()
        original_labels = target["labels"].clone()

        output, output_target = Normalize(
            mean=(0.5, 0.25, 0.5), std=(0.25, 0.5, 0.25)
        )(image, target)

        expected = torch.tensor([-1.0, 0.5, 2.0]).view(3, 1, 1).expand_as(image)
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(image, original)
        self.assertIs(output_target, target)
        torch.testing.assert_close(target["boxes"], original_boxes)
        torch.testing.assert_close(target["labels"], original_labels)

    def test_pipeline_normalizes_with_and_without_augmentation(self):
        image = Image.new("RGB", (3, 2), color=(64, 128, 255))
        pixels = torch.tensor([64, 128, 255], dtype=torch.float32) / 255.0
        expected = (
            (pixels - torch.tensor(config.IMAGE_MEAN)) / torch.tensor(config.IMAGE_STD)
        ).view(3, 1, 1).expand(3, 2, 3)

        # Keep augmentation neutral to check exact pixel values in both branches.
        with patch.multiple(
            config,
            HORIZONTAL_FLIP_PROB=0.0,
            COLOR_JITTER_BRIGHTNESS=0.0,
            COLOR_JITTER_CONTRAST=0.0,
            COLOR_JITTER_SATURATION=0.0,
            RESIZE_SIZES=(2,),
            RESIZE_MAX_SIZE=3,
            VAL_RESIZE_SIZE=2,
            VAL_RESIZE_MAX_SIZE=3,
        ):
            for augmentation in (False, True):
                with self.subTest(augmentation=augmentation):
                    target = {
                        "boxes": torch.empty((0, 4)),
                        "labels": torch.empty((0,), dtype=torch.int64),
                    }
                    output, output_target = get_transform(augmentation)(image, target)

                    torch.testing.assert_close(output, expected)
                    self.assertEqual(output.dtype, torch.float32)
                    torch.testing.assert_close(output_target["boxes"], target["boxes"])
                    torch.testing.assert_close(output_target["labels"], target["labels"])

    def test_validation_transform_resizes_deterministically_and_handles_none_target(self):
        image = Image.new("RGB", (120, 80), color=(32, 64, 96))
        target = {
            "boxes": torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            "ignore_boxes": torch.tensor([[60.0, 40.0, 20.0, 10.0]]),
            "labels": torch.tensor([1]),
        }
        with patch.multiple(config, VAL_RESIZE_SIZE=160, VAL_RESIZE_MAX_SIZE=240):
            rng_before = torch.get_rng_state()
            output, output_target = get_transform(augmentation=False)(image, target)
            torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
            self.assertEqual(tuple(output.shape), (3, 160, 240))
            torch.testing.assert_close(output_target["boxes"], torch.tensor([[20.0, 40.0, 60.0, 80.0]]))
            torch.testing.assert_close(output_target["ignore_boxes"], torch.tensor([[120.0, 80.0, 40.0, 20.0]]))

            inference_image, inference_target = get_transform(augmentation=False)(image, None)
            self.assertEqual(tuple(inference_image.shape), (3, 160, 240))
            self.assertIsNone(inference_target)

        with patch.object(config, "VAL_RESIZE_SIZE", None):
            unresized, _ = get_transform(augmentation=False)(image, None)
            self.assertEqual(tuple(unresized.shape), (3, 80, 120))


if __name__ == "__main__":
    unittest.main()
