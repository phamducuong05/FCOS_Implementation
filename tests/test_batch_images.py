import unittest

import torch

from target_assignments import TargetAssigner
from utils import batch_images


class BatchImagesTests(unittest.TestCase):
    def test_pads_to_batch_maxima_and_preserves_pixels_sizes_dtype_and_device(self):
        # The tallest and widest images are different; channel/pixel values vary.
        images = [
            torch.arange(3 * 17 * 35, dtype=torch.float64).reshape(3, 17, 35),
            -torch.ones(3, 33, 9, dtype=torch.float64),
        ]
        originals = [image.clone() for image in images]
        batched, sizes = batch_images(images)

        self.assertEqual(batched.shape, (2, 3, 64, 64))
        self.assertEqual(sizes, [(17, 35), (33, 9)])
        self.assertEqual(batched.dtype, images[0].dtype)
        self.assertEqual(batched.device, images[0].device)
        for index, (height, width) in enumerate(sizes):
            torch.testing.assert_close(batched[index, :, :height, :width], originals[index])
            self.assertTrue((batched[index, :, height:, :] == 0).all())
            self.assertTrue((batched[index, :, :, width:] == 0).all())
            torch.testing.assert_close(images[index], originals[index])

    def test_single_divisible_image_gets_no_extra_padding(self):
        image = torch.randn(3, 32, 64)
        batched, sizes = batch_images([image])
        self.assertEqual(batched.shape, (1, 3, 32, 64))
        self.assertEqual(sizes, [(32, 64)])
        torch.testing.assert_close(batched[0], image)

    def test_custom_divisibility_and_separate_batches_have_independent_sizes(self):
        first, _ = batch_images([torch.ones(3, 7, 9)], size_divisible=8)
        second, _ = batch_images([torch.ones(3, 3, 4)], size_divisible=1)
        self.assertEqual(first.shape, (1, 3, 8, 16))
        self.assertEqual(second.shape, (1, 3, 3, 4))

    def test_unpadded_sizes_make_assignment_ignore_padded_points(self):
        batched, sizes = batch_images([torch.ones(3, 12, 12), torch.ones(3, 32, 32)])
        self.assertEqual(batched.shape, (2, 3, 32, 32))
        features = {
            name: torch.zeros(2, 1, (32 + stride - 1) // stride, (32 + stride - 1) // stride)
            for name, stride in zip(TargetAssigner.level_names, TargetAssigner.strides)
        }
        empty_target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)}
        result = TargetAssigner()(features, [empty_target, empty_target], sizes)
        # P3 points begin at (4,4), (12,4), ... . The second is padding only
        # for the first image; for the second image it is valid background.
        self.assertEqual(result["labels"][0, 0].item(), 0)
        self.assertEqual(result["labels"][0, 1].item(), -1)
        self.assertEqual(result["labels"][1, 1].item(), 0)

    def test_invalid_input_is_rejected(self):
        image = torch.ones(3, 8, 8)
        for images, divisor in (
            ([], 32), ([image], 0), ([image], -1), ([image], 1.5),
            ([torch.ones(1, 8, 8)], 32), ([torch.empty(3, 0, 8)], 32),
            ([image, image.double()], 32),
        ):
            with self.subTest(divisor=divisor, count=len(images)), self.assertRaises(ValueError):
                batch_images(images, size_divisible=divisor)


if __name__ == "__main__":
    unittest.main()
