import numpy as np
import torch
from PIL import Image, ImageEnhance

import config


class Compose:
    """Apply transforms to an image and its detection target together."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class ToTensor:
    """Convert a PIL RGB image to float32 [C, H, W] in [0, 1]."""

    def __call__(self, image, target):
        image_array = np.array(image.convert("RGB"))
        image = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0
        return image, target


class Normalize:
    """Normalize each RGB channel of a float32 [C, H, W] image."""

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image, target):
        image = (image - self.mean) / self.std
        return image, target


class RandomHorizontalFlip:
    """Flip the image and COCO [x, y, width, height] boxes together."""

    def __init__(self, p=config.HORIZONTAL_FLIP_PROB):
        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        self.p = p

    def __call__(self, image, target):
        if torch.rand(()).item() >= self.p:
            return image, target

        width = image.width
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        target = dict(target)
        for key in ("boxes", "ignore_boxes"):
            if key in target:
                boxes = target[key].clone()
                boxes[:, 0] = width - boxes[:, 0] - boxes[:, 2]
                target[key] = boxes
        return image, target


class ColorJitter:
    """Randomly change brightness, contrast, and saturation without moving boxes."""

    def __init__(
        self,
        brightness=config.COLOR_JITTER_BRIGHTNESS,
        contrast=config.COLOR_JITTER_CONTRAST,
        saturation=config.COLOR_JITTER_SATURATION,
    ):
        if min(brightness, contrast, saturation) < 0:
            raise ValueError("Color jitter strengths must be nonnegative")
        self.adjustments = (
            (ImageEnhance.Brightness, brightness),
            (ImageEnhance.Contrast, contrast),
            (ImageEnhance.Color, saturation),
        )

    def __call__(self, image, target):
        for index in torch.randperm(len(self.adjustments)).tolist():
            enhancer, strength = self.adjustments[index]
            lower = max(0.0, 1.0 - strength)
            upper = 1.0 + strength
            factor = lower + torch.rand(()).item() * (upper - lower)
            image = enhancer(image).enhance(factor)
        return image, target


class RandomResize:
    """Choose a short-side size, preserve aspect ratio, and scale XYWH boxes.

    The long side is capped by max_size. Rounding may slightly change the
    aspect ratio, so boxes use the actual width and height scale factors.
    """

    def __init__(self, sizes=config.RESIZE_SIZES, max_size=config.RESIZE_MAX_SIZE):
        if not sizes or any(size <= 0 for size in sizes) or max_size <= 0:
            raise ValueError("sizes and max_size must be positive")
        self.sizes = tuple(sizes)
        self.max_size = max_size

    def __call__(self, image, target):
        width, height = image.size
        short_side = (
            self.sizes[0] if len(self.sizes) == 1
            else self.sizes[torch.randint(len(self.sizes), ()).item()]
        )
        scale = min(short_side / min(width, height), self.max_size / max(width, height))
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

        if target is None:
            return image, None

        boxes = target["boxes"]
        scale_factors = boxes.new_tensor(
            [new_width / width, new_height / height] * 2
        )
        target = dict(target)
        for key in ("boxes", "ignore_boxes"):
            if key in target:
                target[key] = target[key] * scale_factors
        return image, target


def get_transform(augmentation=False):
    transforms = []
    if augmentation:
        transforms.extend(
            [
                RandomHorizontalFlip(p=config.HORIZONTAL_FLIP_PROB),
                ColorJitter(
                    brightness=config.COLOR_JITTER_BRIGHTNESS,
                    contrast=config.COLOR_JITTER_CONTRAST,
                    saturation=config.COLOR_JITTER_SATURATION,
                ),
                RandomResize(sizes=config.RESIZE_SIZES, max_size=config.RESIZE_MAX_SIZE),
            ]
        )
    elif config.VAL_RESIZE_SIZE is not None:
        transforms.append(
            RandomResize(sizes=(config.VAL_RESIZE_SIZE,), max_size=config.VAL_RESIZE_MAX_SIZE)
        )
    transforms.append(ToTensor())
    transforms.append(Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD))
    return Compose(transforms)
