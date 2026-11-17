import torch
from PIL import Image
from torch.utils.data import Dataset

import config

from .read_data import read_data
from .transforms import get_transform


class COCODataset(Dataset):
    """Load COCO images and bounding boxes with optional augmentation.

    Images are normalized RGB float32 tensors [C, H, W], using IMAGE_MEAN
    and IMAGE_STD from config.py after scaling pixels to [0, 1]. Targets contain
    boxes [N, 4] in COCO format [x, y, width, height] and labels [N]
    containing the original COCO category IDs. Targets also contain image_id
    (an integer from the JSON) and original_size (height, width) BEFORE any
    transforms. These fields let evaluation identify GT and undo resize.
    When augmentation is None,
    use the train or val default from config.py.
    """

    def __init__(self, coco_root=None, split="train", augmentation=None):
        self.samples = read_data(coco_root=coco_root, split=split, include_image_ids=True)
        self.split = split
        if augmentation is None:
            augmentation = (
                config.TRAIN_AUGMENTATION if split == "train" else config.VAL_AUGMENTATION
            )
        self.augmentation = augmentation
        self.transforms = get_transform(augmentation=augmentation)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, annotations, image_id = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
        original_size = (image.height, image.width)

        target = {
            "image_id": image_id,
            "original_size": original_size,
            "boxes": torch.tensor(
                [annotation["bbox"] for annotation in annotations],
                dtype=torch.float32,
            ).reshape(-1, 4),
            "labels": torch.tensor(
                [annotation["category_id"] for annotation in annotations],
                dtype=torch.int64,
            ),
        }

        return self.transforms(image, target)
