import torch
from PIL import Image
from torch.utils.data import Dataset

import config

from .read_data import read_data
from .transforms import get_transform


class COCODataset(Dataset):
    """Load COCO images and bounding boxes with optional augmentation.

    Images are RGB float32 tensors [C, H, W] in [0, 1]. Targets contain
    boxes [N, 4] in COCO format [x, y, width, height] and labels [N]
    containing the original COCO category IDs. When augmentation is None,
    use the train or val default from config.py.
    """

    def __init__(self, coco_root=None, split="train", augmentation=None):
        self.samples = read_data(coco_root=coco_root, split=split)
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
        image_path, annotations = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        target = {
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
