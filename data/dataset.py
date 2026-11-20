import torch
from PIL import Image
from torch.utils.data import Dataset

import config

from .read_data import read_data
from .transforms import get_transform
from .voc import read_voc_data, resolve_voc_root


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


class VOCDataset(Dataset):
    def __init__(self, voc_root=None, split="train", augmentation=None):
        self.root = resolve_voc_root(voc_root)
        # Keep per-image samples for training and original GT for evaluation.
        self.samples, self.annotations = read_voc_data(self.root, split)
        self.split = split
        # Model label k uses classification channel k - 1, for k in 1..20.
        self.category_ids = tuple(range(1, len(config.VOC_CLASSES) + 1))
        # Explicit augmentation overrides the train/validation defaults.
        self.augmentation = (config.TRAIN_AUGMENTATION if split == "train" else config.VAL_AUGMENTATION
                             ) if augmentation is None else augmentation
        self.transforms = get_transform(augmentation=self.augmentation)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, annotations, image_id = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        # Difficult boxes must not become positives or ordinary background.
        # Keep them separately so assignment can ignore points in these regions.
        regular = [ann for ann in annotations if not ann["difficult"]]
        difficult = [ann for ann in annotations if ann["difficult"]]
        # boxes/ignore_boxes are XYWH tensors [N, 4]; reshape also handles N=0.
        # original_size and image_id let evaluation map predictions back to GT.
        target = {
            "image_id": image_id, "original_size": (image.height, image.width),
            "boxes": torch.tensor([ann["bbox"] for ann in regular], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([ann["category_id"] for ann in regular], dtype=torch.int64),
            "ignore_boxes": torch.tensor([ann["bbox"] for ann in difficult], dtype=torch.float32).reshape(-1, 4),
        }
        # Spatial transforms update regular and ignored boxes together.
        return self.transforms(image, target)
