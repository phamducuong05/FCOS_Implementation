"""Shared settings for COCO data loading and image augmentation."""

from pathlib import Path


COCO_ROOT = Path("/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017")

# DataLoader settings. Start with zero workers for local and notebook use.
TRAIN_BATCH_SIZE = 2
VAL_BATCH_SIZE = 2
NUM_WORKERS = 0
PIN_MEMORY = False
TRAIN_SHUFFLE = True
VAL_SHUFFLE = False
TRAIN_DROP_LAST = False
VAL_DROP_LAST = False

# Dataset defaults; an explicit augmentation argument overrides these values.
TRAIN_AUGMENTATION = True
VAL_AUGMENTATION = False

# RGB normalization settings. Applied to every image after conversion to [0, 1].
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

# Augmentation settings. These apply when augmentation is enabled.
HORIZONTAL_FLIP_PROB = 0.5
COLOR_JITTER_BRIGHTNESS = 0.2
COLOR_JITTER_CONTRAST = 0.2
COLOR_JITTER_SATURATION = 0.2
RESIZE_SIZES = (640, 672, 704, 736, 768, 800)
RESIZE_MAX_SIZE = 1333
