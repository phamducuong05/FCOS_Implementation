"""Shared settings for COCO data, image transforms and the training skeleton."""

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

# Training settings. These are initial values to exercise the training loop.
NUM_EPOCHS = 1
OPTIMIZER = "sgd"  # "sgd" or "adamw".
LEARNING_RATE = 0.001
MOMENTUM = 0.9  # Used only by SGD.
WEIGHT_DECAY = 0.0001

# Print the first batch of each epoch, every N global steps, and an epoch mean.
# Set to 1 for every batch or 0 to disable all training logs.
TRAIN_LOG_INTERVAL = 20

# Optional epoch-based scheduler. Set LR_SCHEDULER = "step" to enable StepLR.
LR_SCHEDULER = None
LR_STEP_SIZE = 10
LR_GAMMA = 0.1

# Loss and assignment defaults used when the trainer builds these objects.
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
CENTER_SAMPLING_RADIUS = 0.0

# Detection post-processing. Score threshold applies to sqrt(class * centerness).
POST_SCORE_THRESHOLD = 0.05
POST_NMS_THRESHOLD = 0.6
POST_PRE_NMS_TOPK = 1000  # Per image and FPN level, across class candidates.
POST_MAX_DETECTIONS = 100  # Per image, after merging all levels and class NMS.
POST_MIN_BOX_SIZE = 0.0
