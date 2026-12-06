"""Shared settings for VOC0712 data, image transforms and training."""

from pathlib import Path


VOC_ROOT = Path("/kaggle/input/voc0712/VOC_dataset/VOCdevkit")
VOC_VAL_FRACTION = 0.1
VOC_SPLIT_SEED = 42
VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
NUM_CLASSES = len(VOC_CLASSES)
CATEGORY_IDS = tuple(range(1, NUM_CLASSES + 1))
# Retained only for the optional legacy COCO reader.
COCO_ROOT = Path("/kaggle/input/coco-2017-dataset/coco2017")

# Start with batch size 2 on a single GPU; lower it to 1 if VRAM is still tight.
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
# Deterministic resize for validation, test, and inference (None keeps original size).
VAL_RESIZE_SIZE = 800
VAL_RESIZE_MAX_SIZE = 1333

# Initial experiment budget, not a full COCO convergence recipe.
# An iteration is one optimizer update; this target is absolute when resuming.
MAX_ITERATIONS = 10000
# Accumulate gradients across N micro-batches before each optimizer update.
# Effective batch size = TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS.
GRAD_ACCUM_STEPS = 4
# Backbone freezing for small-batch detection training.
# FREEZE_BACKBONE_STAGES=2 freezes stem (conv1/bn1) and layer1 while fine-tuning layer2-4.
FREEZE_BACKBONE_BN = True
FREEZE_BACKBONE_STAGES = 2
# CUDA mixed precision: FP16 convolutions with FP32 parameters and losses.
# CPU runs stay in FP32. Set False to compare against full-precision training.
AMP_ENABLED = True
OPTIMIZER = "sgd"  # "sgd" or "adamw".
LEARNING_RATE = 0.001
MOMENTUM = 0.9  # Used only by SGD.
WEIGHT_DECAY = 0.0001

# Print the first update of a run, every N global steps and a run mean.
# Set to 1 for every update or 0 to disable training logs.
TRAIN_LOG_INTERVAL = 50
# Save batch losses/LR at log steps and at the last successful update.
# None disables the history file; checkpoint writes must also be enabled.
TRAIN_HISTORY_FILE = Path("training_history.jsonl")

# Report global iterations 1..50 once, including startup and data loading.
# Independent of loss logging; None disables both timing and its JSON report.
TRAIN_TIMING_FILE = Path("training_timing.json")

# Optional iteration-based scheduler ("cosine", "step", or None).
# Step AFTER every optimizer update.
LR_SCHEDULER = "cosine"
LR_STEP_SIZE = 5000
LR_GAMMA = 0.1
# CosineAnnealingLR settings. LR_COSINE_T_MAX=None uses MAX_ITERATIONS.
LR_COSINE_T_MAX = None
LR_ETA_MIN = 0.0
# Linear warmup before the main scheduler. Set 0 to disable warmup.
LR_WARMUP_ITERATIONS = 500
LR_WARMUP_FACTOR = 0.1

# Full validation is independent of checkpoint frequency. It also runs at the
# final iteration when a validation loader/metrics are supplied. 0: final only.
VALIDATION_INTERVAL = 1000
# Count validation checks, not training iterations. 0 disables early stopping.
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 0.001
# 0 disables periodic saves; validation/final boundaries still save checkpoints.
CHECKPOINT_INTERVAL = 1000
# Relative to the run directory (normally /kaggle/working on Kaggle).
# Set to None to disable checkpoint/weight writes, e.g. for small loop tests.
CHECKPOINT_DIR = Path("checkpoints")

# Loss and assignment defaults used when the trainer builds these objects.
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
CENTER_SAMPLING_RADIUS = 1.5

# Detection post-processing. Score threshold applies to sqrt(class * centerness).
POST_SCORE_THRESHOLD = 0.05
POST_NMS_THRESHOLD = 0.6
POST_PRE_NMS_TOPK = 1000  # Per image and FPN level, across class candidates.
POST_MAX_DETECTIONS = 100  # Per image, after merging all levels and class NMS.
POST_MIN_BOX_SIZE = 0.0
