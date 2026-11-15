"""Minimal FCOS training loop with optimizer and optional epoch scheduler."""

import torch

import config
from loss import FCOSLoss
from target_assignments import TargetAssigner
from utils import batch_images


def build_optimizer(model):
    """Build one optimizer over trainable parameters AFTER moving the model."""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    name = config.OPTIMIZER.lower()
    if name == "sgd":
        return torch.optim.SGD(
            parameters, lr=config.LEARNING_RATE,
            momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            parameters, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
        )
    raise ValueError("OPTIMIZER must be 'sgd' or 'adamw'")


def build_scheduler(optimizer):
    """Return an epoch-based StepLR, or None to keep the learning rate fixed."""
    if config.LR_SCHEDULER is None:
        return None
    if config.LR_SCHEDULER.lower() == "step":
        if not isinstance(config.LR_STEP_SIZE, int) or config.LR_STEP_SIZE <= 0:
            raise ValueError("LR_STEP_SIZE must be a positive number of epochs")
        if not 0 < config.LR_GAMMA <= 1:
            raise ValueError("LR_GAMMA must be in (0, 1]")
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA,
        )
    raise ValueError("LR_SCHEDULER must be None or 'step'")


class Trainer:
    """Coordinate an existing FCOS model and training DataLoader.

    The loader yields (list_of_normalized_images, list_of_COCO_targets).
    The model returns (predictions, FPN_features), as implemented by FCOS.
    device=None selects CUDA when available, otherwise CPU. Move the model
    before building the optimizer so it references parameters on that device.

    Loss/assignment objects may be supplied; defaults use config.py.
    This skeleton uses full precision and provides no metrics, logging,
    validation, checkpointing or distributed training.
    """

    def __init__(self, model, train_loader, device=None, criterion=None, assigner=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.criterion = criterion if criterion is not None else FCOSLoss(
            alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA,
        )
        self.criterion = self.criterion.to(self.device)
        self.assigner = assigner if assigner is not None else TargetAssigner(
            center_sampling_radius=config.CENTER_SAMPLING_RADIUS,
        )

        # Create these ONCE, preserving optimizer momentum/state across epochs.
        self.optimizer = build_optimizer(self.model)
        self.scheduler = build_scheduler(self.optimizer)
        self.epoch = 0
        self.global_step = 0

    def train_one_epoch(self):
        """Update weights over one full loader pass and return mean batch losses.

        Returned values are Python floats, so they do not retain computation
        graphs. These are monitoring summaries, not COCO evaluation metrics.
        Scheduler stepping belongs to train(), after this method completes.
        """
        self.model.train()
        self.criterion.train()
        totals = {"classification": 0.0, "regression": 0.0, "centerness": 0.0, "total": 0.0}
        num_batches = 0

        for images, targets in self.train_loader:
            # Preserve real image sizes, then pad/stack into the backbone input.
            images, image_sizes = batch_images(images)
            images = images.to(self.device)

            # Reset gradients for THIS update; otherwise batches accumulate them.
            self.optimizer.zero_grad(set_to_none=True)
            predictions, features = self.model(images)

            # Assignment moves GT tensors onto the feature device internally.
            # Its no_grad decorator prevents constructing a target gradient graph.
            assigned = self.assigner(features, targets, image_sizes)
            losses = self.criterion(predictions, assigned)
            total_loss = sum(losses.values())

            # Positive/padding masks are applied INSIDE the loss functions.
            # Even a batch without positives can learn background classification.
            total_loss.backward()
            self.optimizer.step()
            self.global_step += 1

            for name, value in losses.items():
                totals[name] += value.detach().item()
            totals["total"] += total_loss.detach().item()
            num_batches += 1

        if num_batches == 0:
            raise ValueError("train_loader produced no batches")
        self.epoch += 1
        return {name: value / num_batches for name, value in totals.items()}

    def train(self, num_epochs=None):
        """Run additional epochs and return one detached loss summary per epoch."""
        if num_epochs is None:
            num_epochs = config.NUM_EPOCHS
        if not isinstance(num_epochs, int) or num_epochs <= 0:
            raise ValueError("num_epochs must be a positive integer")

        history = []
        for _ in range(num_epochs):
            history.append(self.train_one_epoch())
            # This skeleton supports epoch schedulers only, after optimizer updates.
            if self.scheduler is not None:
                self.scheduler.step()
        return history
