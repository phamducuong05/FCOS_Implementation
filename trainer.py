"""Iteration-based FCOS training, validation and checkpoint orchestration."""

import math
from pathlib import Path

import torch

import config
from checkpoint import load_checkpoint, save_checkpoint, save_weights
from data.sampler import ResumableBatchSampler
from evaluate import evaluate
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
    """Return an iteration-based StepLR, or None for a fixed learning rate."""
    if config.LR_SCHEDULER is None:
        return None
    if config.LR_SCHEDULER.lower() == "step":
        if not isinstance(config.LR_STEP_SIZE, int) or config.LR_STEP_SIZE <= 0:
            raise ValueError("LR_STEP_SIZE must be a positive number of iterations")
        if not 0 < config.LR_GAMMA <= 1:
            raise ValueError("LR_GAMMA must be in (0, 1]")
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA,
        )
    raise ValueError("LR_SCHEDULER must be None or 'step'")


class Trainer:
    """Train until an absolute global-step target, cycling a finite DataLoader.

    The loader yields normalized image lists and COCO targets; FCOS returns
    (predictions, FPN_features). Padding, assignment and loss stay outside FCOS.
    Optimizer and optional StepLR are created once, AFTER moving the model.
    Scheduler steps after EVERY optimizer update, not after a data pass.

    train() optionally evaluates and selects best weights by results['map'].
    CHECKPOINT_INTERVAL and VALIDATION_INTERVAL are independent. Checkpoints
    contain optimizer/scheduler state and step counters. With a loader built using
    resumable=True, they also preserve data order and the completed-batch cursor.
    Conventional loaders cannot recover data order. No RNG state is restored.
    This trainer uses full precision, with no AMP or distributed training.
    """

    def __init__(self, model, train_loader, device=None, criterion=None, assigner=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        sampler = getattr(train_loader, "batch_sampler", None)
        self.batch_sampler = sampler if isinstance(sampler, ResumableBatchSampler) else None
        if self.batch_sampler is not None and not getattr(train_loader, "in_order", True):
            raise ValueError("resumable sampling requires DataLoader in_order=True")
        self.criterion = criterion if criterion is not None else FCOSLoss(
            alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA,
        )
        self.criterion = self.criterion.to(self.device)
        self.assigner = assigner if assigner is not None else TargetAssigner(
            center_sampling_radius=config.CENTER_SAMPLING_RADIUS,
        )
        self.optimizer = build_optimizer(self.model)
        self.scheduler = build_scheduler(self.optimizer)
        self.global_step = 0
        self.best_map = None
        self.validation_pending = False
        self.validation_history = []
        self._train_iterator = None
        self._last_learning_rates = []

    def _next_batch(self):
        """Restart the loader without caching images when a data pass ends."""
        if self._train_iterator is None:
            self._train_iterator = iter(self.train_loader)
        try:
            return next(self._train_iterator)
        except StopIteration:
            self._train_iterator = iter(self.train_loader)
            try:
                return next(self._train_iterator)
            except StopIteration:
                raise ValueError("train_loader produced no batches; it must be nonempty and re-iterable") from None

    def train_one_step(self):
        """Run ONE optimizer/scheduler update and return detached branch losses."""
        self.model.train()
        self.criterion.train()
        images, targets = self._next_batch()
        images, image_sizes = batch_images(images)
        images = images.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        predictions, features = self.model(images)
        assigned = self.assigner(features, targets, image_sizes)
        losses = self.criterion(predictions, assigned)
        total_loss = sum(losses.values())
        total_loss.backward()

        # Log the LR USED by this update, before StepLR changes the next LR.
        self._last_learning_rates = [group["lr"] for group in self.optimizer.param_groups]
        self.optimizer.step()
        self.global_step += 1
        if self.scheduler is not None:
            self.scheduler.step()
        if self.batch_sampler is not None:
            # Reading/prefetching a batch does not mean it trained. Commit only
            # after the update succeeds, before any checkpoint can be saved.
            self.batch_sampler.mark_batch_complete()
        values = {name: value.detach().item() for name, value in losses.items()}
        values["total"] = total_loss.detach().item()
        return values

    def _print_training_log(self, losses, learning_rates, updates=None):
        """Print batch losses or a mean over updates in this train() call."""
        rates = [f"{rate:.6g}" for rate in learning_rates]
        lr_text = rates[0] if len(rates) == 1 else f"[{', '.join(rates)}]"
        scope = "batch" if updates is None else "run mean"
        progress = "" if updates is None else f" | updates_this_run={updates}"
        lr_label = "lr" if updates is None else "lr(next)"
        loss_text = " | ".join(f"{name}={losses[name]:.4f}"
                               for name in ("classification", "regression", "centerness", "total"))
        print(f"Train | iter={self.global_step}{progress} | {lr_label}={lr_text}"
              f" | loss({scope}): {loss_text}", flush=True)

    def _save_checkpoint(self, directory):
        if directory is not None:
            save_checkpoint(self.model, self.optimizer, directory / "last_checkpoint.pth",
                            scheduler=self.scheduler, global_step=self.global_step,
                            best_map=self.best_map, validation_pending=self.validation_pending,
                            sampler=self.batch_sampler)

    def _validate(self, val_loader, metrics, postprocessor, directory):
        """Validate the current model, update best weights and clear pending work."""
        results = evaluate(self.model, val_loader, metrics, device=self.device,
                           postprocessor=postprocessor, global_step=self.global_step)
        score = float(results["map"])
        # COCO returns -1 when no eligible GT exists. It must not become 'best'.
        if math.isfinite(score) and 0 <= score <= 1 and (self.best_map is None or score > self.best_map):
            if directory is not None:
                save_weights(self.model, directory / "best_weights.pth")
            self.best_map = score
        self.validation_history.append({"global_step": self.global_step, "metrics": results})
        self.validation_pending = False

    def resume(self, path):
        """Restore model/optimizer/scheduler/progress and optional sampling state.

        The next train(max_iterations=N) stops at total step N, not N additional
        updates. Keep the previous best_weights.pth separately when moving runs:
        a resume checkpoint contains the latest model and the historical best score.
        A resumable loader restores the old order and continues at the next
        unfinished batch. An old checkpoint without sampling state requires a
        conventional loader; its previous data position cannot be recovered.
        """
        progress = load_checkpoint(self.model, self.optimizer, path, scheduler=self.scheduler,
                                   sampler=self.batch_sampler)
        self.global_step = progress["global_step"]
        self.best_map = progress["best_map"]
        self.validation_pending = progress["validation_pending"]
        # Discard any old/prefetched batches; the new iterator uses restored order.
        self._train_iterator = None
        self.validation_history = []
        return progress

    def train(self, max_iterations=None, *, val_loader=None, metrics=None, postprocessor=None):
        """Train to an ABSOLUTE step target, returning mean losses for this call.

        Default target/intervals come from config.py. Supply BOTH val_loader and
        COCOMetrics to enable validation; it runs periodically and at the target.
        Best is selected by COCO mAP@[.50:.95], strictly improving (ties keep best).
        Full validation frequency is separate from periodic checkpoint frequency.

        Save last_checkpoint before long validation and again afterwards. A
        checkpoint marked validation_pending retries validation on resume before
        another update. final_weights is written only after successful completion.
        CHECKPOINT_DIR=None disables file writes. The returned dict keeps the
        four loss keys; an already-reached target returns {} without extra updates.
        Detailed validation results are retained in self.validation_history.
        """
        if max_iterations is None:
            max_iterations = config.MAX_ITERATIONS
        if (isinstance(max_iterations, bool) or not isinstance(max_iterations, int)
                or max_iterations <= 0 or max_iterations < self.global_step):
            raise ValueError("max_iterations must be a positive integer >= global_step")
        if (val_loader is None) != (metrics is None):
            raise ValueError("supply both val_loader and metrics, or neither")
        if self.validation_pending and val_loader is None:
            raise ValueError("checkpoint has pending validation; supply val_loader and metrics")
        for name in ("TRAIN_LOG_INTERVAL", "CHECKPOINT_INTERVAL", "VALIDATION_INTERVAL"):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        directory = Path(config.CHECKPOINT_DIR) if config.CHECKPOINT_DIR is not None else None
        if self.validation_pending:
            self._validate(val_loader, metrics, postprocessor, directory)
            self._save_checkpoint(directory)

        totals = dict.fromkeys(("classification", "regression", "centerness", "total"), 0.)
        updates = 0
        while self.global_step < max_iterations:
            losses = self.train_one_step()
            updates += 1
            for name, value in losses.items():
                totals[name] += value
            if config.TRAIN_LOG_INTERVAL > 0 and (updates == 1 or self.global_step % config.TRAIN_LOG_INTERVAL == 0):
                self._print_training_log(losses, self._last_learning_rates)

            final_step = self.global_step == max_iterations
            validate_now = val_loader is not None and (
                final_step or (config.VALIDATION_INTERVAL > 0 and self.global_step % config.VALIDATION_INTERVAL == 0)
            )
            save_now = final_step or (config.CHECKPOINT_INTERVAL > 0 and self.global_step % config.CHECKPOINT_INTERVAL == 0)
            self.validation_pending = validate_now
            if save_now or validate_now:
                self._save_checkpoint(directory)
            if validate_now:
                self._validate(val_loader, metrics, postprocessor, directory)
                self._save_checkpoint(directory)

        if directory is not None:
            save_weights(self.model, directory / "final_weights.pth")
        summary = {name: value / updates for name, value in totals.items()} if updates else {}
        if updates and config.TRAIN_LOG_INTERVAL > 0:
            self._print_training_log(summary, [group["lr"] for group in self.optimizer.param_groups], updates=updates)
        return summary
