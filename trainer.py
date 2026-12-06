"""Iteration-based FCOS training, validation and checkpoint orchestration."""

import json
import math
from pathlib import Path
from time import perf_counter

import torch

import config
from checkpoint import load_checkpoint, save_checkpoint, save_weights
from data.sampler import ResumableBatchSampler
from evaluate import evaluate
from loss import FCOSLoss
from target_assignments import TargetAssigner
from training_monitor import EarlyStopping, TrainingHistory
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
    """Return an iteration-based scheduler ('step', 'cosine'), with optional warmup, or None."""
    if config.LR_SCHEDULER is None:
        return None
    if not isinstance(config.LR_SCHEDULER, str):
        raise ValueError("LR_SCHEDULER must be None, 'step', or 'cosine'")
    name = config.LR_SCHEDULER.lower()
    if name not in ("step", "cosine"):
        raise ValueError("LR_SCHEDULER must be None, 'step', or 'cosine'")

    warmup_iters = config.LR_WARMUP_ITERATIONS
    if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0:
        raise ValueError("LR_WARMUP_ITERATIONS must be a nonnegative integer")
    warmup_factor = config.LR_WARMUP_FACTOR
    if warmup_iters > 0:
        if (isinstance(warmup_factor, bool) or not isinstance(warmup_factor, (int, float))
                or not math.isfinite(warmup_factor) or not 0 < warmup_factor <= 1):
            raise ValueError("LR_WARMUP_FACTOR must be in (0, 1]")

    if name == "step":
        if (isinstance(config.LR_STEP_SIZE, bool)
                or not isinstance(config.LR_STEP_SIZE, int) or config.LR_STEP_SIZE <= 0):
            raise ValueError("LR_STEP_SIZE must be a positive number of iterations")
        if isinstance(config.LR_GAMMA, bool) or not 0 < config.LR_GAMMA <= 1:
            raise ValueError("LR_GAMMA must be in (0, 1]")
        make_main = lambda: torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA,
        )
    else:
        t_max = config.MAX_ITERATIONS if config.LR_COSINE_T_MAX is None else config.LR_COSINE_T_MAX
        if isinstance(t_max, bool) or not isinstance(t_max, int) or t_max <= 0:
            raise ValueError("LR_COSINE_T_MAX (or MAX_ITERATIONS) must be a positive integer")
        eta_min = config.LR_ETA_MIN
        if (isinstance(eta_min, bool) or not isinstance(eta_min, (int, float))
                or not math.isfinite(eta_min) or eta_min < 0):
            raise ValueError("LR_ETA_MIN must be a finite nonnegative number")
        if any(eta_min > group["lr"] for group in optimizer.param_groups):
            raise ValueError("LR_ETA_MIN must not exceed the optimizer learning rate")
        if warmup_iters > 0 and config.LR_COSINE_T_MAX is not None and warmup_iters >= t_max:
            raise ValueError("LR_WARMUP_ITERATIONS must be less than LR_COSINE_T_MAX")
        cosine_t_max = max(1, t_max - warmup_iters) if warmup_iters > 0 else t_max
        make_main = lambda: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_t_max, eta_min=eta_min,
        )

    if warmup_iters == 0:
        return make_main()
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=warmup_factor, end_factor=1.0, total_iters=warmup_iters,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, make_main()], milestones=[warmup_iters],
    )


class Trainer:
    """Train until an absolute global-step target, cycling a finite DataLoader.

    The loader yields normalized image lists and COCO targets; FCOS returns
    (predictions, FPN_features). Padding, assignment and loss stay outside FCOS.
    Optimizer and optional scheduler are created once, AFTER moving the model.
    Scheduler steps after EVERY optimizer update, not after a data pass.

    train() optionally evaluates and selects best weights by results['map'].
    CHECKPOINT_INTERVAL and VALIDATION_INTERVAL are independent. Checkpoints
    contain optimizer/scheduler state and step counters. With a loader built using
    resumable=True, they also preserve data order and the completed-batch cursor.
    Conventional loaders cannot recover data order. No RNG state is restored.
    CUDA training optionally uses FP16 autocast and gradient scaling. Parameters,
    assignment and losses remain FP32. CPU training uses full precision.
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
        if (isinstance(config.GRAD_ACCUM_STEPS, bool)
                or not isinstance(config.GRAD_ACCUM_STEPS, int)
                or config.GRAD_ACCUM_STEPS <= 0):
            raise ValueError("GRAD_ACCUM_STEPS must be a positive integer")
        self.grad_accum_steps = config.GRAD_ACCUM_STEPS
        self.amp_enabled = config.AMP_ENABLED and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.global_step = 0
        self.best_map = None
        self.validation_pending = False
        self.validation_history = []
        self.early_stopping = EarlyStopping(config.EARLY_STOPPING_PATIENCE,
                                            config.EARLY_STOPPING_MIN_DELTA)
        self.history = TrainingHistory()
        self._history_prepared = False
        self.stop_reason = None
        self._train_iterator = None
        self._last_learning_rates = []
        self._iteration_seconds = []
        self._timing_devices = []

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
        """Attempt one update across grad_accum_steps micro-batches; return mean losses or None.

        An AMP overflow consumes the micro-batches and lowers the scale, but leaves
        model parameters, global_step and scheduler unchanged. train() then tries
        the next update. No checkpoint is written in the middle of this attempt.
        """
        self.model.train()
        self.criterion.train()
        self.optimizer.zero_grad(set_to_none=True)
        sampler_snapshot = self.batch_sampler.state_dict() if self.batch_sampler is not None else None
        accumulated_losses = dict.fromkeys(("classification", "regression", "centerness", "total"), 0.0)
        try:
            for _ in range(self.grad_accum_steps):
                images, targets = self._next_batch()
                images, image_sizes = batch_images(images)
                images = images.to(self.device)
                # Autocast selects FP16 for suitable operations (such as convolutions).
                # Keep master weights FP32; do not call model.half() or images.half().
                with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                    enabled=self.amp_enabled):
                    predictions, features = self.model(images)
                # Existing loss helpers cast logits/distances to FP32. Assignment also
                # runs outside autocast so geometric calculations retain their precision.
                assigned = self.assigner(features, targets, image_sizes)
                losses = self.criterion(predictions, assigned)
                total_loss = sum(losses.values())
                self.scaler.scale(total_loss / self.grad_accum_steps).backward()
                for name, value in losses.items():
                    accumulated_losses[name] += value.detach().item()
                accumulated_losses["total"] += total_loss.detach().item()
                if self.batch_sampler is not None:
                    # Advance each completed micro-batch so multi-step accumulation can
                    # cross a pass boundary cleanly; exceptions roll back to sampler_snapshot.
                    self.batch_sampler.mark_batch_complete()

            # Log the LR USED by this update, before the scheduler changes the next LR.
            self._last_learning_rates = [group["lr"] for group in self.optimizer.param_groups]
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        except BaseException:
            if sampler_snapshot is not None:
                self.batch_sampler.load_state_dict(sampler_snapshot)
                self._train_iterator = None
            raise
        if self.scaler.get_scale() < previous_scale:
            # GradScaler skipped optimizer.step() because gradients were not
            # finite. Do not advance update-based scheduling, logs or checkpoints.
            print(f"AMP overflow before iter={self.global_step + 1}: skipped update; "
                  f"scale={self.scaler.get_scale():g}", flush=True)
            return None
        self.global_step += 1
        if self.scheduler is not None:
            self.scheduler.step()
        return {name: value / self.grad_accum_steps for name, value in accumulated_losses.items()}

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
                            sampler=self.batch_sampler, scaler=self.scaler,
                            early_stopping=self.early_stopping)
            print(f"Saved checkpoint | iter={self.global_step}"
                  f" | validation_pending={self.validation_pending}"
                  f" | {directory / 'last_checkpoint.pth'}", flush=True)

    def _report_training_timing(self):
        """Write JSON and print the first 50 updates' table before evaluation."""
        seconds = self._iteration_seconds
        report = {
            "global_step_start": 1,
            "global_step_end": 50,
            "iterations": len(seconds),
            "total_seconds": sum(seconds),
            "mean_seconds_per_iteration": sum(seconds) / len(seconds),
            "min_seconds_per_iteration": min(seconds),
            "max_seconds_per_iteration": max(seconds),
            "devices": list(self._timing_devices),
            "batch_size": (self.batch_sampler.batch_size if self.batch_sampler is not None
                           else getattr(self.train_loader, "batch_size", None)),
            "num_workers": getattr(self.train_loader, "num_workers", None),
            "includes_data_loading_and_startup": True,
            "excluded_work": ["validation", "checkpointing", "logging"],
        }
        path = Path(config.TRAIN_TIMING_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(report, indent=2)
        path.write_text(serialized + "\n", encoding="utf-8")
        rows = (
            ("Global iterations", "1-50"),
            ("Measured iterations", str(len(seconds))),
            ("Device(s)", ", ".join(self._timing_devices)),
            ("Total training time", f"{report['total_seconds']:.4f} s"),
            ("Average / iteration", f"{report['mean_seconds_per_iteration']:.4f} s"),
            ("Minimum / iteration", f"{report['min_seconds_per_iteration']:.4f} s"),
            ("Maximum / iteration", f"{report['max_seconds_per_iteration']:.4f} s"),
        )
        print("Training timing @ iter 50", flush=True)
        print("------------------------+------------------------", flush=True)
        for name, value in rows:
            print(f"{name:<23} | {value}", flush=True)
        print(f"Timing JSON saved to: {path}", flush=True)
        print(serialized, flush=True)

    def _validate(self, val_loader, metrics, postprocessor, directory):
        """Validate the current model, update best weights and clear pending work."""
        results = evaluate(self.model, val_loader, metrics, device=self.device,
                           postprocessor=postprocessor, global_step=self.global_step)
        score = float(results["map"])
        # COCO returns -1 when no eligible GT exists. It must not become 'best'.
        if math.isfinite(score) and 0 <= score <= 1 and (self.best_map is None or score > self.best_map):
            if directory is not None:
                save_weights(self.model, directory / "best_weights.pth")
                print(f"Saved best weights | iter={self.global_step} | mAP={score:.4f}"
                      f" | {directory / 'best_weights.pth'}", flush=True)
            self.best_map = score
        self.validation_history.append({"global_step": self.global_step, "metrics": results})
        self.history.append("validation", self.global_step,
                            metrics={name: (float(results[name]) if math.isfinite(float(results[name])) else None)
                                     for name in ("map", "map_50", "map_75") if name in results})
        self.early_stopping.update(score)
        if self.early_stopping.patience > 0:
            print(f"Early stopping | iter={self.global_step}"
                  f" | checks_without_improvement={self.early_stopping.bad_validations}"
                  f"/{self.early_stopping.patience}", flush=True)
        self.validation_pending = False

    def resume(self, path):
        """Restore model/optimizer/scheduler/scaler/progress and sampling state.

        The next train(max_iterations=N) stops at total step N, not N additional
        updates. Keep the previous best_weights.pth separately when moving runs:
        a resume checkpoint contains the latest model and the historical best score.
        A resumable loader restores the old order and continues at the next
        unfinished batch. An old checkpoint without sampling state requires a
        conventional loader; its previous data position cannot be recovered.
        """
        self.early_stopping = EarlyStopping(config.EARLY_STOPPING_PATIENCE,
                                            config.EARLY_STOPPING_MIN_DELTA)
        progress = load_checkpoint(self.model, self.optimizer, path, scheduler=self.scheduler,
                                   sampler=self.batch_sampler, scaler=self.scaler,
                                   early_stopping=self.early_stopping)
        self.global_step = progress["global_step"]
        self.best_map = progress["best_map"]
        if self.early_stopping.best_score is None:
            self.early_stopping.best_score = self.best_map
        self.validation_pending = progress["validation_pending"]
        # Timing is an in-memory diagnostic, not checkpoint training state.
        self._iteration_seconds = []
        self._timing_devices = []
        # Discard any old/prefetched batches; the new iterator uses restored order.
        self._train_iterator = None
        self.validation_history = []
        self.history = TrainingHistory()
        self._history_prepared = False
        self.stop_reason = None
        return progress

    def train(self, max_iterations=None, *, val_loader=None, metrics=None, postprocessor=None):
        """Train to an ABSOLUTE step target, returning mean losses for this call.

        Default target/intervals come from config.py. Supply BOTH val_loader and
        COCOMetrics to enable validation; it runs periodically and at the target.
        Best is selected by COCO mAP@[.50:.95], strictly improving (ties keep best).
        Full validation frequency is separate from periodic checkpoint frequency.

        Save last_checkpoint before long validation and again afterwards. A
        checkpoint marked validation_pending retries validation on resume before
        another update. final_weights is written at the target or on early stopping.
        CHECKPOINT_DIR=None disables checkpoint/weight writes. The returned dict keeps the
        four loss keys; an already-reached target returns {} without extra updates.
        Detailed validation results are retained in self.validation_history.
        Global updates 1..50 are timed once, including loader startup and data
        loading, excluding logs/validation/checkpoint writes. CUDA is synchronized
        around each measured update. At step 50 print a table and JSON, and write
        TRAIN_TIMING_FILE (None disables timing). Durations stay in RAM only;
        resuming after step 0 cannot produce the full global-1..50 timing report.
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
        if not self._history_prepared:
            path = (directory.parent / config.TRAIN_HISTORY_FILE
                    if directory is not None and config.TRAIN_HISTORY_FILE is not None else None)
            self.history = TrainingHistory(path)
            self.history.prepare(self.global_step, self.validation_pending)
            self._history_prepared = True
        self.stop_reason = None
        if self.validation_pending:
            self._validate(val_loader, metrics, postprocessor, directory)
            self._save_checkpoint(directory)

        totals = dict.fromkeys(("classification", "regression", "centerness", "total"), 0.)
        updates = 0
        while self.global_step < max_iterations and not self.early_stopping.should_stop:
            measure = (config.TRAIN_TIMING_FILE is not None and self.global_step < 50
                       and len(self._iteration_seconds) == self.global_step)
            if measure:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                started = perf_counter()
            losses = self.train_one_step()
            if losses is None:
                # Overflow is not a completed global iteration. Measure/log only
                # successful updates; the next batch can retry with a lower scale.
                continue
            if measure:
                # CUDA operations are asynchronous; wait before reading elapsed
                # wall time. This synchronization is limited to global steps 1..50.
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self._iteration_seconds.append(perf_counter() - started)
                device_name = (f"{self.device} ({torch.cuda.get_device_name(self.device)})"
                               if self.device.type == "cuda" else self.device.type.upper())
                if device_name not in self._timing_devices:
                    self._timing_devices.append(device_name)
                if self.global_step == 50:
                    self._report_training_timing()
            updates += 1
            for name, value in losses.items():
                totals[name] += value
            if config.TRAIN_LOG_INTERVAL > 0 and (updates == 1 or self.global_step % config.TRAIN_LOG_INTERVAL == 0):
                self._print_training_log(losses, self._last_learning_rates)
                self.history.append("train", self.global_step, losses=losses,
                                    learning_rates=self._last_learning_rates)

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

        if updates:
            # Capture the last update even if the stop falls between log steps.
            self.history.append("train", self.global_step, losses=losses,
                                learning_rates=self._last_learning_rates)
        if self.early_stopping.should_stop:
            self.stop_reason = "early_stopping"
            print(f"Stopped early | iter={self.global_step}"
                  f" | no mAP improvement > {self.early_stopping.min_delta:g}"
                  f" for {self.early_stopping.bad_validations} validation checks"
                  f" | best_mAP={self.best_map}", flush=True)
        else:
            self.stop_reason = "max_iterations"
        if directory is not None:
            save_weights(self.model, directory / "final_weights.pth")
            print(f"Saved final weights | iter={self.global_step} | reason={self.stop_reason}"
                  f" | {directory / 'final_weights.pth'}", flush=True)
        summary = {name: value / updates for name, value in totals.items()} if updates else {}
        if updates and config.TRAIN_LOG_INTERVAL > 0:
            self._print_training_log(summary, [group["lr"] for group in self.optimizer.param_groups], updates=updates)
        return summary
