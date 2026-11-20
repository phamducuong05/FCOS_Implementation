"""Save model weights and iteration-based checkpoints for resuming training.

Weight files contain only model.state_dict(), suitable for best/final inference
weights. Resume checkpoints also keep optimizer/scheduler state, global step,
best validation mAP, pending validation, optional data sampling progress and the
AMP gradient scaler state. RNG and timing state are not stored.
"""

import math
import os
import tempfile
from numbers import Real
from pathlib import Path

import torch


def _atomic_save(payload, path):
    """Write beside the destination, then replace it only after a complete save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        # Same directory keeps the replacement on the same filesystem. Close
        # the temporary file before replacing it, which is required on Windows.
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        # Failed writes leave the previous destination intact and remove only
        # this call's temporary file, never any other checkpoint.
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def save_weights(model, path):
    """Save parameters AND persistent buffers as a plain PyTorch state_dict.

    Use this for best_weights.pth or final_weights.pth. No optimizer or training
    progress is saved. The caller decides when the model is best or final.
    Return the saved Path. A failed write preserves the previous file.
    """
    return _atomic_save(model.state_dict(), path)


def load_weights(model, path):
    """Strictly load a plain weight file into an already-created model.

    Read tensors on CPU, then copy them into the model's existing device.
    Return model without changing its train/eval flags. Call model.eval() for
    inference. For resuming optimizer/scheduler progress use load_checkpoint().
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def _validate_progress(global_step, best_map, validation_pending=False):
    """Validate iteration progress and normalize values for serialization."""
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be a nonnegative integer")
    if not isinstance(validation_pending, bool):
        raise ValueError("validation_pending must be a boolean")
    if best_map is not None:
        if (isinstance(best_map, bool) or not isinstance(best_map, Real)
                or not math.isfinite(best_map) or not 0 <= best_map <= 1):
            raise ValueError("best_map must be None or a finite value in [0, 1]")
        best_map = float(best_map)
    return {"global_step": global_step, "best_map": best_map,
            "validation_pending": validation_pending}


def save_checkpoint(model, optimizer, path, *, scheduler=None,
                    global_step, best_map=None, validation_pending=False, sampler=None,
                    scaler=None, early_stopping=None):
    """Save a resume checkpoint AFTER an optimizer/scheduler update.

    global_step counts COMPLETED optimizer updates. Save after scheduler.step(),
    so the stored LR is ready for the next iteration. best_map is the best valid COCO mAP@[.50:.95],
    or None if no eligible validation result has been observed yet.

    Recreate the same model, optimizer groups, data and training settings
    before resuming at the next iteration. Pass the resumable batch sampler to
    save its current order and completed-batch cursor alongside the weights.
    Commit the batch with sampler.mark_batch_complete() BEFORE saving. No RNG
    state is saved, so random augmentation is not reproduced on resume. Set
    validation_pending=True before validation to retry an interrupted evaluation
    before any further training update.
    Pass the trainer's GradScaler to preserve its scale and growth tracker for
    AMP resume. This is numerical training state, separate from RNG and timing.
    Return the saved Path. A failed write preserves the previous checkpoint.
    """
    progress = _validate_progress(global_step, best_map, validation_pending)
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")
    payload = {
        "format_version": 4,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_type": type(optimizer).__name__,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scheduler_type": type(scheduler).__name__ if scheduler is not None else None,
        "progress": progress,
        "data_state": sampler.state_dict() if sampler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "early_stopping_state_dict": early_stopping.state_dict() if early_stopping is not None else None,
    }
    return _atomic_save(payload, path)


def load_checkpoint(model, optimizer, path, *, scheduler=None, sampler=None, scaler=None,
                    early_stopping=None):
    """Restore a resume checkpoint and return iteration progress.

    Move model to its training device BEFORE creating optimizer and scheduler.
    Initialize scheduler BEFORE calling this function, then pass it here.
    Tensors are read on CPU; model/optimizer state loading copies tensors to
    their existing parameter devices.

    This does not change train/eval flags or start training. The caller must
    copy the returned progress into its trainer and resume at the NEXT iteration.
    It is not a loader for plain best/final weight files; use load_weights().
    Same optimizer/scheduler types and parameter-group ordering are required.
    If data_state was saved, supply the compatible sampler and create a NEW
    loader iterator after loading. A sampler/state mismatch raises before model
    weights are loaded. Older files without data_state still work without a
    sampler, but cannot recover a previous shuffle. No RNG state is restored.
    Pass an enabled scaler to restore AMP scaling. Old/FP32 checkpoints have no
    saved scale and use the newly created scaler. With AMP disabled, saved scale
    is ignored, allowing FP32/CPU resume with the same model/optimizer state.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format_version", "model_state_dict", "optimizer_state_dict",
        "optimizer_type", "scheduler_state_dict", "scheduler_type", "progress",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("file is not a complete resume checkpoint; use load_weights() for weight files")
    if checkpoint["format_version"] not in (1, 2, 3, 4):
        raise ValueError("unsupported checkpoint format_version")
    if checkpoint["format_version"] >= 3 and "data_state" not in checkpoint:
        raise ValueError("checkpoint is missing data_state")
    if checkpoint["format_version"] >= 4 and "scaler_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing scaler_state_dict")
    if checkpoint["optimizer_type"] != type(optimizer).__name__:
        raise ValueError("optimizer type does not match the saved checkpoint")
    scheduler_type = type(scheduler).__name__ if scheduler is not None else None
    if checkpoint["scheduler_type"] != scheduler_type:
        raise ValueError("scheduler type/presence does not match the saved checkpoint")
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")
    # Older epoch-based checkpoints still have a usable global step; their
    # epoch counter is ignored by the iteration-based trainer.
    saved_progress = checkpoint["progress"]
    progress = _validate_progress(saved_progress["global_step"], saved_progress["best_map"],
                                  saved_progress.get("validation_pending", False))

    data_state = checkpoint.get("data_state")
    if data_state is not None and sampler is None:
        raise ValueError("checkpoint contains sampler state; supply a resumable batch sampler")
    if sampler is not None:
        if data_state is None:
            raise ValueError("checkpoint has no sampler state; its previous data order cannot be restored")
        # The sampler validates size, batch settings, order and cursor before
        # changing itself. Reject incompatible loaders before loading weights.
        sampler.load_state_dict(data_state)

    # Old checkpoints start with a fresh patience counter.
    stopping_state = checkpoint.get("early_stopping_state_dict")
    if early_stopping is not None and stopping_state is not None:
        early_stopping.load_state_dict(stopping_state)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler_state and scaler is not None and scaler.is_enabled():
        scaler.load_state_dict(scaler_state)
    return progress
