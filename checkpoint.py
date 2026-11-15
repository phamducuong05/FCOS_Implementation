"""Save model weights and epoch-boundary checkpoints for resuming training.

Weight files contain only model.state_dict(), suitable for best/final inference
weights. Resume checkpoints also keep optimizer/scheduler state, completed-epoch
progress and best validation mAP.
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


def _validate_progress(epoch, global_step, best_map):
    """Validate completed-epoch progress and normalize values for serialization."""
    for name, value in (("epoch", epoch), ("global_step", global_step)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if best_map is not None:
        if (isinstance(best_map, bool) or not isinstance(best_map, Real)
                or not math.isfinite(best_map) or not 0 <= best_map <= 1):
            raise ValueError("best_map must be None or a finite value in [0, 1]")
        best_map = float(best_map)
    return {"epoch": epoch, "global_step": global_step, "best_map": best_map}


def save_checkpoint(model, optimizer, path, *, scheduler=None, epoch,
                    global_step, best_map=None):
    """Save a complete resume checkpoint AFTER an epoch has fully finished.

    epoch is the NUMBER OF COMPLETED EPOCHS; global_step counts optimizer
    updates. Save after validation AND scheduler.step(), so the stored LR is
    ready for the next epoch. best_map is the best valid COCO mAP@[.50:.95],
    or None if no eligible validation result has been observed yet.

    Recreate the same model, optimizer groups, data and training settings
    before resuming at the next epoch. Random states are not saved.
    Return the saved Path. A failed write preserves the previous checkpoint.
    """
    progress = _validate_progress(epoch, global_step, best_map)
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")
    payload = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_type": type(optimizer).__name__,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scheduler_type": type(scheduler).__name__ if scheduler is not None else None,
        "progress": progress,
    }
    return _atomic_save(payload, path)


def load_checkpoint(model, optimizer, path, *, scheduler=None):
    """Restore a resume checkpoint and return epoch/global_step/best_map.

    Move model to its training device BEFORE creating optimizer and scheduler.
    Initialize scheduler BEFORE calling this function, then pass it here.
    Tensors are read on CPU; model/optimizer state loading copies tensors to
    their existing parameter devices.

    This does not change train/eval flags or start training. The caller must
    copy the returned progress into its trainer and resume at the NEXT epoch.
    It is not a loader for plain best/final weight files; use load_weights().
    Same optimizer/scheduler types and parameter-group ordering are required.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "format_version", "model_state_dict", "optimizer_state_dict",
        "optimizer_type", "scheduler_state_dict", "scheduler_type", "progress",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("file is not a complete resume checkpoint; use load_weights() for weight files")
    if checkpoint["format_version"] != 1:
        raise ValueError("unsupported checkpoint format_version")
    if checkpoint["optimizer_type"] != type(optimizer).__name__:
        raise ValueError("optimizer type does not match the saved checkpoint")
    scheduler_type = type(scheduler).__name__ if scheduler is not None else None
    if checkpoint["scheduler_type"] != scheduler_type:
        raise ValueError("scheduler type/presence does not match the saved checkpoint")
    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must belong to the supplied optimizer")
    progress = _validate_progress(**checkpoint["progress"])

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return progress
