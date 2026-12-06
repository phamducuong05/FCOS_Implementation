"""Run FCOS validation and return dataset-level detection metrics."""

import torch
from torch.utils.data import Subset

from post_process import FCOSPostProcessor
from utils import batch_images


def print_evaluation_results(results, global_step=None):
    """Print selected global AP metrics and class AP/AP50 without changing data.

    global_step labels the report only; it does not affect metric computation.
    Undefined COCO values (-1) are displayed as N/A, not as a zero score.
    """
    def format_metric(value):
        return f"{value:.4f}" if value >= 0 else "N/A"

    title = "Eval" if global_step is None else f"Eval @ iter {global_step}"
    per_class = results["per_class"]
    name_width = max([16] + [len(values["name"]) for values in per_class.values()])
    lines = [
        f"{title} - detection validation (COCO-style AP)",
        f"  mAP @[0.50:0.95] : {format_metric(results['map'])}",
        f"  mAP @0.50       : {format_metric(results['map_50'])}",
        f"  mAP @0.75       : {format_metric(results['map_75'])}",
        "",
        f"  {'per-class':<{name_width}} | {'AP@[.50:.95]':>13} | {'AP@0.50':>8}",
    ]
    for category_id in sorted(per_class):
        values = per_class[category_id]
        lines.append(
            f"  {values['name']:<{name_width}} | {format_metric(values['ap']):>13}"
            f" | {format_metric(values['ap_50']):>8}"
        )
    print("\n".join(lines))


@torch.no_grad()
def evaluate(model, val_loader, metrics, device=None, postprocessor=None, *,
             global_step=None, verbose=True):
    """Evaluate a complete loader pass without updating the model.

    model is an FCOS instance already on the requested device. With device=None,
    use the device of its first parameter/buffer, or CPU for parameterless models.
    val_loader yields (list_of_normalized_images, list_of_targets), as produced
    by COCODataset and collate_fn. Each target must include:
      image_id: the COCO image ID, not a dataset/batch index.
      original_size: (height, width) before transforms and padding.

    Use augmentation=False for COCODataset. Post-processing can undo resize,
    but cannot undo a random horizontal flip or crop. Validation uses the
    deterministic resize configured by VAL_RESIZE_SIZE, then tensor conversion
    and normalization.
    drop_last must be False so the final incomplete batch is evaluated too.

    metrics is a COCOMetrics instance created with the corresponding ORIGINAL
    annotation JSON. Its previous results are cleared at the start of this pass.
    postprocessor defaults to FCOSPostProcessor using config.py settings.
    global_step optionally labels the printed report with the trainer's step.
    verbose=False suppresses the report; all metrics are still returned.

    Return the dictionary from metrics.compute(), once for the entire loader.
    Print global mAP/AP50/AP75 and per-class AP/AP50 after successful evaluation.
    This function does not compute validation loss, step an optimizer or move
    the model. All module train/eval flags are restored even on failure;
    parameters, existing gradients and BatchNorm running statistics stay intact.

    Example:
        metrics = COCOMetrics(annotation_file)
        results = evaluate(model, val_loader, metrics, global_step=2000)
    """
    # A Subset still uses its underlying dataset's augmentation settings.
    dataset = getattr(val_loader, "dataset", None)
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    if getattr(dataset, "augmentation", False):
        raise ValueError("evaluation requires COCODataset(augmentation=False)")
    if getattr(val_loader, "drop_last", False):
        raise ValueError("validation DataLoader must use drop_last=False")

    if device is None:
        reference = next(model.parameters(), None)
        if reference is None:
            reference = next(model.buffers(), None)
        device = reference.device if reference is not None else torch.device("cpu")
    device = torch.device(device)
    if postprocessor is None:
        postprocessor = FCOSPostProcessor()

    # Remember each flag, including manually frozen/eval BatchNorm children.
    training_states = [(module, module.training) for module in model.modules()]
    metrics.reset()
    model.eval()
    try:
        num_images = 0
        for images, targets in val_loader:
            if len(images) != len(targets):
                raise ValueError("images and targets must contain the same number of images")
            if any("image_id" not in target or "original_size" not in target for target in targets):
                raise ValueError("each target must include image_id and original_size from COCODataset")
            image_ids = [target["image_id"] for target in targets]
            original_sizes = [target["original_size"] for target in targets]

            # image_sizes describes real content AFTER transforms, BEFORE pad.
            # The backbone needs a rectangular tensor with a common H/W.
            images, image_sizes = batch_images(images)
            images = images.to(device)
            predictions, _features = model(images)

            # Decode, filter and run NMS; then undo resize using original_sizes
            # so prediction coordinates match the original COCO annotation JSON.
            detections = postprocessor(predictions, image_sizes, original_sizes=original_sizes)
            metrics.update(detections, image_ids)
            num_images += len(targets)

        if num_images == 0:
            raise ValueError("val_loader produced no images")
        results = metrics.compute()
        if verbose:
            print_evaluation_results(results, global_step=global_step)
        return results
    finally:
        for module, training in training_states:
            module.training = training
