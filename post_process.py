"""Decode FCOS predictions and select detections for evaluation or inference."""

import torch

import config
from utils import generate_points


def box_iou(boxes1, boxes2):
    """Return [N, M] pairwise IoU for xyxy boxes [N, 4] and [M, 4].

    Coordinates are continuous: width = x_max - x_min, without adding 1.
    Half/integer inputs are promoted to float32 for area calculations.
    """
    if not boxes1.is_floating_point() or boxes1.dtype in (torch.float16, torch.bfloat16):
        boxes1 = boxes1.float()
    if not boxes2.is_floating_point() or boxes2.dtype in (torch.float16, torch.bfloat16):
        boxes2 = boxes2.float()

    # [N, 1, 2] and [1, M, 2] broadcast over every pair of boxes.
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection_size = (bottom_right - top_left).clamp_min(0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]

    size1 = (boxes1[:, 2:] - boxes1[:, :2]).clamp_min(0)
    size2 = (boxes2[:, 2:] - boxes2[:, :2]).clamp_min(0)
    area1 = size1[:, 0] * size1[:, 1]
    area2 = size2[:, 0] * size2[:, 1]
    union = area1[:, None] + area2[None, :] - intersection

    # A zero-area union has IoU 0. Avoid dividing by zero without changing
    # valid small unions by adding an arbitrary epsilon to every denominator.
    safe_union = torch.where(union > 0, union, torch.ones_like(union))
    return intersection / safe_union


@torch.no_grad()
def nms(boxes, scores, iou_threshold):
    """Greedy NMS for ONE class; return kept original indices in score order.

    boxes: valid [N, 4] xyxy boxes. scores: [N]. Equal-score ties prefer
    the earlier input index. Suppression is strict: IoU > threshold.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if boxes.device != scores.device:
        raise ValueError("boxes and scores must be on the same device")

    order = scores.argsort(descending=True, stable=True)
    keep = []
    while order.numel() > 0:
        # Accept the highest-scoring remaining box as a detection.
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break

        # Compare the chosen box with the remaining boxes in this class.
        remaining = order[1:]
        overlaps = box_iou(boxes[current].unsqueeze(0), boxes[remaining])[0]

        # Discard overlapping lower-score boxes, then repeat on survivors.
        # A suppressed box never gets a turn to suppress other boxes.
        order = remaining[overlaps <= iou_threshold]

    if not keep:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    return torch.stack(keep)


@torch.no_grad()
def batched_nms(boxes, scores, labels, iou_threshold):
    """Run our NMS independently per CLASS within one image.

    boxes [N, 4], scores [N], labels [N] describe all candidates from all
    FPN levels for that image. Return indices into these ORIGINAL tensors.
    Here 'batched' groups classes; the caller separates different images.
    This explicit Python implementation prioritizes readability for learning.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("boxes and scores must have shapes [N, 4] and [N]")
    if labels.shape != scores.shape or labels.dtype != torch.int64:
        raise ValueError("labels must have shape [N] and dtype torch.int64")
    if boxes.device != scores.device or labels.device != boxes.device:
        raise ValueError("boxes, scores and labels must be on the same device")
    kept_per_class = []
    for class_id in labels.unique():
        # Gather original indices of candidates belonging to only this class.
        class_indices = (labels == class_id).nonzero(as_tuple=True)[0]
        local_keep = nms(boxes[class_indices], scores[class_indices], iou_threshold)

        # nms indices refer to the class subset; map them back to the full input.
        kept_per_class.append(class_indices[local_keep])

    if not kept_per_class:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    # Merge classes, then rank ALL surviving detections by score. Sorting
    # indices first also makes equal-score output ties follow input order.
    keep = torch.cat(kept_per_class).sort().values
    return keep[scores[keep].argsort(descending=True, stable=True)]


def decode_ltrb(points, distances):
    """Convert [N, 2] (x, y) points and [N, 4] (l, t, r, b) to xyxy boxes.

    The head already applied exp(scale * raw_regression). Do not apply exp
    or multiply by stride again: these distances are already image pixels.
    """
    return torch.stack((
        points[:, 0] - distances[:, 0],
        points[:, 1] - distances[:, 1],
        points[:, 0] + distances[:, 2],
        points[:, 1] + distances[:, 3],
    ), dim=-1)


class FCOSPostProcessor:
    """Convert raw head predictions into final boxes, scores and labels.

    INPUTS
    predictions is a TUPLE containing THREE dictionaries:
      class_logits:      {"p3": [B, C, H3, W3], ..., "p7": [B, C, H7, W7]}
      box_regression:    {"p3": [B, 4, H3, W3], ..., "p7": [B, 4, H7, W7]}
      centerness_logits: {"p3": [B, 1, H3, W3], ..., "p7": [B, 1, H7, W7]}
    B is the number of images; C is the number of foreground classes.

    image_sizes lists each image's (height, width) AFTER resize but BEFORE
    padding. Use these sizes to reject padding points and clip decoded boxes.
    original_sizes optionally lists sizes BEFORE resize. Supply it to return
    boxes in the original image coordinate system. Otherwise boxes stay in
    resized image coordinates. Padding is never counted as image content.

    OUTPUT
    Return a LIST of length B. results[i] belongs to image i and contains:
      "boxes":  float32 [N_i, 4] in (x_min, y_min, x_max, y_max) format.
      "scores": float32 [N_i], sorted from highest to lowest.
      "labels": int64 [N_i], foreground class IDs 1..C.
    N_i is the number of kept detections and can differ between images,
    including zero. Tensors stay on the input prediction device.

    SELECTION
    score = sqrt(sigmoid(class_logit) * sigmoid(predicted_centerness_logit)).
    Filter by this combined score, then keep pre-NMS top-k per image/level.
    Merge that image's P3-P7 candidates, apply NMS separately per class,
    and finally retain max_detections across all classes for the image.
    Identical boxes of DIFFERENT classes/images never suppress each other.

    Labels use the same contiguous IDs as training. A future COCO evaluator
    must map these IDs back to the original COCO category IDs.
    """

    level_names = ("p3", "p4", "p5", "p6", "p7")
    strides = (8, 16, 32, 64, 128)

    def __init__(self, score_threshold=None, nms_threshold=None, pre_nms_topk=None,
                 max_detections=None, min_box_size=None):
        # Resolve config at construction time so notebook edits take effect.
        self.score_threshold = config.POST_SCORE_THRESHOLD if score_threshold is None else score_threshold
        self.nms_threshold = config.POST_NMS_THRESHOLD if nms_threshold is None else nms_threshold
        self.pre_nms_topk = config.POST_PRE_NMS_TOPK if pre_nms_topk is None else pre_nms_topk
        self.max_detections = config.POST_MAX_DETECTIONS if max_detections is None else max_detections
        self.min_box_size = config.POST_MIN_BOX_SIZE if min_box_size is None else min_box_size
        if not 0 <= self.score_threshold <= 1 or not 0 <= self.nms_threshold <= 1:
            raise ValueError("score_threshold and nms_threshold must be in [0, 1]")
        if any(not isinstance(value, int) or value <= 0
               for value in (self.pre_nms_topk, self.max_detections)):
            raise ValueError("pre_nms_topk and max_detections must be positive integers")
        if not self.min_box_size >= 0:
            raise ValueError("min_box_size must be nonnegative")

    @torch.no_grad()
    def __call__(self, predictions, image_sizes, original_sizes=None):
        batch_size = self._validate_inputs(predictions, image_sizes, original_sizes)
        per_image = [[] for _ in range(batch_size)]

        # Process one FPN level at a time, collecting its detections per image.
        for name, stride in zip(self.level_names, self.strides):
            level_data = self._prepare_level(predictions, name, stride)
            for image_index, image_size in enumerate(image_sizes):
                detections = self._process_level_for_image(level_data, image_index, image_size)
                per_image[image_index].append(detections)

        results = []
        for image_index, level_detections in enumerate(per_image):
            detections = self._merge_and_nms(level_detections)
            if original_sizes is not None:
                detections["boxes"] = self._rescale_boxes(
                    detections["boxes"], image_sizes[image_index], original_sizes[image_index]
                )
            results.append(detections)
        return results

    def _validate_inputs(self, predictions, image_sizes, original_sizes):
        """Check batch sizes, image extents and every level's shapes/device."""
        classification, regression, centerness = predictions
        first = classification["p3"]
        if first.ndim != 4 or first.shape[1] < 1:
            raise ValueError("classification must have shape [B, C, H, W] with C > 0")
        batch_size, num_classes = first.shape[:2]
        device = first.device
        if len(image_sizes) != batch_size:
            raise ValueError("image_sizes must match the prediction batch size")
        if original_sizes is not None and len(original_sizes) != batch_size:
            raise ValueError("original_sizes must match the prediction batch size")
        sizes_to_check = list(image_sizes) + ([] if original_sizes is None else list(original_sizes))
        if any(height <= 0 or width <= 0 for height, width in sizes_to_check):
            raise ValueError("image sizes must contain positive (height, width) pairs")

        for name in self.level_names:
            cls, box, ctr = classification[name], regression[name], centerness[name]
            if cls.ndim != 4 or cls.shape[:2] != (batch_size, num_classes):
                raise ValueError("classification levels must share batch size and class count")
            height, width = cls.shape[-2:]
            if box.shape != (batch_size, 4, height, width) or ctr.shape != (batch_size, 1, height, width):
                raise ValueError("regression and centerness must match classification spatial sizes")
            if any(tensor.device != device for tensor in (cls, box, ctr)):
                raise ValueError("all prediction tensors must be on the same device")
        return batch_size

    def _prepare_level(self, predictions, name, stride):
        """Prepare one level for the whole batch; P = H_level * W_level.

        Return points [P, 2], combined scores [B, P, C] and distances [B, P, 4].
        """
        classification, regression, centerness = predictions
        cls, box, ctr = classification[name], regression[name], centerness[name]
        batch_size, num_classes, height, width = cls.shape

        # Preserve the row/column order used by TargetAssigner's grid points.
        points = generate_points(height, width, stride, device=cls.device)
        class_probability = cls.permute(0, 2, 3, 1).reshape(batch_size, -1, num_classes).float().sigmoid()
        center_probability = ctr.reshape(batch_size, -1).float().sigmoid()
        distances = box.permute(0, 2, 3, 1).reshape(batch_size, -1, 4).float()
        scores = torch.sqrt(class_probability * center_probability[:, :, None])
        return {"points": points, "scores": scores, "distances": distances}

    def _process_level_for_image(self, level_data, image_index, image_size):
        """Filter, take pre-NMS top-k and decode one image on one FPN level.

        Always return boxes [N, 4], scores [N], labels [N], including N=0.
        Coordinates remain in the resized, unpadded image coordinate system.
        """
        points = level_data["points"]
        scores = level_data["scores"][image_index]
        distances = level_data["distances"][image_index]
        image_height, image_width = image_size

        # Reject padding and invalid distances before selecting class candidates.
        valid_points = (points[:, 0] < image_width) & (points[:, 1] < image_height)
        valid_points &= torch.isfinite(distances).all(dim=-1)
        valid_points &= (distances >= 0).all(dim=-1)
        candidates = (scores > self.score_threshold) & valid_points[:, None]

        # Each point can produce multiple class candidates; do not argmax.
        point_indices, class_indices = candidates.nonzero(as_tuple=True)
        scores = scores[point_indices, class_indices]
        scores, order = scores.topk(min(self.pre_nms_topk, scores.numel()))
        point_indices = point_indices[order]
        labels = class_indices[order] + 1

        # These tensor operations also handle zero candidates without a special
        # return value, keeping the same dictionary structure for every level.
        boxes = decode_ltrb(points[point_indices], distances[point_indices])
        boxes[:, 0::2].clamp_(min=0, max=image_width)
        boxes[:, 1::2].clamp_(min=0, max=image_height)
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        keep = (widths > 0) & (heights > 0)
        keep &= (widths >= self.min_box_size) & (heights >= self.min_box_size)
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    def _merge_and_nms(self, level_detections):
        """Merge all levels of ONE image, run class NMS and keep top detections."""
        boxes = torch.cat([detections["boxes"] for detections in level_detections])
        scores = torch.cat([detections["scores"] for detections in level_detections])
        labels = torch.cat([detections["labels"] for detections in level_detections])

        # If every level is empty, batched_nms returns empty indices as well.
        keep = batched_nms(boxes, scores, labels, self.nms_threshold)[:self.max_detections]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}

    @staticmethod
    def _rescale_boxes(boxes, image_size, original_size):
        """Return boxes rescaled from resized image coordinates to original ones."""
        image_height, image_width = image_size
        original_height, original_width = original_size
        scale = boxes.new_tensor([
            original_width / image_width, original_height / image_height,
            original_width / image_width, original_height / image_height,
        ])
        return boxes * scale
