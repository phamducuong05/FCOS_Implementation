"""Collect FCOS detections and compute official COCO bounding-box metrics.

This module adapts our tensor/label format to pycocotools. The AP/AR matching,
precision-recall interpolation and crowd handling live in COCOeval, rather
than in a second, approximate implementation of the COCO evaluation rules.
"""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from numbers import Integral

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from utils import COCO_CATEGORY_IDS


class COCOMetrics:
    """Accumulate post-processed detections across one validation pass.

    annotation_file points to the ORIGINAL COCO instances JSON, for example
    instances_val2017.json. Its boxes, areas and crowd flags are the GT source.

    update(detections, image_ids) accepts one dictionary per image:
      boxes:  floating tensor [N, 4], xyxy in ORIGINAL image coordinates.
      scores: floating tensor [N], finite probabilities in [0, 1].
      labels: int64 tensor [N], the model's contiguous foreground IDs 1..C.
    image_ids contains the corresponding COCO IDs, not batch/dataset indices.
    Supply an empty detection dictionary for an image with no predictions.
    Each image must occur once per pass. Updates keep CPU copies, not graphs.

    compute() returns twelve Python floats using default COCO bbox settings:
      map, map_50, map_75, map_small, map_medium, map_large;
      mar_1, mar_10, mar_100, mar_small, mar_medium, mar_large.
    map averages IoU thresholds 0.50:0.05:0.95. The last three recall metrics
    use maxDets=100. Defined values are in [0, 1]; -1 means no eligible GT for
    that metric. Absent classes/size groups are not scored as failed classes.
    The additional per_class dictionary is keyed by ORIGINAL COCO category ID:
      {category_id: {"name": str, "ap": float, "ap_50": float}, ...}.
    It includes every category listed in the annotation JSON; categories with
    no eligible GT in the evaluated images have AP/AP50=-1. Class names come
    from the JSON. Per-class AP uses all areas and maxDets=100, like global AP.

    Only images supplied to update() are evaluated. Call compute() after the
    ENTIRE validation pass; do not average batch AP values. compute() keeps
    collected results intact; reset() starts a new pass without reloading GT.
    This collector is for a single process; it does not gather across workers.

    Example:
        metrics = COCOMetrics(annotation_file)
        metrics.update(detections, image_ids)  # Repeat for validation batches.
        results = metrics.compute()
        metrics.reset()
    """

    metric_names = (
        "map", "map_50", "map_75", "map_small", "map_medium", "map_large",
        "mar_1", "mar_10", "mar_100", "mar_small", "mar_medium", "mar_large",
    )

    def __init__(self, annotation_file, category_ids=None):
        # Keep this module quiet; the evaluator/trainer owns user-facing logs.
        with redirect_stdout(StringIO()):
            if isinstance(annotation_file, dict):
                # VOC XML is converted to an in-memory COCO-format dictionary.
                # Copy it so evaluator indexing cannot mutate the Dataset's GT.
                self._ground_truth = COCO()
                self._ground_truth.dataset = deepcopy(annotation_file)
                self._ground_truth.createIndex()
            else:
                self._ground_truth = COCO(str(annotation_file))
        # This table maps model label k back to dataset category_ids[k - 1].
        # VOC callers pass 1..20; omitting it keeps the legacy COCO mapping.
        self._label_category_ids = tuple(COCO_CATEGORY_IDS if category_ids is None else category_ids)
        self._category_ids = set(self._ground_truth.getCatIds())
        if (not self._category_ids or not self._category_ids.issubset(self._label_category_ids)
                or len(set(self._label_category_ids)) != len(self._label_category_ids)):
            raise ValueError("annotation categories must match the model category IDs (COCO IDs by default)")
        self.reset()

    def reset(self):
        """Discard collected predictions and image IDs, retaining loaded GT."""
        self._results = []
        self._image_ids = set()

    def update(self, detections, image_ids):
        """Validate and collect one batch, including images with zero detections.

        Images/tensors are validated before changing state, so an invalid batch
        cannot leave a partially collected update or count an image twice.
        """
        if len(detections) != len(image_ids):
            raise ValueError("detections and image_ids must have the same length")
        pending_ids, pending_results = set(), []
        for detection, image_id in zip(detections, image_ids):
            if isinstance(image_id, torch.Tensor):
                if image_id.ndim != 0 or image_id.dtype != torch.int64:
                    raise ValueError("tensor image IDs must be scalar int64 tensors")
                image_id = image_id.item()
            if isinstance(image_id, bool) or not isinstance(image_id, Integral):
                raise ValueError("image IDs must be integers from the COCO annotation JSON")
            image_id = int(image_id)
            if image_id not in self._ground_truth.imgs:
                raise ValueError(f"unknown COCO image ID: {image_id}")
            if image_id in self._image_ids or image_id in pending_ids:
                raise ValueError(f"image ID {image_id} was already collected; call reset() for a new pass")
            pending_results.extend(self._format_detections(detection, image_id))
            pending_ids.add(image_id)

        # Register an image even when its result list is empty: missing every GT
        # must reduce recall, rather than silently remove the image from eval.
        self._results.extend(pending_results)
        self._image_ids.update(pending_ids)

    def _format_detections(self, detection, image_id):
        """Copy one image's tensors into COCO xywh/category-ID records."""
        boxes, scores, labels = (detection[key] for key in ("boxes", "scores", "labels"))
        if any(not isinstance(value, torch.Tensor) for value in (boxes, scores, labels)):
            raise ValueError("boxes, scores and labels must be tensors")
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("boxes must have shape [N, 4]")
        if scores.shape != (len(boxes),) or labels.shape != (len(boxes),):
            raise ValueError("scores and labels must have shape [N], matching boxes")
        if not boxes.is_floating_point() or not scores.is_floating_point():
            raise ValueError("boxes and scores must be floating-point tensors")
        if labels.dtype != torch.int64:
            raise ValueError("labels must have dtype torch.int64")

        # Float64 CPU copies avoid retaining GPU memory/graphs and preserve
        # small coordinates when converting xyxy into widths and heights.
        boxes = boxes.detach().to(device="cpu", dtype=torch.float64)
        scores = scores.detach().to(device="cpu", dtype=torch.float64)
        labels = labels.detach().cpu()
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise ValueError("boxes and scores must contain only finite values")
        if ((scores < 0) | (scores > 1)).any():
            raise ValueError("scores must be in [0, 1]")
        if ((labels < 1) | (labels > len(self._label_category_ids))).any():
            raise ValueError("labels must be contiguous foreground IDs in 1..C")
        if (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError("xyxy boxes must have positive width and height")

        # Use the model's full mapping, even when some GT classes are absent.
        # VOC uses 1..20 directly; the legacy COCO mapping contains gaps.
        category_ids = [self._label_category_ids[label - 1] for label in labels.tolist()]
        if not set(category_ids).issubset(self._category_ids):
            raise ValueError("predicted category IDs must exist in the annotation categories")
        boxes_xywh = torch.cat((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]), dim=-1)
        return [
            {"image_id": image_id, "category_id": category_id, "bbox": box, "score": score}
            for box, score, category_id in zip(boxes_xywh.tolist(), scores.tolist(), category_ids)
        ]

    def compute(self):
        """Run official COCO bbox evaluation over all collected images.

        This method does not decode boxes, run NMS or apply a score threshold:
        callers must supply the final detections from FCOSPostProcessor.
        """
        if not self._image_ids:
            raise ValueError("no images collected; call update() before compute()")
        with redirect_stdout(StringIO()):
            if self._results:
                # loadRes adds IDs, areas and other fields IN PLACE. Pass a copy
                # to keep repeated compute() calls independent of those writes.
                predictions = self._ground_truth.loadRes(deepcopy(self._results))
            else:
                # COCO.loadRes([]) indexes its first annotation and fails. Build
                # an empty result dataset so zero detections still score as misses.
                predictions = COCO()
                predictions.dataset = {
                    "images": list(self._ground_truth.imgs.values()),
                    "categories": list(self._ground_truth.cats.values()),
                    "annotations": [],
                }
                predictions.createIndex()

            evaluator = COCOeval(self._ground_truth, predictions, iouType="bbox")
            evaluator.params.imgIds = sorted(self._image_ids)
            evaluator.evaluate()   # Match detections to GT per image/class/IoU.
            evaluator.accumulate() # Build dataset-wide precision/recall arrays.
            evaluator.summarize()  # Populate the standard 12-element stats array.

        results = {name: float(value) for name, value in zip(self.metric_names, evaluator.stats)}
        results["per_class"] = self._compute_per_class(evaluator)
        return results

    def _compute_per_class(self, evaluator):
        """Read class AP from the same accumulated COCO evaluation arrays."""
        # COCO precision axes: [IoU threshold, recall threshold, class, area,
        # max detections]. Retain ALL IoUs for AP and only IoU=.50 for AP50.
        params = evaluator.params
        area_index = params.areaRngLbl.index("all")
        max_detections_index = params.maxDets.index(100)
        precision = evaluator.eval["precision"][:, :, :, area_index, max_detections_index]
        at_iou_50 = np.isclose(params.iouThrs, 0.50)

        per_class = {}
        # Class axis follows COCOeval's category order, not contiguous model
        # labels or the insertion order of categories in the annotation JSON.
        for class_index, category_id in enumerate(params.catIds):
            category_id = int(category_id)
            class_precision = precision[:, :, class_index]
            class_precision_50 = class_precision[at_iou_50]
            # -1 denotes undefined precision, never a zero-valued observation.
            valid = class_precision[class_precision >= 0]
            valid_50 = class_precision_50[class_precision_50 >= 0]
            per_class[category_id] = {
                "name": self._ground_truth.cats[category_id].get("name", str(category_id)),
                "ap": float(valid.mean()) if valid.size else -1.0,
                "ap_50": float(valid_50.mean()) if valid_50.size else -1.0,
            }
        return per_class
