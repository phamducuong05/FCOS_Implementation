"""Assign ground-truth class, box distances and centerness to FPN points."""

import torch
import config

from utils import (
    labels_to_contiguous,
    compute_centerness,
    compute_ltrb,
    generate_points,
    xywh_to_xyxy,
)


class TargetAssigner:
    """FCOS assignment for normalized detection targets and P3-P7 FPN.

    Call with (features, targets, image_sizes):
      features: dict p3..p7 of tensors [B, C, H, W].
      targets: B dictionaries with boxes [G, 4] in xywh format and labels [G]
        holding dataset category IDs. Optional ignore_boxes contains difficult GT.
      image_sizes: B (height, width) pairs AFTER resize and BEFORE padding.

    Output tensors flatten levels in p3..p7 order, then row-major per level:
      labels [B, P]: 1..C foreground, 0 background, -1 ignored points.
      regression [B, P, 4]: (l, t, r, b) distances in image pixels.
      centerness [B, P]: targets in [0, 1] for positive points.
      positive_mask [B, P]: regression/centerness loss must use only these.
      points [P, 2] and num_points_per_level: geometry for matching predictions.

    Regression and centerness are zero placeholders for non-positive points;
    they are NOT supervision for background. Classification must ignore -1.
    Center sampling is off by default; radius > 0 enables a square with
    half-width radius * level stride, clipped to the ground-truth box.
    """

    # Keep feature levels, strides and regression ranges in the same order.
    # Each range applies to max(l, t, r, b), measured in resized image pixels.
    level_names = ("p3", "p4", "p5", "p6", "p7")
    strides = (8, 16, 32, 64, 128)
    regression_ranges = ((0, 64), (64, 128), (128, 256), (256, 512), (512, float("inf")))

    def __init__(self, center_sampling_radius=0.0, category_ids=None):
        # Zero disables center sampling; positive values restrict candidate points.
        if center_sampling_radius < 0:
            raise ValueError("center_sampling_radius must be nonnegative")
        self.center_sampling_radius = center_sampling_radius
        self.category_ids = config.CATEGORY_IDS if category_ids is None else tuple(category_ids)

    # Targets come from geometry and annotations, so no gradient graph is needed.
    @torch.no_grad()
    def __call__(self, features, targets, image_sizes):
        # Read P3-P7 explicitly by name, regardless of dictionary insertion order.
        levels = [features[name] for name in self.level_names]
        batch_size = levels[0].shape[0]
        device = levels[0].device

        # Every image needs its own annotations and unpadded (height, width).
        if len(targets) != batch_size or len(image_sizes) != batch_size:
            raise ValueError("targets and image_sizes must match the feature batch size")
        if any(level.ndim != 4 or level.shape[0] != batch_size or level.device != device
               for level in levels):
            raise ValueError("FPN features must be [B, C, H, W] on the same device")

        # Call generate_points once PER LEVEL, producing a list of five tensors.
        # Each tensor has shape [H_level * W_level, 2] and stores (x, y) centers.
        # *level.shape[-2:] unpacks height and width into separate arguments.
        points_per_level = [
            generate_points(*level.shape[-2:], stride, device=device)
            for level, stride in zip(levels, self.strides)
        ]
        # Remember level lengths so flattened targets can be split back later.
        num_points_per_level = tuple(len(points) for points in points_per_level)
        total_points = sum(num_points_per_level)

        # B = batch size; P = total points across P3-P7.
        # Initially all points are background (label 0). Regression/centerness
        # stay zero for non-positive points and must be excluded from those losses.
        labels = torch.zeros((batch_size, total_points), dtype=torch.int64, device=device)
        regression = torch.zeros((batch_size, total_points, 4), device=device)
        centerness = torch.zeros((batch_size, total_points), device=device)

        # Assign each image independently because GT boxes and image sizes differ.
        for image_index, (target, image_size) in enumerate(zip(targets, image_sizes)):
            height, width = image_size
            if height <= 0 or width <= 0:
                raise ValueError("image_sizes must contain positive (height, width) pairs")
            # Move GT to the feature device. G denotes the number of GT boxes.
            boxes_xywh = target["boxes"].to(device=device, dtype=torch.float32)
            raw_labels = target["labels"].to(device=device)

            # Require one valid COCO xywh box and one label per GT object.
            if boxes_xywh.ndim != 2 or boxes_xywh.shape[1] != 4:
                raise ValueError("boxes must have shape [G, 4]")
            if raw_labels.ndim != 1 or len(raw_labels) != len(boxes_xywh):
                raise ValueError("labels must have shape [G] matching boxes")
            if not torch.isfinite(boxes_xywh).all() or (boxes_xywh[:, 2:] <= 0).any():
                raise ValueError("boxes must be finite with positive width and height")
            # Convert boxes [G, 4] to xyxy for distance calculations, and map raw
            # dataset category IDs to 1..C. Area is width * height, not a point distance.
            boxes = xywh_to_xyxy(boxes_xywh)
            gt_labels = labels_to_contiguous(raw_labels, self.category_ids)
            areas = boxes_xywh[:, 2] * boxes_xywh[:, 3]

            # offset tracks where the current level starts in the flattened P axis.
            offset = 0
            for points, stride, (lower, upper) in zip(
                points_per_level, self.strides, self.regression_ranges
            ):
                end = offset + len(points)

                # This slice is a view: writing it also updates the main labels tensor.
                level_labels = labels[image_index, offset:end]

                # Points outside the unpadded image must be ignored, not learned as
                # background. All generated coordinates are already nonnegative.
                valid_points = (points[:, 0] < width) & (points[:, 1] < height)
                level_labels[~valid_points] = -1

                # With no GT boxes, valid points keep label 0 and padding keeps -1.
                if len(boxes) > 0:
                    # For N points on this level and G GT boxes, compute [N, G, 4]
                    # distances in (l, t, r, b) order using broadcasting.
                    distances = compute_ltrb(points, boxes)

                    # A point is strictly inside a box only if ALL four distances
                    # are positive. Points exactly on a box edge are excluded.
                    inside = distances.min(dim=-1).values > 0

                    # Both range endpoints are inclusive. Each point/GT pair must
                    # fit this level's range; this uses GT distances, not predictions.
                    max_distance = distances.max(dim=-1).values
                    in_range = (max_distance >= lower) & (max_distance <= upper)

                    # [N, G] mask: only inside, in-range, non-padding pairs can match.
                    # valid_points[:, None] broadcasts one point-validity flag over G.
                    candidates = inside & in_range & valid_points[:, None]

                    if self.center_sampling_radius > 0:
                        # Build a square around each GT center. Its half-width is
                        # radius * stride; intersect it with the original GT box.
                        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                        radius = self.center_sampling_radius * stride
                        center_boxes = torch.cat((
                            torch.maximum(centers - radius, boxes[:, :2]),
                            torch.minimum(centers + radius, boxes[:, 2:]),
                        ), dim=-1)
                        # Add this condition to the existing candidate mask. Keep
                        # distances to the ORIGINAL box for regression and centerness.
                        in_center = compute_ltrb(points, center_boxes).min(dim=-1).values > 0
                        candidates &= in_center

                    # Repeat GT areas over points, then replace invalid pairs with
                    # infinity. Filter FIRST so an invalid small box cannot win.
                    candidate_areas = areas[None, :].expand(len(points), -1)
                    candidate_areas = candidate_areas.masked_fill(~candidates, float("inf"))

                    # Reduce over GT boxes (dim=1), choosing the smallest valid box
                    # for each point. Equal-area ties select the first GT in order.
                    min_area, matched_gt = candidate_areas.min(dim=1)

                    # If every candidate area is infinity, that point has no match.
                    # matched_gt is meaningful only where positive is True.
                    positive = torch.isfinite(min_area)

                    # Select paired point/GT indices to extract one [4] distance
                    # target per positive point, giving chosen_distances [N_pos, 4].
                    point_indices = positive.nonzero(as_tuple=True)[0]
                    chosen_gt = matched_gt[positive]
                    chosen_distances = distances[point_indices, chosen_gt]

                    # Write targets ONLY for positives. Background/padding retain
                    # zero distance/centerness placeholders and labels 0/-1.
                    level_labels[positive] = gt_labels[chosen_gt]
                    regression[image_index, offset:end][positive] = chosen_distances

                    # Centerness is computed from the chosen GT distances. It is a
                    # continuous target, not another threshold for positive assignment.
                    centerness[image_index, offset:end][positive] = compute_centerness(chosen_distances)

                # The next level writes immediately after the current level's slice.
                offset = end

            # Difficult VOC objects do not supervise regression/classification.
            # Keep regular positives when regular and difficult boxes overlap.
            if "ignore_boxes" in target:
                ignored = target["ignore_boxes"].to(device=device, dtype=torch.float32)
                if (ignored.ndim != 2 or ignored.shape[1] != 4 or not torch.isfinite(ignored).all()
                        or (ignored[:, 2:] <= 0).any()):
                    raise ValueError("ignore_boxes must be finite positive XYWH boxes [N, 4]")
                if len(ignored):
                    # Compare all FPN points with all difficult boxes: [P, G, 4].
                    # Positive distances to every edge mean strictly inside a box;
                    # any(dim=1) accepts membership in at least one difficult box.
                    inside_ignored = (compute_ltrb(torch.cat(points_per_level), xywh_to_xyxy(ignored))
                                      .min(dim=-1).values > 0).any(dim=1)
                    # Only replace background (0). Regular positives take priority,
                    # and padding points already ignored (-1) stay unchanged.
                    labels[image_index, inside_ignored & (labels[image_index] == 0)] = -1

        # Flatten point coordinates in the SAME P3-P7 order as the target tensors.
        # positive_mask selects regression/centerness supervision; classification
        # instead uses labels >= 0 so that background contributes but padding does not.
        return {
            "labels": labels,
            "regression": regression,
            "centerness": centerness,
            "positive_mask": labels > 0,
            "points": torch.cat(points_per_level, dim=0),
            "num_points_per_level": num_points_per_level,
        }
