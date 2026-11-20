"""Image batching, geometry and COCO label helpers shared by FCOS."""

import torch


# Sorted category IDs from COCO instances annotations; IDs are not contiguous.
COCO_CATEGORY_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)


def batch_images(images, size_divisible=32):
    """Pad normalized RGB images into a batch and retain unpadded sizes.

    Input: a nonempty list of [3, H, W] tensors sharing dtype and device.
    Return: (batched_images [B, 3, H_pad, W_pad], image_sizes).
    image_sizes contains original (height, width) pairs in input order.

    The largest height and width in THIS batch are rounded up independently
    to multiples of size_divisible. Images keep their top-left origin; zeros
    are added only at the bottom/right, so boxes do not need to move.
    This function does not resize, normalize or transfer images to a device.
    """
    if not images:
        raise ValueError("images must contain at least one image")
    if not isinstance(size_divisible, int) or size_divisible <= 0:
        raise ValueError("size_divisible must be a positive integer")
    if any(not isinstance(image, torch.Tensor) or image.ndim != 3
           or image.shape[0] != 3 or min(image.shape[-2:]) <= 0 for image in images):
        raise ValueError("each image must have shape [3, H, W] with positive H and W")
    if any(image.dtype != images[0].dtype or image.device != images[0].device for image in images):
        raise ValueError("all images must share dtype and device")

    # Save real image extents BEFORE padding for TargetAssigner's valid-point mask.
    image_sizes = [tuple(image.shape[-2:]) for image in images]
    max_height = max(height for height, width in image_sizes)
    max_width = max(width for height, width in image_sizes)
    padded_height = ((max_height + size_divisible - 1) // size_divisible) * size_divisible
    padded_width = ((max_width + size_divisible - 1) // size_divisible) * size_divisible

    # Allocate on the input device with the same dtype; padded pixels stay zero.
    batched_images = images[0].new_zeros((len(images), 3, padded_height, padded_width))
    for index, (image, (height, width)) in enumerate(zip(images, image_sizes)):
        batched_images[index, :, :height, :width] = image
    return batched_images, image_sizes


def generate_points(height, width, stride, device=None):
    """Return [H*W, 2] (x, y) centers in resized image coordinates.

    Rows are flattened in row-major order: x varies fastest. Predictions
    must use the same order, e.g. permute(N, H, W, C) before flattening.
    """
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * stride
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)


def xywh_to_xyxy(boxes):
    """Convert [..., 4] COCO boxes without modifying the input tensor."""
    return torch.cat((boxes[..., :2], boxes[..., :2] + boxes[..., 2:]), dim=-1)


def compute_ltrb(points, boxes):
    """Return [P, G, 4] distances from P points to G xyxy boxes.

    Every distance is positive exactly when the point is strictly inside
    the box. Zero distances put a point on the boundary, not inside it.
    """
    x, y = points[:, 0, None], points[:, 1, None]
    return torch.stack(
        (x - boxes[None, :, 0], y - boxes[None, :, 1],
         boxes[None, :, 2] - x, boxes[None, :, 3] - y),
        dim=-1,
    )


def compute_centerness(ltrb):
    """Compute [...] centerness from positive [..., 4] (l, t, r, b) targets."""
    lr = ltrb[..., (0, 2)]
    tb = ltrb[..., (1, 3)]
    return ((lr.min(dim=-1).values / lr.max(dim=-1).values)
            * (tb.min(dim=-1).values / tb.max(dim=-1).values)).sqrt()


def coco_labels_to_contiguous(labels):
    """Map raw COCO category IDs to 1..80; reserve 0 for background.

    Foreground label k corresponds to classification logit channel k-1.
    COCO_CATEGORY_IDS[k-1] converts it back for COCO evaluation.
    """
    return labels_to_contiguous(labels, COCO_CATEGORY_IDS)


def labels_to_contiguous(labels, category_ids):
    # Convert dataset IDs to consecutive foreground labels without changing shape.
    # VOC IDs 1..20 stay unchanged; COCO IDs with gaps map to 1..80.
    if labels.dtype != torch.int64:
        raise ValueError("labels must have dtype torch.int64")
    category_ids = tuple(category_ids)
    if not category_ids or category_ids != tuple(sorted(set(category_ids))) or min(category_ids) < 1:
        raise ValueError("category_ids must be sorted, unique positive integers")
    ids = labels.new_tensor(category_ids)
    # searchsorted returns each label's position in the sorted category table.
    indices = torch.searchsorted(ids, labels)
    # An insertion position does not guarantee membership; verify the actual ID.
    # Clamp only for safe indexing when a label is larger than the last category.
    valid = (indices < len(ids)) & (ids[indices.clamp(max=len(ids) - 1)] == labels)
    if not valid.all():
        raise ValueError("labels contain an invalid category ID")
    # Reserve label 0 for background; index 0 therefore becomes foreground 1.
    return indices + 1
