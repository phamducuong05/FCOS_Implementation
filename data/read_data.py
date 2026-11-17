import json
from pathlib import Path

import config


def read_data(coco_root=None, split="train", include_image_ids=False):
    """Return (image_path, annotations) pairs for files in train2017 or val2017.

    Each image path is a string. Each annotation contains bbox, category_id,
    area, id, image_id, and iscrowd. Bounding boxes retain the COCO format
    [x, y, width, height]. Images without annotations have an empty list.
    Files absent from the JSON images list are skipped.
    With include_image_ids=True, return (image_path, annotations, image_id)
    triples instead. IDs come from the JSON images list, including empty-GT
    images; they are not inferred from filenames or annotation presence.
    """
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")

    coco_root = Path(config.COCO_ROOT if coco_root is None else coco_root)
    annotation_path = coco_root / "annotations" / f"instances_{split}2017.json"
    with annotation_path.open("r", encoding="utf-8") as file:
        coco_data = json.load(file)

    image_ids = {image["file_name"]: image["id"] for image in coco_data["images"]}
    annotations_by_image = {image["id"]: [] for image in coco_data["images"]}
    for annotation in coco_data["annotations"]:
        annotations_by_image[annotation["image_id"]].append(
            {
                "bbox": annotation["bbox"],
                "category_id": annotation["category_id"],
                "area": annotation["area"],
                "id": annotation["id"],
                "image_id": annotation["image_id"],
                "iscrowd": annotation["iscrowd"],
            }
        )

    image_annotation_pairs = []
    image_dir = coco_root / f"{split}2017"
    for image_path in sorted(image_dir.iterdir()):
        if image_path.is_file() and image_path.name in image_ids:
            image_id = image_ids[image_path.name]
            sample = (str(image_path), annotations_by_image[image_id])
            if include_image_ids:
                sample = (*sample, image_id)
            image_annotation_pairs.append(sample)

    return image_annotation_pairs
