import math
import random
from pathlib import Path
from xml.etree import ElementTree

import config


def resolve_voc_root(root=None):
    root = Path(config.VOC_ROOT if root is None else root).expanduser()
    # Accept the dataset mount, its VOC_dataset folder, or VOCdevkit itself.
    candidates = (root, root / "VOCdevkit", root / "VOC_dataset" / "VOCdevkit")
    # Both years need image folders, XML annotations and a trainval manifest.
    found = [path for path in candidates if all(
        (path / f"VOC{year}" / "ImageSets" / "Main" / "trainval.txt").is_file()
        and (path / f"VOC{year}" / "Annotations").is_dir()
        and (path / f"VOC{year}" / "JPEGImages").is_dir()
        for year in (2007, 2012)
    )]
    # Reject missing or ambiguous layouts instead of silently choosing a root.
    if len(found) != 1:
        raise FileNotFoundError(f"Expected VOC2007 and VOC2012 under VOCdevkit: {root}")
    return found[0]


def voc_split_entries(root, split="train", val_fraction=None, seed=None):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val' or 'test'")
    val_fraction = config.VOC_VAL_FRACTION if val_fraction is None else val_fraction
    seed = config.VOC_SPLIT_SEED if seed is None else seed
    if not 0 < val_fraction < 1:
        raise ValueError("VOC_VAL_FRACTION must be between 0 and 1")
    # Pool both trainval sets; keep VOC2007 test separate for final evaluation.
    # Each entry is (year, image_key), since keys can repeat across releases.
    entries = []
    for year in ((2007,) if split == "test" else (2007, 2012)):
        name = "test" if split == "test" else "trainval"
        manifest = root / f"VOC{year}" / "ImageSets" / "Main" / f"{name}.txt"
        keys = manifest.read_text(encoding="utf-8").split()
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(f"Empty or duplicate image IDs in {manifest}")
        # Image IDs may contain underscores, but must never contain path parts.
        if any(not key.replace("_", "").isdigit() or Path(key).name != key for key in keys):
            raise ValueError(f"Invalid VOC image ID in {manifest}")
        # Stable ordering makes the dataset indices reproducible when resuming.
        entries.extend((year, key) for key in sorted(keys))
    if split == "test":
        return entries
    if len(entries) < 2:
        raise ValueError("At least two images are needed for train/validation")
    # Round validation size up and keep at least one image in each subset.
    count = min(len(entries) - 1, max(1, math.ceil(len(entries) * val_fraction)))
    # Use a local generator; split construction must not alter training RNGs.
    validation = set(random.Random(seed).sample(range(len(entries)), count))
    # Train and val use the same sampled indices with opposite membership tests.
    # Preserve their order here; the training sampler handles batch shuffling.
    return [entry for index, entry in enumerate(entries) if (index in validation) == (split == "val")]


def read_voc_data(root=None, split="train", *, val_fraction=None, seed=None):
    root = resolve_voc_root(root)
    entries = voc_split_entries(root, split, val_fraction, seed)
    # Foreground IDs are 1..20 in VOC_CLASSES order; 0 is reserved for background.
    categories = [{"id": index, "name": name, "supercategory": "object"}
                  for index, name in enumerate(config.VOC_CLASSES, 1)]
    name_to_id = {category["name"]: category["id"] for category in categories}
    # samples feeds the Dataset; images/annotations/categories feed pycocotools.
    # Keep evaluator annotations in original image coordinates before transforms.
    samples, images, annotations = [], [], []
    for year, key in entries:
        directory = root / f"VOC{year}"
        xml_path = directory / "Annotations" / f"{key}.xml"
        image_path = directory / "JPEGImages" / f"{key}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        # Parse metadata once while building the dataset, not on every iteration.
        annotation = ElementTree.parse(xml_path).getroot()
        width = int(annotation.findtext("size/width"))
        height = int(annotation.findtext("size/height"))
        if min(width, height) <= 0 or annotation.findtext("filename") != image_path.name:
            raise ValueError(f"Invalid image metadata: {xml_path}")
        # Prefix the year to avoid collisions between the two releases.
        image_id = int(f"{year}{key.replace('_', '')}")
        # Relative file names remain valid when the dataset mount path changes.
        images.append({"id": image_id, "file_name": image_path.relative_to(root).as_posix(),
                       "width": width, "height": height})
        objects = []
        for obj in annotation.findall("object"):
            name = obj.findtext("name")
            if name not in name_to_id:
                raise ValueError(f"Unknown VOC class {name!r}: {xml_path}")
            xmin, ymin, xmax, ymax = [float(obj.findtext(f"bndbox/{edge}"))
                                      for edge in ("xmin", "ymin", "xmax", "ymax")]
            # VOC coordinates are inclusive, so xmin == xmax is a valid 1px box.
            if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
                raise ValueError(f"Invalid VOC bounding box: {xml_path}")
            # VOC uses 1-based inclusive coordinates. Convert to 0-based XYWH
            # with exclusive right/bottom edges, including one-pixel boxes.
            box = [xmin - 1, ymin - 1, xmax - xmin + 1, ymax - ymin + 1]
            difficult = int(obj.findtext("difficult", "0"))
            if difficult not in (0, 1):
                raise ValueError(f"Invalid difficult flag: {xml_path}")
            # Retain difficult objects: training will separate them into ignore_boxes.
            item = {"id": len(annotations) + 1, "image_id": image_id,
                    "category_id": name_to_id[name], "bbox": box,
                    "area": box[2] * box[3], "iscrowd": difficult, "difficult": difficult}
            # COCO-style AP treats difficult objects as crowd-ignore regions.
            # This protocol is intentionally distinct from official VOC2007 AP.
            annotations.append(item)
            objects.append(item)
        # One sample represents one image, including images with no objects.
        samples.append((str(image_path), objects, image_id))
    if len({image["id"] for image in images}) != len(images):
        raise ValueError("VOC image IDs collide after year-prefix conversion")
    return samples, {"images": images, "annotations": annotations, "categories": categories}
