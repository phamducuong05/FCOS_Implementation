"""Build detection DataLoaders using the dataset's train or val split."""

from torch.utils.data import DataLoader

import config


def collate_fn(batch):
    """Keep variable image sizes and different object counts in separate lists."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_dataloader(dataset, batch_size=None, num_workers=None, pin_memory=None):
    """Use config defaults for dataset.split, with optional loader overrides.

    The supplied dataset must expose split='train' or split='val'. Each
    sample must return (image, target). Images remain a list; padding and
    stacking into a tensor batch belong to the model's input processing.
    """
    split = getattr(dataset, "split", None)
    if split not in ("train", "val"):
        raise ValueError("dataset.split must be 'train' or 'val'")

    is_train = split == "train"
    if batch_size is None:
        batch_size = config.TRAIN_BATCH_SIZE if is_train else config.VAL_BATCH_SIZE
    if num_workers is None:
        num_workers = config.NUM_WORKERS
    if pin_memory is None:
        pin_memory = config.PIN_MEMORY

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=config.TRAIN_SHUFFLE if is_train else config.VAL_SHUFFLE,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=config.TRAIN_DROP_LAST if is_train else config.VAL_DROP_LAST,
        collate_fn=collate_fn,
    )
