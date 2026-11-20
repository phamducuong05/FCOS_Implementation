"""Build detection DataLoaders using the dataset's train or val split."""

from torch.utils.data import DataLoader

import config

from .sampler import ResumableBatchSampler


def collate_fn(batch):
    """Keep variable image sizes and different object counts in separate lists."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_dataloader(dataset, batch_size=None, num_workers=None, pin_memory=None, *, resumable=False):
    """Use config defaults for dataset.split, with optional loader overrides.

    The supplied dataset must expose split='train' or split='val'. Each
    sample must return (image, target). Images remain a list; padding and
    stacking into a tensor batch belong to the model's input processing.

    resumable=True is training-only and exposes a ResumableBatchSampler at
    loader.batch_sampler. Its cursor must be committed after EACH successful
    optimizer update; Trainer handles this automatically. This remains opt-in.
    Use TRAIN_DROP_LAST=False to include every image before the next shuffle.
    """
    split = getattr(dataset, "split", None)
    if split not in ("train", "val", "test"):
        raise ValueError("dataset.split must be 'train', 'val' or 'test'")

    is_train = split == "train"
    if resumable and not is_train:
        raise ValueError("resumable sampling is only supported for the train split")
    if batch_size is None:
        batch_size = config.TRAIN_BATCH_SIZE if is_train else config.VAL_BATCH_SIZE
    if num_workers is None:
        num_workers = config.NUM_WORKERS
    if pin_memory is None:
        pin_memory = config.PIN_MEMORY

    if resumable:
        return DataLoader(
            dataset,
            batch_sampler=ResumableBatchSampler(
                len(dataset), batch_size, shuffle=config.TRAIN_SHUFFLE,
                drop_last=config.TRAIN_DROP_LAST,
            ),
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=config.TRAIN_SHUFFLE if is_train else config.VAL_SHUFFLE,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=config.TRAIN_DROP_LAST if is_train else config.VAL_DROP_LAST,
        collate_fn=collate_fn,
    )
