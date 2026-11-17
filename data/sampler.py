"""Batch sampling that separates reading samples from completing training updates."""

import torch
from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler):
    """Keep one index permutation until every batch has finished training.

    Iterating may read ahead, so it NEVER advances the saved training cursor.
    The trainer must call mark_batch_complete() after a finished batch attempt,
    including an intentional AMP overflow skip, but never after an exception.
    Recreating an iterator repeats any batches that were read but not completed.
    len(sampler) is the number of batches in a FULL pass, including after resume.
    """

    def __init__(self, dataset_size, batch_size, shuffle=True, drop_last=False):
        for name, value, minimum in (("dataset_size", dataset_size, 0),
                                     ("batch_size", batch_size, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise ValueError("shuffle and drop_last must be booleans")
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._order = None
        self._next_batch = 0
        self._issued_batches = 0

    def __len__(self):
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # A new permutation is allowed only after the previous pass was trained.
        if self._order is None or self._next_batch == len(self):
            self._order = (torch.randperm(self.dataset_size, device="cpu") if self.shuffle
                           else torch.arange(self.dataset_size, device="cpu"))
            self._next_batch = 0
            self._issued_batches = 0
        for batch_index in range(self._next_batch, len(self)):
            start = batch_index * self.batch_size
            self._issued_batches = max(self._issued_batches, batch_index + 1)
            yield self._order[start:start + self.batch_size].tolist()

    def mark_batch_complete(self):
        """Commit ONE yielded batch after its optimizer update has succeeded."""
        if self._next_batch >= self._issued_batches:
            raise ValueError("no yielded, unfinished batch is available to complete")
        self._next_batch += 1

    def state_dict(self):
        """Return an independent CPU snapshot; it contains no RNG state."""
        return {
            "order": None if self._order is None else self._order.clone(),
            "next_batch": self._next_batch,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state):
        """Restore progress before creating a new DataLoader iterator.

        Reuse the SAME dataset and index-to-image mapping. Matching dataset size
        alone cannot detect that a dataset was replaced or reordered. No active
        iterator should be reused after loading this state.
        """
        required = {"order", "next_batch", "dataset_size", "batch_size", "shuffle", "drop_last"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("incomplete batch sampler state")
        for name in ("dataset_size", "batch_size", "shuffle", "drop_last"):
            value = state[name]
            expected = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"saved sampler {name} does not match the current loader")
        cursor = state["next_batch"]
        if (isinstance(cursor, bool) or not isinstance(cursor, int)
                or not 0 <= cursor <= len(self)):
            raise ValueError("next_batch must be an integer within the current pass")
        order = state["order"]
        if order is None:
            if cursor != 0:
                raise ValueError("an uninitialized order must have next_batch=0")
        else:
            if (not isinstance(order, torch.Tensor) or order.dtype != torch.int64
                    or order.ndim != 1 or order.numel() != self.dataset_size):
                raise ValueError("order must be a one-dimensional int64 index permutation")
            order = order.detach().to(device="cpu").clone()
            if not torch.equal(order.sort().values, torch.arange(self.dataset_size, device="cpu")):
                raise ValueError("order must contain every dataset index exactly once")
        # Validate everything BEFORE replacing the current sampling progress.
        self._order = order
        self._next_batch = cursor
        self._issued_batches = cursor
