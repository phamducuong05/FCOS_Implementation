import unittest
from unittest.mock import patch

import torch
from torch.utils.data import Dataset

import config
from data.dataloader import build_dataloader


class IndexedDataset(Dataset):
    """Small images expose which dataset samples each batch actually reads."""

    def __init__(self, size=10, split="train"):
        self.size = size
        self.split = split

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.full((3, 2, 2), float(index)), {"image_id": index}


def batch_ids(batch):
    return [target["image_id"] for target in batch[1]]


class ResumableDataLoaderTests(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(config, TRAIN_SHUFFLE=True, TRAIN_DROP_LAST=False,
                                  VAL_SHUFFLE=False, VAL_DROP_LAST=False)
        settings.start()
        self.addCleanup(settings.stop)

    def make_loader(self, size=10, batch_size=3):
        return build_dataloader(IndexedDataset(size), batch_size=batch_size,
                                num_workers=0, pin_memory=False, resumable=True)

    def fixed_state(self):
        return {"order": torch.tensor([7, 2, 9, 0, 4, 6, 1, 8, 5, 3]),
                "next_batch": 0, "dataset_size": 10, "batch_size": 3,
                "shuffle": True, "drop_last": False}

    def test_resume_reads_only_untrained_batches_after_read_ahead(self):
        loader = self.make_loader()
        sampler = loader.batch_sampler
        sampler.load_state_dict(self.fixed_state())
        # Simulate prefetch reading the entire pass, but only two updates finish.
        self.assertEqual([batch_ids(batch) for batch in loader],
                         [[7, 2, 9], [0, 4, 6], [1, 8, 5], [3]])
        sampler.mark_batch_complete()
        sampler.mark_batch_complete()

        resumed = self.make_loader()
        resumed.batch_sampler.load_state_dict(sampler.state_dict())
        self.assertEqual([batch_ids(batch) for batch in resumed], [[1, 8, 5], [3]])

    def test_partial_pass_keeps_order_and_last_small_batch(self):
        loader = self.make_loader()
        loader.batch_sampler.load_state_dict(self.fixed_state())
        iterator = iter(loader)
        self.assertEqual(batch_ids(next(iterator)), [7, 2, 9])
        loader.batch_sampler.mark_batch_complete()
        self.assertEqual(len(loader), 4)
        self.assertEqual([batch_ids(batch) for batch in loader],
                         [[0, 4, 6], [1, 8, 5], [3]])

    def test_new_shuffle_starts_only_after_every_batch_is_completed(self):
        with torch.random.fork_rng():
            torch.manual_seed(123)
            loader = self.make_loader()
            first = []
            for batch in loader:
                first.extend(batch_ids(batch))
                loader.batch_sampler.mark_batch_complete()
            second = []
            for batch in loader:
                second.extend(batch_ids(batch))
                loader.batch_sampler.mark_batch_complete()
        self.assertEqual(sorted(first), list(range(10)))
        self.assertEqual(sorted(second), list(range(10)))
        self.assertNotEqual(first, second)

    def test_state_before_first_batch_and_at_pass_end_can_be_restored(self):
        loader = self.make_loader()
        restored = self.make_loader()
        restored.batch_sampler.load_state_dict(loader.batch_sampler.state_dict())
        seen = []
        for batch in restored:
            seen.extend(batch_ids(batch))
            restored.batch_sampler.mark_batch_complete()
        self.assertEqual(sorted(seen), list(range(10)))
        loader.batch_sampler.load_state_dict(restored.batch_sampler.state_dict())
        self.assertEqual(sum(len(batch_ids(batch)) for batch in loader), 10)

    def test_snapshot_and_loaded_state_do_not_share_mutable_order(self):
        loader = self.make_loader()
        state = self.fixed_state()
        loader.batch_sampler.load_state_dict(state)
        state["order"][0] = 3
        snapshot = loader.batch_sampler.state_dict()
        snapshot["order"][0] = 5
        self.assertEqual(batch_ids(next(iter(loader))), [7, 2, 9])

    def test_incompatible_settings_are_rejected_without_changing_progress(self):
        loader = self.make_loader()
        loader.batch_sampler.load_state_dict(self.fixed_state())
        for key, value in (("dataset_size", 11), ("batch_size", 2),
                           ("shuffle", False), ("drop_last", True)):
            state = self.fixed_state()
            state[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                loader.batch_sampler.load_state_dict(state)
        self.assertEqual(batch_ids(next(iter(loader))), [7, 2, 9])

    def test_invalid_order_and_cursor_are_rejected(self):
        loader = self.make_loader()
        for order in (torch.tensor([0] * 10), torch.arange(1, 11),
                      torch.arange(9), torch.arange(10).float(), torch.arange(10).reshape(2, 5)):
            state = self.fixed_state()
            state["order"] = order
            with self.subTest(order=order), self.assertRaises(ValueError):
                loader.batch_sampler.load_state_dict(state)
        for cursor in (-1, 5, True, 1.5):
            state = self.fixed_state()
            state["next_batch"] = cursor
            with self.subTest(cursor=cursor), self.assertRaises(ValueError):
                loader.batch_sampler.load_state_dict(state)

    def test_completing_more_batches_than_the_pass_contains_is_rejected(self):
        loader = self.make_loader(size=1)
        list(loader)
        loader.batch_sampler.mark_batch_complete()
        with self.assertRaises(ValueError):
            loader.batch_sampler.mark_batch_complete()

    def test_sequential_mode_and_explicit_drop_last_are_preserved(self):
        with patch.multiple(config, TRAIN_SHUFFLE=False, TRAIN_DROP_LAST=True):
            loader = self.make_loader(size=7)
        self.assertEqual([batch_ids(batch) for batch in loader], [[0, 1, 2], [3, 4, 5]])

    def test_default_train_and_validation_loaders_keep_existing_behavior(self):
        with patch.object(config, "TRAIN_SHUFFLE", False):
            loader = build_dataloader(IndexedDataset(7), batch_size=3, num_workers=0)
        self.assertEqual(loader.batch_size, 3)
        self.assertEqual([batch_ids(batch) for batch in loader], [[0, 1, 2], [3, 4, 5], [6]])
        validation = build_dataloader(IndexedDataset(4, "val"), batch_size=3, num_workers=0)
        self.assertEqual([batch_ids(batch) for batch in validation], [[0, 1, 2], [3]])
        with self.assertRaises(ValueError):
            build_dataloader(IndexedDataset(4, "val"), resumable=True)


if __name__ == "__main__":
    unittest.main()
