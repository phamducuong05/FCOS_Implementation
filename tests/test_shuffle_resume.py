import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset

import config
from checkpoint import load_checkpoint, save_checkpoint
from data.dataloader import build_dataloader
from trainer import Trainer


class IndexedTrainingDataset(Dataset):
    split = "train"

    def __init__(self, size=8):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.full((3, 4, 4), float(index)), {}


class RecordingModel(nn.Module):
    """Different sample IDs produce different gradients and record real reads."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.seen = []

    def forward(self, images):
        ids = images[:, 0, 0, 0]
        self.seen.append(ids.to(dtype=torch.int64).tolist())
        return self.weight * (ids.mean() + 1), {}


class SquaredLoss(nn.Module):
    def forward(self, prediction, assigned):
        return {"classification": prediction.square(),
                "regression": prediction * 0, "centerness": prediction * 0}


def no_assignment(features, targets, image_sizes):
    return {}


class ShuffleResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        settings = patch.multiple(
            config, CHECKPOINT_DIR=self.directory, CHECKPOINT_INTERVAL=1,
            VALIDATION_INTERVAL=1000, TRAIN_LOG_INTERVAL=0,
            TRAIN_SHUFFLE=True, TRAIN_DROP_LAST=False,
            OPTIMIZER="sgd", LEARNING_RATE=.001, MOMENTUM=.9,
            WEIGHT_DECAY=0., LR_SCHEDULER="step", LR_STEP_SIZE=2, LR_GAMMA=.5,
            LR_WARMUP_ITERATIONS=0, GRAD_ACCUM_STEPS=1,
        )
        settings.start()
        self.addCleanup(settings.stop)
        capture = redirect_stdout(StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def make_trainer(self, *, resumable=True, batch_size=3, size=8, workers=0):
        loader = build_dataloader(IndexedTrainingDataset(size), batch_size=batch_size,
                                  num_workers=workers, pin_memory=False, resumable=resumable)
        trainer = Trainer(RecordingModel(), loader, device="cpu",
                          criterion=SquaredLoss(), assigner=no_assignment)
        # Release live worker iterators even when an assertion fails on Windows.
        self.addCleanup(setattr, trainer, "_train_iterator", None)
        return trainer

    def initialize_order(self, trainer):
        trainer.train_loader.batch_sampler.load_state_dict({
            "order": torch.tensor([5, 0, 7, 2, 6, 1, 4, 3]), "next_batch": 0,
            "dataset_size": 8, "batch_size": 3, "shuffle": True, "drop_last": False,
        })

    def test_resume_keeps_remaining_samples_and_optimizer_updates_with_prefetch(self):
        for workers in (0, 2):
            with self.subTest(workers=workers):
                trainer = self.make_trainer(workers=workers)
                self.initialize_order(trainer)
                trainer.train(max_iterations=2)
                saved = self.directory / "at_step_2.pth"
                saved.write_bytes((self.directory / "last_checkpoint.pth").read_bytes())
                payload = torch.load(saved, weights_only=True)
                self.assertEqual(payload["data_state"]["next_batch"], 2)
                self.assertEqual(payload["data_state"]["order"].tolist(), [5, 0, 7, 2, 6, 1, 4, 3])
                trainer.train(max_iterations=3)
                expected = trainer.model.weight.detach().clone()

                resumed = self.make_trainer(workers=workers)
                resumed.resume(saved)
                resumed.train(max_iterations=3)
                self.assertEqual(trainer.model.seen, [[5, 0, 7], [2, 6, 1], [4, 3]])
                self.assertEqual(resumed.model.seen, [[4, 3]])
                torch.testing.assert_close(resumed.model.weight, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    resumed.optimizer.state[resumed.model.weight]["momentum_buffer"],
                    trainer.optimizer.state[trainer.model.weight]["momentum_buffer"], rtol=0, atol=0,
                )
                self.assertEqual(resumed.scheduler.state_dict(), trainer.scheduler.state_dict())

    def test_resume_at_pass_end_visits_every_image_in_the_next_pass(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        trainer.train(max_iterations=3)
        saved = self.directory / "last_checkpoint.pth"
        resumed = self.make_trainer()
        resumed.resume(saved)
        self.assertEqual(resumed.train_loader.batch_sampler.state_dict()["next_batch"], 3)
        resumed.train(max_iterations=6)
        self.assertEqual(sorted(index for batch in resumed.model.seen for index in batch), list(range(8)))
        self.assertEqual([len(batch) for batch in resumed.model.seen], [3, 3, 2])

    def test_failed_optimizer_update_does_not_commit_the_batch(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        trainer.train(max_iterations=1)
        with patch.object(trainer.optimizer, "step", side_effect=RuntimeError("optimizer failed")):
            with self.assertRaisesRegex(RuntimeError, "optimizer failed"):
                trainer.train(max_iterations=2)
        self.assertEqual(trainer.train_loader.batch_sampler.state_dict()["next_batch"], 1)
        self.assertEqual(trainer.global_step, 1)
        resumed = self.make_trainer()
        resumed.resume(self.directory / "last_checkpoint.pth")
        resumed.train(max_iterations=2)
        self.assertEqual(resumed.model.seen, [[2, 6, 1]])

    def test_incompatible_loader_is_rejected_before_loading_model_weights(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        trainer.train(max_iterations=1)
        for changes in ({"batch_size": 2}, {"size": 9}):
            with self.subTest(changes=changes):
                resumed = self.make_trainer(**changes)
                with self.assertRaises(ValueError):
                    resumed.resume(self.directory / "last_checkpoint.pth")
                self.assertEqual(resumed.model.weight.item(), 1.)
                self.assertEqual(resumed.global_step, 0)

    def test_saved_data_order_requires_a_resumable_loader(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        trainer.train(max_iterations=1)
        resumed = self.make_trainer(resumable=False)
        with self.assertRaisesRegex(ValueError, "sampler"):
            resumed.resume(self.directory / "last_checkpoint.pth")
        self.assertEqual(resumed.model.weight.item(), 1.)

    def test_legacy_checkpoint_cannot_silently_restart_a_resumable_loader(self):
        trainer = self.make_trainer(resumable=False)
        trainer.train(max_iterations=1)
        saved = self.directory / "last_checkpoint.pth"
        payload = torch.load(saved, weights_only=True)
        payload["format_version"] = 2
        payload.pop("data_state", None)
        torch.save(payload, saved)
        resumed = self.make_trainer()
        with self.assertRaisesRegex(ValueError, "sampler state"):
            resumed.resume(saved)
        # A conventional loader can still restore old model/optimizer progress.
        conventional = self.make_trainer(resumable=False)
        self.assertEqual(conventional.resume(saved)["global_step"], 1)

    def test_pending_validation_is_retried_before_reading_the_next_batch(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        with patch.object(config, "VALIDATION_INTERVAL", 2), \
                patch("trainer.evaluate", side_effect=RuntimeError("validation failed")):
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                trainer.train(max_iterations=3, val_loader=[], metrics=object())
        resumed = self.make_trainer()
        resumed.resume(self.directory / "last_checkpoint.pth")
        validation_reads = []

        def validate(*args, **kwargs):
            validation_reads.append(list(resumed.model.seen))
            return {"map": .2}

        with patch("trainer.evaluate", side_effect=validate):
            resumed.train(max_iterations=3, val_loader=[], metrics=object())
        self.assertEqual(validation_reads, [[], [[4, 3]]])
        self.assertEqual(resumed.model.seen, [[4, 3]])

    def test_checkpoint_helpers_restore_data_state_without_changing_progress_format(self):
        trainer = self.make_trainer()
        self.initialize_order(trainer)
        trainer.train_one_step()
        saved = self.directory / "manual.pth"
        save_checkpoint(trainer.model, trainer.optimizer, saved, scheduler=trainer.scheduler,
                        global_step=1, sampler=trainer.train_loader.batch_sampler)
        restored = self.make_trainer()
        progress = load_checkpoint(restored.model, restored.optimizer, saved,
                                   scheduler=restored.scheduler, sampler=restored.train_loader.batch_sampler)
        self.assertEqual(progress, {"global_step": 1, "best_map": None, "validation_pending": False})
        _, targets = next(iter(restored.train_loader))
        self.assertEqual(len(targets), 3)
        self.assertEqual(restored.train_loader.batch_sampler.state_dict()["next_batch"], 1)
        self.assertEqual(restored.train_loader.batch_sampler.state_dict()["order"].tolist(),
                         [5, 0, 7, 2, 6, 1, 4, 3])

    def test_resumable_sampling_rejects_out_of_order_batch_delivery(self):
        from torch.utils.data import DataLoader
        from data.dataloader import collate_fn
        from data.sampler import ResumableBatchSampler

        loader = DataLoader(IndexedTrainingDataset(),
                            batch_sampler=ResumableBatchSampler(8, 3),
                            num_workers=2, in_order=False, collate_fn=collate_fn)
        with self.assertRaisesRegex(ValueError, "in_order"):
            Trainer(RecordingModel(), loader, device="cpu", criterion=SquaredLoss())

    def test_gradient_accumulation_crosses_pass_boundary_resumes_and_rolls_back(self):
        with patch.object(config, "GRAD_ACCUM_STEPS", 4):
            trainer = self.make_trainer()
            self.initialize_order(trainer)
            # Dataset has 8 samples with batch_size=3 -> 3 batches per pass.
            # 1 iteration with GRAD_ACCUM_STEPS=4 consumes all 3 batches of pass 1
            # plus batch 0 of pass 2.
            trainer.train(max_iterations=1)
            self.assertEqual(trainer.model.seen[:3], [[5, 0, 7], [2, 6, 1], [4, 3]])
            self.assertEqual(len(trainer.model.seen), 4)
            self.assertEqual(trainer.train_loader.batch_sampler.state_dict()["next_batch"], 1)
            saved = self.directory / "accum_step_1.pth"
            saved.write_bytes((self.directory / "last_checkpoint.pth").read_bytes())

            # A failed optimizer update must roll back the sampler cursor cleanly.
            before_state = trainer.train_loader.batch_sampler.state_dict()
            with patch.object(trainer.optimizer, "step", side_effect=RuntimeError("accum boom")):
                with self.assertRaisesRegex(RuntimeError, "accum boom"):
                    trainer.train(max_iterations=2)
            after_state = trainer.train_loader.batch_sampler.state_dict()
            self.assertEqual(after_state["next_batch"], before_state["next_batch"])
            torch.testing.assert_close(after_state["order"], before_state["order"])

            # Resuming continues cleanly from batch 1 of pass 2.
            resumed = self.make_trainer()
            resumed.resume(saved)
            self.assertEqual(resumed.train_loader.batch_sampler.state_dict()["next_batch"], 1)
            resumed.train(max_iterations=2)
            self.assertEqual(resumed.global_step, 2)
            self.assertEqual(len(resumed.model.seen), 4)


if __name__ == "__main__":
    unittest.main()
