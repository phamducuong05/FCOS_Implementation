import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from data.dataloader import collate_fn
from models.fcos import FCOS
from trainer import Trainer, build_optimizer


class ScalarModel(nn.Module):
    """A scalar model makes optimizer updates exactly predictable in loop tests."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, images):
        return self.weight, {}


class ScalarLoss(nn.Module):
    def forward(self, prediction, assigned):
        return {
            "classification": prediction.square(),
            "regression": prediction * 0,
            "centerness": prediction * 0,
        }


def empty_assignment(features, targets, image_sizes):
    return {}


def make_loader(empty_targets=False):
    samples = []
    for height, width in ((48, 64), (64, 40)):
        target = {
            "boxes": torch.empty(0, 4) if empty_targets else torch.tensor([[0., 0., 24., 32.]]),
            "labels": torch.empty(0, dtype=torch.int64) if empty_targets else torch.tensor([1]),
        }
        samples.append((torch.randn(3, height, width), target))
    return DataLoader(samples, batch_size=2, collate_fn=collate_fn)


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def test_real_fcos_training_updates_model_and_returns_plain_loss_values(self):
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.001, LR_SCHEDULER=None):
            model = FCOS().eval()
            before = model.head.cls_logits.bias.detach().clone()
            trainer = Trainer(model, make_loader(), device="cpu")
            history = trainer.train(num_epochs=1)

        self.assertEqual(len(history), 1)
        self.assertEqual(trainer.epoch, 1)
        self.assertEqual(trainer.global_step, 1)
        self.assertIsNone(trainer.scheduler)
        self.assertTrue(model.training)
        self.assertFalse(torch.equal(before, model.head.cls_logits.bias.detach()))
        self.assertEqual(set(history[0]), {"classification", "regression", "centerness", "total"})
        for value in history[0].values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        self.assertAlmostEqual(history[0]["total"], sum(
            history[0][name] for name in ("classification", "regression", "centerness")
        ), places=5)

    def test_gradients_are_reset_between_batches(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER=None):
            trainer = Trainer(ScalarModel(), [batch, batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            summary = trainer.train_one_epoch()

        # For L=w^2 and lr=.1: 1 -> .8 -> .64. Without zero_grad: 1 -> .8 -> .44.
        self.assertAlmostEqual(trainer.model.weight.item(), 0.64, places=6)
        self.assertAlmostEqual(summary["classification"], (1.0 + 0.64) / 2, places=6)
        self.assertEqual(trainer.global_step, 2)

    def test_scheduler_runs_after_each_epoch_and_optimizer_state_is_retained(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER="step", LR_STEP_SIZE=1, LR_GAMMA=0.5):
            trainer = Trainer(ScalarModel(), [batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            optimizer = trainer.optimizer
            trainer.train(num_epochs=2)

        # Epoch 1 uses lr=.1, epoch 2 uses lr=.05: 1 -> .8 -> .72.
        self.assertAlmostEqual(trainer.model.weight.item(), 0.72, places=6)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.025)
        self.assertIs(trainer.optimizer, optimizer)
        self.assertEqual(trainer.scheduler.last_epoch, 2)
        self.assertEqual(trainer.epoch, 2)
        self.assertEqual(trainer.global_step, 2)

    def test_no_gt_batch_still_updates_background_classification(self):
        with patch.multiple(config, OPTIMIZER="sgd", LR_SCHEDULER=None):
            trainer = Trainer(FCOS(), make_loader(empty_targets=True), device="cpu")
            summary = trainer.train_one_epoch()
        self.assertGreater(summary["classification"], 0)
        self.assertEqual(summary["regression"], 0)
        self.assertEqual(summary["centerness"], 0)
        self.assertEqual(trainer.global_step, 1)

    def test_optimizer_can_use_adamw_and_skips_frozen_parameters(self):
        model = nn.Linear(2, 1)
        model.weight.requires_grad_(False)
        with patch.multiple(config, OPTIMIZER="adamw", LEARNING_RATE=0.002, WEIGHT_DECAY=0.01):
            optimizer = build_optimizer(model)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.002)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual([id(p) for p in optimizer.param_groups[0]["params"]], [id(model.bias)])

    def test_empty_loader_and_invalid_epoch_count_are_rejected(self):
        with patch.multiple(config, OPTIMIZER="sgd", LR_SCHEDULER=None):
            trainer = Trainer(ScalarModel(), [], device="cpu")
        with self.assertRaisesRegex(ValueError, "no batches"):
            trainer.train_one_epoch()
        self.assertEqual(trainer.epoch, 0)
        for value in (0, -1, 1.5):
            with self.subTest(num_epochs=value), self.assertRaises(ValueError):
                trainer.train(num_epochs=value)

    def test_logs_show_branch_batch_losses_and_separate_epoch_mean(self):
        class BranchLoss(nn.Module):
            def forward(self, prediction, assigned):
                return {
                    "classification": prediction.square(),
                    "regression": 2 * prediction.square(),
                    "centerness": 3 * prediction.square(),
                }

        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=.01, MOMENTUM=0.,
                            WEIGHT_DECAY=0., LR_SCHEDULER=None, TRAIN_LOG_INTERVAL=2):
            trainer = Trainer(ScalarModel(), [batch, batch], device="cpu",
                              criterion=BranchLoss(), assigner=empty_assignment)
            summary = trainer.train_one_epoch()

        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("epoch=1 | iter=1 | batch=1 | lr=0.01", lines[0])
        self.assertIn("loss(batch): classification=1.0000 | regression=2.0000", lines[0])
        self.assertIn("centerness=3.0000 | total=6.0000", lines[0])
        self.assertIn("iter=2 | batch=2", lines[1])
        self.assertIn("classification=0.7744 | regression=1.5488", lines[1])
        self.assertIn("centerness=2.3232 | total=4.6464", lines[1])
        self.assertIn("batches=2 | lr=0.01 | loss(epoch mean)", lines[2])
        self.assertIn("classification=0.8872 | regression=1.7744", lines[2])
        self.assertIn("centerness=2.6616 | total=5.3232", lines[2])
        self.assertAlmostEqual(summary["total"], 5.3232, places=5)
        self.assertAlmostEqual(trainer.model.weight.item(), .7744, places=5)

    def test_log_interval_uses_global_steps_and_lr_follows_scheduler(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=.1, MOMENTUM=0.,
                            WEIGHT_DECAY=0., LR_SCHEDULER="step", LR_STEP_SIZE=1,
                            LR_GAMMA=.5, TRAIN_LOG_INTERVAL=2):
            trainer = Trainer(ScalarModel(), [batch] * 3, device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            trainer.train(num_epochs=2)

        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 6)
        for line, step in zip(lines, (1, 2, 3, 4, 6, 6)):
            self.assertIn(f"iter={step} |", line)
        self.assertTrue(all("lr=0.1 |" in line for line in lines[:3]))
        self.assertTrue(all("lr=0.05 |" in line for line in lines[3:]))
        self.assertIn("loss(epoch mean)", lines[2])
        self.assertIn("loss(epoch mean)", lines[5])
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], .025)

    def test_zero_log_interval_is_silent_without_disabling_training(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=.1, MOMENTUM=0.,
                            WEIGHT_DECAY=0., LR_SCHEDULER=None, TRAIN_LOG_INTERVAL=0):
            trainer = Trainer(ScalarModel(), [batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            summary = trainer.train_one_epoch()
        self.assertEqual(self.output.getvalue(), "")
        self.assertAlmostEqual(summary["total"], 1.)
        self.assertAlmostEqual(trainer.model.weight.item(), .8)
        self.assertEqual(trainer.global_step, 1)

    def test_invalid_log_interval_is_rejected_before_training(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        for interval in (-1, 1.5, True):
            with self.subTest(interval=interval), patch.multiple(
                config, OPTIMIZER="sgd", LR_SCHEDULER=None, TRAIN_LOG_INTERVAL=interval,
            ):
                trainer = Trainer(ScalarModel(), [batch], device="cpu",
                                  criterion=ScalarLoss(), assigner=empty_assignment)
                with self.assertRaisesRegex(ValueError, "TRAIN_LOG_INTERVAL"):
                    trainer.train_one_epoch()
                self.assertEqual(trainer.global_step, 0)
                self.assertEqual(trainer.epoch, 0)


if __name__ == "__main__":
    unittest.main()
