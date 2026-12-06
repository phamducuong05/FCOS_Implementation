import math
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from data.dataloader import collate_fn
from models.fcos import FCOS
from checkpoint import load_weights
from trainer import Trainer, build_optimizer, build_scheduler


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
        settings = patch.multiple(config, CHECKPOINT_DIR=None, TRAIN_LOG_INTERVAL=0,
                                  CHECKPOINT_INTERVAL=1000, VALIDATION_INTERVAL=5000,
                                  GRAD_ACCUM_STEPS=1, LR_WARMUP_ITERATIONS=0)
        settings.start()
        self.addCleanup(settings.stop)

    def make_scalar_trainer(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        return Trainer(ScalarModel(), [batch], device="cpu",
                       criterion=ScalarLoss(), assigner=empty_assignment)

    def temporary_output(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_real_fcos_training_updates_model_and_returns_plain_loss_values(self):
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.001, LR_SCHEDULER=None):
            model = FCOS().eval()
            before = model.head.cls_logits.bias.detach().clone()
            trainer = Trainer(model, make_loader(), device="cpu")
            summary = trainer.train(max_iterations=1)

        self.assertEqual(trainer.global_step, 1)
        self.assertIsNone(trainer.scheduler)
        self.assertTrue(model.training)
        self.assertFalse(torch.equal(before, model.head.cls_logits.bias.detach()))
        self.assertEqual(set(summary), {"classification", "regression", "centerness", "total"})
        for value in summary.values():
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
        self.assertAlmostEqual(summary["total"], sum(
            summary[name] for name in ("classification", "regression", "centerness")
        ), places=5)

    def test_gradients_are_reset_between_batches(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER=None):
            trainer = Trainer(ScalarModel(), [batch, batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            summary = trainer.train(max_iterations=2)

        # For L=w^2 and lr=.1: 1 -> .8 -> .64. Without zero_grad: 1 -> .8 -> .44.
        self.assertAlmostEqual(trainer.model.weight.item(), 0.64, places=6)
        self.assertAlmostEqual(summary["classification"], (1.0 + 0.64) / 2, places=6)
        self.assertEqual(trainer.global_step, 2)

    def test_scheduler_runs_after_each_update_and_optimizer_state_is_retained(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER="step", LR_STEP_SIZE=1, LR_GAMMA=0.5):
            trainer = Trainer(ScalarModel(), [batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            optimizer = trainer.optimizer
            trainer.train(max_iterations=2)

        # Iteration 1 uses lr=.1, iteration 2 uses lr=.05: 1 -> .8 -> .72.
        self.assertAlmostEqual(trainer.model.weight.item(), 0.72, places=6)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.025)
        self.assertIs(trainer.optimizer, optimizer)
        self.assertEqual(trainer.scheduler.last_epoch, 2)
        self.assertEqual(trainer.global_step, 2)

    def test_no_gt_batch_still_updates_background_classification(self):
        with patch.multiple(config, OPTIMIZER="sgd", LR_SCHEDULER=None):
            trainer = Trainer(FCOS(), make_loader(empty_targets=True), device="cpu")
            summary = trainer.train(max_iterations=1)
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

    def test_empty_loader_and_invalid_iteration_target_are_rejected(self):
        with patch.multiple(config, OPTIMIZER="sgd", LR_SCHEDULER=None):
            trainer = Trainer(ScalarModel(), [], device="cpu")
        with self.assertRaisesRegex(ValueError, "no batches"):
            trainer.train(max_iterations=1)
        for value in (0, -1, 1.5, True):
            with self.subTest(max_iterations=value), self.assertRaises(ValueError):
                trainer.train(max_iterations=value)

    def test_logs_show_branch_batch_losses_and_separate_run_mean(self):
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
            summary = trainer.train(max_iterations=2)

        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("iter=1 | lr=0.01", lines[0])
        self.assertIn("loss(batch): classification=1.0000 | regression=2.0000", lines[0])
        self.assertIn("centerness=3.0000 | total=6.0000", lines[0])
        self.assertIn("iter=2 |", lines[1])
        self.assertIn("classification=0.7744 | regression=1.5488", lines[1])
        self.assertIn("centerness=2.3232 | total=4.6464", lines[1])
        self.assertIn("updates_this_run=2 | lr(next)=0.01 | loss(run mean)", lines[2])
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
            trainer.train(max_iterations=6)

        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 5)
        for line, step in zip(lines, (1, 2, 4, 6, 6)):
            self.assertIn(f"iter={step} |", line)
        for line, learning_rate in zip(lines[:4], (.1, .05, .0125, .003125)):
            self.assertIn(f"lr={learning_rate:.6g} |", line)
        self.assertIn("loss(run mean)", lines[4])
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], .0015625)

    def test_zero_log_interval_is_silent_without_disabling_training(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=.1, MOMENTUM=0.,
                            WEIGHT_DECAY=0., LR_SCHEDULER=None, TRAIN_LOG_INTERVAL=0):
            trainer = Trainer(ScalarModel(), [batch], device="cpu",
                              criterion=ScalarLoss(), assigner=empty_assignment)
            summary = trainer.train(max_iterations=1)
        self.assertEqual(self.output.getvalue(), "")
        self.assertAlmostEqual(summary["total"], 1.)
        self.assertAlmostEqual(trainer.model.weight.item(), .8)
        self.assertEqual(trainer.global_step, 1)

    def test_invalid_intervals_are_rejected_before_training(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        for name in ("TRAIN_LOG_INTERVAL", "CHECKPOINT_INTERVAL", "VALIDATION_INTERVAL"):
            for interval in (-1, 1.5, True):
                with self.subTest(name=name, interval=interval), patch.object(config, name, interval):
                    trainer = Trainer(ScalarModel(), [batch], device="cpu",
                                      criterion=ScalarLoss(), assigner=empty_assignment)
                    with self.assertRaisesRegex(ValueError, name):
                        trainer.train(max_iterations=1)
                    self.assertEqual(trainer.global_step, 0)

    def test_validation_selects_best_and_final_uses_last_model(self):
        directory = self.temporary_output()
        snapshots = {}
        validation_steps = []

        def validation(model, loader, metrics, **kwargs):
            step = kwargs["global_step"]
            validation_steps.append(step)
            snapshots[step] = model.weight.detach().clone()
            return {"map": {2: .2, 4: .4, 5: .3}[step]}

        with patch.multiple(config, CHECKPOINT_DIR=directory, CHECKPOINT_INTERVAL=1,
                            VALIDATION_INTERVAL=2, LR_SCHEDULER=None), \
                patch("trainer.evaluate", side_effect=validation):
            trainer = self.make_scalar_trainer()
            trainer.train(max_iterations=5, val_loader=[], metrics=object())

        self.assertEqual(validation_steps, [2, 4, 5])
        self.assertEqual(trainer.best_map, .4)
        self.assertEqual([row["global_step"] for row in trainer.validation_history], [2, 4, 5])
        best = ScalarModel()
        final = ScalarModel()
        load_weights(best, directory / "best_weights.pth")
        load_weights(final, directory / "final_weights.pth")
        torch.testing.assert_close(best.weight, snapshots[4], rtol=0, atol=0)
        torch.testing.assert_close(final.weight, snapshots[5], rtol=0, atol=0)
        checkpoint = torch.load(directory / "last_checkpoint.pth", weights_only=True)
        self.assertEqual(checkpoint["progress"],
                         {"global_step": 5, "best_map": .4, "validation_pending": False})

    def test_periodic_checkpoint_exists_even_if_training_fails_before_validation(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, CHECKPOINT_INTERVAL=2,
                            VALIDATION_INTERVAL=10, LR_SCHEDULER=None):
            trainer = self.make_scalar_trainer()
            real_step = trainer.train_one_step

            def step():
                if trainer.global_step == 3:
                    raise RuntimeError("test training failure")
                return real_step()

            with patch.object(trainer, "train_one_step", side_effect=step), \
                    self.assertRaisesRegex(RuntimeError, "training failure"):
                trainer.train(max_iterations=10)
        checkpoint = torch.load(directory / "last_checkpoint.pth", weights_only=True)
        self.assertEqual(checkpoint["progress"]["global_step"], 2)
        self.assertFalse(checkpoint["progress"]["validation_pending"])
        self.assertFalse((directory / "final_weights.pth").exists())

    def test_resume_uses_absolute_target_and_preserves_optimizer_and_scheduler(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, OPTIMIZER="sgd", LEARNING_RATE=.1,
                            MOMENTUM=.9, WEIGHT_DECAY=0., LR_SCHEDULER="step", LR_STEP_SIZE=2,
                            LR_GAMMA=.5):
            trainer = self.make_scalar_trainer()
            trainer.train(max_iterations=2)
            saved = directory / "at_step_2.pth"
            saved.write_bytes((directory / "last_checkpoint.pth").read_bytes())
            trainer.train(max_iterations=5)
            expected = trainer.model.weight.detach().clone()
            expected_lr = trainer.optimizer.param_groups[0]["lr"]

            resumed = self.make_scalar_trainer()
            progress = resumed.resume(saved)
            self.assertEqual(progress["global_step"], 2)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], .05)
            resumed.train(max_iterations=5)
            self.assertEqual(resumed.global_step, 5)
            self.assertEqual(resumed.scheduler.last_epoch, 5)
            self.assertEqual(resumed.optimizer.param_groups[0]["lr"], expected_lr)
            torch.testing.assert_close(resumed.model.weight, expected, rtol=0, atol=0)
            self.assertEqual(resumed.train(max_iterations=5), {})
            with self.assertRaisesRegex(ValueError, "global_step"):
                resumed.train(max_iterations=4)

    def test_failure_during_validation_is_retried_before_next_update_on_resume(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, VALIDATION_INTERVAL=2, CHECKPOINT_INTERVAL=1000), \
                patch("trainer.evaluate", side_effect=RuntimeError("test validation failure")):
            trainer = self.make_scalar_trainer()
            with self.assertRaisesRegex(RuntimeError, "validation failure"):
                trainer.train(max_iterations=3, val_loader=[], metrics=object())
        checkpoint = torch.load(directory / "last_checkpoint.pth", weights_only=True)
        self.assertEqual(checkpoint["progress"]["global_step"], 2)
        self.assertTrue(checkpoint["progress"]["validation_pending"])
        self.assertFalse((directory / "final_weights.pth").exists())
        with patch.multiple(config, CHECKPOINT_DIR=directory, VALIDATION_INTERVAL=2):
            resumed = self.make_scalar_trainer()
            resumed.resume(directory / "last_checkpoint.pth")
            with self.assertRaisesRegex(ValueError, "pending validation"):
                resumed.train(max_iterations=3)
            steps = []

            def validation(model, loader, metrics, **kwargs):
                steps.append((kwargs["global_step"], resumed.global_step))
                return {"map": .3}

            with patch("trainer.evaluate", side_effect=validation):
                resumed.train(max_iterations=3, val_loader=[], metrics=object())
        self.assertEqual(steps, [(2, 2), (3, 3)])
        self.assertFalse(resumed.validation_pending)
        self.assertEqual(resumed.global_step, 3)

    def test_ties_undefined_and_invalid_scores_do_not_overwrite_best(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, VALIDATION_INTERVAL=1), \
                patch("trainer.evaluate", side_effect=[{"map": score} for score in (.4, .4, -1., float("nan"))]):
            trainer = self.make_scalar_trainer()
            trainer.train(max_iterations=1, val_loader=[], metrics=object())
            original = (directory / "best_weights.pth").read_bytes()
            trainer.train(max_iterations=4, val_loader=[], metrics=object())
        self.assertEqual(trainer.best_map, .4)
        self.assertEqual((directory / "best_weights.pth").read_bytes(), original)

    def test_resumed_best_score_is_used_and_final_validation_is_not_duplicated(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, VALIDATION_INTERVAL=2), \
                patch("trainer.evaluate", side_effect=[{"map": .6}, {"map": .5}]) as validation:
            trainer = self.make_scalar_trainer()
            trainer.train(max_iterations=2, val_loader=[], metrics=object())
            best = (directory / "best_weights.pth").read_bytes()
            resumed = self.make_scalar_trainer()
            resumed.resume(directory / "last_checkpoint.pth")
            resumed.train(max_iterations=4, val_loader=[], metrics=object())
        self.assertEqual(validation.call_count, 2)
        self.assertEqual(resumed.best_map, .6)
        self.assertEqual((directory / "best_weights.pth").read_bytes(), best)

    def test_validation_requires_both_loader_and_metrics(self):
        trainer = self.make_scalar_trainer()
        for arguments in ({"val_loader": []}, {"metrics": object()}):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "supply both"):
                trainer.train(max_iterations=1, **arguments)
        self.assertEqual(trainer.global_step, 0)

    def test_cosine_scheduler_without_warmup_uses_max_iterations(self):
        with patch.multiple(config, LR_SCHEDULER="cosine", LR_COSINE_T_MAX=None,
                            LR_ETA_MIN=0.0, LR_WARMUP_ITERATIONS=0):
            trainer = self.make_scalar_trainer()
        self.assertIsInstance(trainer.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertEqual(trainer.scheduler.T_max, config.MAX_ITERATIONS)
        self.assertEqual(trainer.scheduler.eta_min, 0.0)

    def test_cosine_scheduler_decays_lr_smoothly_and_supports_resume(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, CHECKPOINT_INTERVAL=2,
                            OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.9,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER="cosine",
                            LR_COSINE_T_MAX=4, LR_ETA_MIN=0.02, LR_WARMUP_ITERATIONS=0):
            trainer = self.make_scalar_trainer()
            self.assertIsInstance(trainer.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
            trainer.train(max_iterations=2)
            # At step 2 of T_max=4, cos(pi * 2 / 4) == 0 -> midpoint (0.1 + 0.02) / 2 = 0.06.
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.06, places=6)
            saved = directory / "cosine_step_2.pth"
            saved.write_bytes((directory / "last_checkpoint.pth").read_bytes())

            trainer.train(max_iterations=4)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.02, places=6)
            expected_weight = trainer.model.weight.detach().clone()

            resumed = self.make_scalar_trainer()
            resumed.resume(saved)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], 0.06, places=6)
            resumed.train(max_iterations=4)
            self.assertEqual(resumed.scheduler.last_epoch, 4)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], 0.02, places=6)
            torch.testing.assert_close(resumed.model.weight, expected_weight, rtol=0, atol=0)

    def test_warmup_with_cosine_and_step_schedulers_and_resume(self):
        directory = self.temporary_output()
        with patch.multiple(config, CHECKPOINT_DIR=directory, CHECKPOINT_INTERVAL=1,
                            OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.9,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER="cosine",
                            LR_COSINE_T_MAX=8, LR_ETA_MIN=0.0,
                            LR_WARMUP_ITERATIONS=4, LR_WARMUP_FACTOR=0.1):
            trainer = self.make_scalar_trainer()
            self.assertIsInstance(trainer.scheduler, torch.optim.lr_scheduler.SequentialLR)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.01, places=6)
            trainer.train(max_iterations=2)
            # Linear ramp from 0.01 to 0.1 over 4 steps -> step 2 is midpoint 0.055.
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.055, places=6)
            mid_warmup = directory / "mid_warmup.pth"
            mid_warmup.write_bytes((directory / "last_checkpoint.pth").read_bytes())

            trainer.train(max_iterations=4)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.1, places=6)
            trainer.train(max_iterations=6)
            # Step 6 is midpoint of the 4-step cosine decay (4..8) -> 0.05.
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.05, places=6)
            trainer.train(max_iterations=8)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.0, places=6)
            expected_weight = trainer.model.weight.detach().clone()

            resumed = self.make_scalar_trainer()
            resumed.resume(mid_warmup)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], 0.055, places=6)
            resumed.train(max_iterations=8)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], 0.0, places=6)
            torch.testing.assert_close(resumed.model.weight, expected_weight, rtol=0, atol=0)

        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.1, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER="step", LR_STEP_SIZE=2,
                            LR_GAMMA=0.5, LR_WARMUP_ITERATIONS=2, LR_WARMUP_FACTOR=0.1):
            step_trainer = self.make_scalar_trainer()
            self.assertAlmostEqual(step_trainer.optimizer.param_groups[0]["lr"], 0.01, places=6)
            step_trainer.train(max_iterations=2)
            self.assertAlmostEqual(step_trainer.optimizer.param_groups[0]["lr"], 0.1, places=6)
            step_trainer.train(max_iterations=4)
            self.assertAlmostEqual(step_trainer.optimizer.param_groups[0]["lr"], 0.05, places=6)

    def test_gradient_accumulation_matches_larger_batch_update(self):
        class ScaledInputModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(2.0))

            def forward(self, images):
                # Mean over batch samples so batch-4 loss equals average of 4 batch-1 losses.
                return (self.weight * images[:, 0, 0, 0]).square().mean(), {}

        class IdentityLoss(nn.Module):
            def forward(self, prediction, assigned):
                return {"classification": prediction, "regression": prediction * 0, "centerness": prediction * 0}

        values = [1.0, 2.0, 3.0, 4.0]
        micro_batches = [([torch.full((3, 4, 4), value)], [{}]) for value in values]
        full_batch = [([torch.full((3, 4, 4), value) for value in values], [{} for _ in values])]

        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.01, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER=None, GRAD_ACCUM_STEPS=4):
            accum_trainer = Trainer(ScaledInputModel(), micro_batches, device="cpu",
                                    criterion=IdentityLoss(), assigner=empty_assignment)
            accum_summary = accum_trainer.train(max_iterations=1)

        with patch.multiple(config, OPTIMIZER="sgd", LEARNING_RATE=0.01, MOMENTUM=0.0,
                            WEIGHT_DECAY=0.0, LR_SCHEDULER=None, GRAD_ACCUM_STEPS=1):
            full_trainer = Trainer(ScaledInputModel(), full_batch, device="cpu",
                                   criterion=IdentityLoss(), assigner=empty_assignment)
            full_summary = full_trainer.train(max_iterations=1)

        torch.testing.assert_close(accum_trainer.model.weight, full_trainer.model.weight, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(accum_summary["total"], full_summary["total"], places=6)
        self.assertEqual(accum_trainer.global_step, 1)

    def test_invalid_scheduler_and_accum_configs_are_rejected(self):
        optimizer = torch.optim.SGD(ScalarModel().parameters(), lr=0.01)
        cases = (
            {"LR_SCHEDULER": "unknown"},
            {"LR_SCHEDULER": 123},
            {"LR_SCHEDULER": "step", "LR_STEP_SIZE": True},
            {"LR_SCHEDULER": "cosine", "LR_COSINE_T_MAX": 0},
            {"LR_SCHEDULER": "cosine", "LR_COSINE_T_MAX": True},
            {"LR_SCHEDULER": "cosine", "LR_COSINE_T_MAX": None, "MAX_ITERATIONS": 0},
            {"LR_SCHEDULER": "cosine", "LR_ETA_MIN": -1e-4},
            {"LR_SCHEDULER": "cosine", "LR_ETA_MIN": float("nan")},
            {"LR_SCHEDULER": "cosine", "LR_ETA_MIN": 0.02},
            {"LR_SCHEDULER": "cosine", "LR_WARMUP_ITERATIONS": -1},
            {"LR_SCHEDULER": "cosine", "LR_WARMUP_ITERATIONS": True},
            {"LR_SCHEDULER": "cosine", "LR_WARMUP_ITERATIONS": 10, "LR_WARMUP_FACTOR": 0.0},
            {"LR_SCHEDULER": "cosine", "LR_WARMUP_ITERATIONS": 10, "LR_WARMUP_FACTOR": 1.5},
            {"LR_SCHEDULER": "cosine", "LR_WARMUP_ITERATIONS": 10, "LR_COSINE_T_MAX": 10},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides), patch.multiple(config, **overrides):
                with self.assertRaises(ValueError):
                    build_scheduler(optimizer)

        for bad_accum in (0, -2, 1.5, True):
            with self.subTest(GRAD_ACCUM_STEPS=bad_accum), patch.object(config, "GRAD_ACCUM_STEPS", bad_accum):
                with self.assertRaisesRegex(ValueError, "GRAD_ACCUM_STEPS"):
                    self.make_scalar_trainer()


class ConfigDefaultTests(unittest.TestCase):
    def test_repository_training_defaults(self):
        self.assertEqual(config.VAL_RESIZE_SIZE, 800)
        self.assertEqual(config.VAL_RESIZE_MAX_SIZE, 1333)
        self.assertEqual(config.GRAD_ACCUM_STEPS, 4)
        self.assertTrue(config.FREEZE_BACKBONE_BN)
        self.assertEqual(config.FREEZE_BACKBONE_STAGES, 2)
        self.assertEqual(config.CENTER_SAMPLING_RADIUS, 1.5)
        self.assertEqual(config.LR_SCHEDULER, "cosine")
        self.assertEqual(config.LR_WARMUP_ITERATIONS, 500)
        self.assertEqual(config.LR_WARMUP_FACTOR, 0.1)

        trainer = Trainer(ScalarModel(), [([torch.zeros(3, 4, 4)], [{}])], device="cpu",
                          criterion=ScalarLoss())
        self.assertEqual(trainer.grad_accum_steps, 4)
        self.assertEqual(trainer.assigner.center_sampling_radius, 1.5)
        self.assertIsInstance(trainer.scheduler, torch.optim.lr_scheduler.SequentialLR)
        self.assertAlmostEqual(
            trainer.optimizer.param_groups[0]["lr"],
            config.LEARNING_RATE * config.LR_WARMUP_FACTOR,
            places=8,
        )


if __name__ == "__main__":
    unittest.main()
