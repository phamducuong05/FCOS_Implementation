import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import config
from trainer import Trainer


class TimingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))

    def forward(self, images):
        return self.weight, {}


class TimingLoss(nn.Module):
    def forward(self, prediction, assigned):
        return {"classification": prediction.square(),
                "regression": prediction * 0, "centerness": prediction * 0}


def no_assignment(features, targets, image_sizes):
    return {}


def clock_values(durations):
    # Large gaps stand for work outside the measured training steps.
    return [value for index, duration in enumerate(durations)
            for value in (index * 100., index * 100. + duration)]


class TrainingTimingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.report_path = self.directory / "reports" / "training_timing.json"
        settings = patch.multiple(
            config, TRAIN_TIMING_FILE=self.report_path, CHECKPOINT_DIR=None,
            CHECKPOINT_INTERVAL=0, VALIDATION_INTERVAL=0, TRAIN_LOG_INTERVAL=0,
            LR_SCHEDULER=None, OPTIMIZER="sgd", LEARNING_RATE=.001, GRAD_ACCUM_STEPS=1,
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def make_trainer(self):
        batch = ([torch.zeros(3, 4, 4)], [{}])
        return Trainer(TimingModel(), [batch], device="cpu",
                       criterion=TimingLoss(), assigner=no_assignment)

    def test_report_is_written_and_printed_once_immediately_after_global_step_50(self):
        trainer = self.make_trainer()
        with patch("trainer.perf_counter", side_effect=clock_values([1., 3.] * 25)):
            trainer.train(max_iterations=49)
            self.assertFalse(self.report_path.exists())
            self.assertEqual(self.output.getvalue(), "")
            # A 51st timing would exhaust the fake clock and fail this test.
            trainer.train(max_iterations=51)
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["global_step_start"], 1)
        self.assertEqual(report["global_step_end"], 50)
        self.assertEqual(report["iterations"], 50)
        self.assertEqual(report["total_seconds"], 100.)
        self.assertEqual(report["mean_seconds_per_iteration"], 2.)
        self.assertEqual(report["min_seconds_per_iteration"], 1.)
        self.assertEqual(report["max_seconds_per_iteration"], 3.)
        self.assertEqual(report["devices"], ["CPU"])
        text = self.output.getvalue()
        self.assertEqual(text.count("Training timing @ iter 50"), 1)
        self.assertIn("Average / iteration", text)
        self.assertIn("2.0000 s", text)
        self.assertIn(str(self.report_path), text)
        self.assertIn(json.dumps(report, indent=2), text)

    def test_report_is_available_before_validation_at_step_50(self):
        trainer = self.make_trainer()
        reports_seen_during_validation = []

        def validate(*args, **kwargs):
            reports_seen_during_validation.append(self.report_path.exists())
            return {"map": .2}

        with patch("trainer.perf_counter", side_effect=clock_values([2.] * 50)), \
                patch.object(config, "VALIDATION_INTERVAL", 25), \
                patch("trainer.evaluate", side_effect=validate):
            trainer.train(max_iterations=50, val_loader=[], metrics=object())
        self.assertEqual(reports_seen_during_validation, [False, True])
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["mean_seconds_per_iteration"], 2.)

    def test_timing_is_not_saved_in_checkpoint_or_restored_on_resume(self):
        with patch.object(config, "CHECKPOINT_DIR", self.directory / "checkpoints"):
            trainer = self.make_trainer()
            with patch("trainer.perf_counter", side_effect=clock_values([1.] * 20)):
                trainer.train(max_iterations=20)
            saved = self.directory / "checkpoints" / "last_checkpoint.pth"
            payload = torch.load(saved, weights_only=True)
            self.assertNotIn("timing_state", payload)
            resumed = self.make_trainer()
            resumed.resume(saved)
            # Global steps 1..20 are unavailable, so do not report a 30-step
            # partial measurement as the average of global steps 1..50.
            with patch("trainer.perf_counter", side_effect=AssertionError("partial timing")):
                resumed.train(max_iterations=50)
        self.assertFalse(self.report_path.exists())

    def test_resume_after_step_50_does_not_repeat_the_report(self):
        with patch.object(config, "CHECKPOINT_DIR", self.directory / "checkpoints"):
            trainer = self.make_trainer()
            with patch("trainer.perf_counter", side_effect=clock_values([1.] * 50)):
                trainer.train(max_iterations=50)
            original_report = self.report_path.read_bytes()
            self.output.truncate(0)
            self.output.seek(0)
            resumed = self.make_trainer()
            resumed.resume(self.directory / "checkpoints" / "last_checkpoint.pth")
            with patch("trainer.perf_counter", side_effect=AssertionError("timing repeated")):
                resumed.train(max_iterations=100)
        self.assertEqual(self.report_path.read_bytes(), original_report)
        self.assertNotIn("Training timing", self.output.getvalue())
        self.assertIn("Saved final weights | iter=100", self.output.getvalue())

    def test_resuming_same_trainer_discards_its_in_memory_timings(self):
        with patch.object(config, "CHECKPOINT_DIR", self.directory / "checkpoints"):
            trainer = self.make_trainer()
            trainer.train(max_iterations=20)
            saved = self.directory / "checkpoints" / "last_checkpoint.pth"
            trainer.resume(saved)
            trainer.train(max_iterations=50)
        self.assertFalse(self.report_path.exists())

    def test_timing_can_be_disabled_without_disabling_training(self):
        trainer = self.make_trainer()
        with patch.object(config, "TRAIN_TIMING_FILE", None), \
                patch("trainer.perf_counter", side_effect=AssertionError("timing enabled")):
            trainer.train(max_iterations=50)
        self.assertEqual(trainer.global_step, 50)
        self.assertFalse(self.report_path.exists())
        self.assertEqual(self.output.getvalue(), "")

    def test_cuda_is_synchronized_before_start_and_before_stop(self):
        trainer = self.make_trainer()
        trainer.device = torch.device("cuda:0")
        events = []

        def update():
            events.append("update")
            trainer.global_step += 1
            return dict.fromkeys(("classification", "regression", "centerness", "total"), 0.)

        def clock():
            events.append("clock")
            return float(len(events))

        # CUDA hardware is absent here; fake only the hardware-facing calls.
        with patch.object(trainer, "train_one_step", side_effect=update), \
                patch("trainer.perf_counter", side_effect=clock), \
                patch("trainer.torch.cuda.synchronize", side_effect=lambda device: events.append("sync")), \
                patch("trainer.torch.cuda.get_device_name", return_value="Test GPU"):
            trainer.train(max_iterations=50)
        self.assertEqual(events, ["sync", "clock", "update", "sync", "clock"] * 50)
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["devices"], ["cuda:0 (Test GPU)"])


if __name__ == "__main__":
    unittest.main()
