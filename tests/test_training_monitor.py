import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch

import config
from trainer import Trainer
from training_monitor import EarlyStopping, TrainingHistory, plot_loss_history
from test_trainer import ScalarLoss, ScalarModel, empty_assignment


class TrainingMonitorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = patch.multiple(
            config, CHECKPOINT_DIR=self.root / "checkpoints", TRAIN_HISTORY_FILE=self.root / "history.jsonl",
            TRAIN_TIMING_FILE=None, TRAIN_LOG_INTERVAL=2, VALIDATION_INTERVAL=1,
            CHECKPOINT_INTERVAL=2, LR_SCHEDULER=None, EARLY_STOPPING_PATIENCE=2,
            EARLY_STOPPING_MIN_DELTA=.001, GRAD_ACCUM_STEPS=1,
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.output = StringIO()
        capture = redirect_stdout(self.output)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def make_trainer(self):
        return Trainer(ScalarModel(), [([torch.zeros(3, 4, 4)], [{}])], device="cpu",
                       criterion=ScalarLoss(), assigner=empty_assignment)

    def test_stops_at_patience_and_preserves_true_best_weights(self):
        snapshots = {}

        def validation(model, *args, global_step, **kwargs):
            snapshots[global_step] = model.weight.detach().clone()
            return {"map": {1: .2, 2: .2005, 3: .19}[global_step]}

        trainer = self.make_trainer()
        with patch("trainer.evaluate", side_effect=validation) as evaluate:
            trainer.train(10, val_loader=[], metrics=object())
        self.assertEqual(evaluate.call_count, 3)
        self.assertEqual(trainer.global_step, 3)
        self.assertEqual(trainer.stop_reason, "early_stopping")
        self.assertEqual(trainer.best_map, .2005)
        directory = self.root / "checkpoints"
        best = torch.load(directory / "best_weights.pth", weights_only=True)
        final = torch.load(directory / "final_weights.pth", weights_only=True)
        torch.testing.assert_close(best["weight"], snapshots[2])
        torch.testing.assert_close(final["weight"], snapshots[3])
        checkpoint = torch.load(directory / "last_checkpoint.pth", weights_only=True)
        self.assertEqual(checkpoint["early_stopping_state_dict"]["bad_validations"], 2)
        self.assertFalse(checkpoint["progress"]["validation_pending"])
        self.assertIn("Saved best weights | iter=2 | mAP=0.2005", self.output.getvalue())
        self.assertIn("Saved checkpoint | iter=3", self.output.getvalue())
        self.assertIn("Saved final weights | iter=3 | reason=early_stopping", self.output.getvalue())

    def test_resume_restores_patience_and_history_without_future_or_duplicate_steps(self):
        trainer = self.make_trainer()
        with patch("trainer.evaluate", side_effect=[{"map": .3}, {"map": .29}]):
            trainer.train(2, val_loader=[], metrics=object())
        history_path = self.root / "history.jsonl"
        with history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"event": "train", "global_step": 99}) + "\n")
            file.write('{"event":')
        resumed = self.make_trainer()
        resumed.resume(self.root / "checkpoints" / "last_checkpoint.pth")
        self.assertEqual(resumed.early_stopping.bad_validations, 1)
        with patch("trainer.evaluate", return_value={"map": .28}):
            resumed.train(8, val_loader=[], metrics=object())
        self.assertEqual(resumed.global_step, 3)
        rows = [json.loads(line) for line in history_path.read_text().splitlines()]
        self.assertEqual([row["global_step"] for row in rows if row["event"] == "train"], [1, 2, 3])
        self.assertEqual([row["global_step"] for row in rows if row["event"] == "validation"], [1, 2, 3])
        self.assertIn("learning_rates", rows[0])
        self.assertEqual(set(rows[0]["losses"]), {"classification", "regression", "centerness", "total"})
        # A resumed checkpoint that already stopped performs no further updates.
        again = self.make_trainer()
        again.resume(self.root / "checkpoints" / "last_checkpoint.pth")
        self.assertEqual(again.train(8), {})
        self.assertEqual(again.global_step, 3)

    def test_pending_validation_is_retried_and_recorded_once(self):
        trainer = self.make_trainer()
        with patch("trainer.evaluate", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                trainer.train(3, val_loader=[], metrics=object())
        # Simulate a history append just before a crash during validation completion.
        trainer.history.append("validation", 1, metrics={"map": .9})
        resumed = self.make_trainer()
        resumed.resume(self.root / "checkpoints" / "last_checkpoint.pth")
        with patch("trainer.evaluate", return_value={"map": .2}):
            resumed.train(1, val_loader=[], metrics=object())
        rows = [row for row in resumed.history.records if row["event"] == "validation"]
        self.assertEqual(rows, [{"event": "validation", "global_step": 1, "metrics": {"map": .2}}])
        self.assertEqual(resumed.early_stopping.bad_validations, 0)

    def test_old_checkpoints_work_and_disabling_early_stopping_allows_more_training(self):
        trainer = self.make_trainer()
        with patch("trainer.evaluate", return_value={"map": .2}):
            trainer.train(5, val_loader=[], metrics=object())
        self.assertEqual(trainer.global_step, 3)
        with patch.object(config, "EARLY_STOPPING_PATIENCE", 0):
            resumed = self.make_trainer()
            resumed.resume(self.root / "checkpoints" / "last_checkpoint.pth")
            resumed.train(4)
            self.assertEqual(resumed.global_step, 4)
        path = self.root / "checkpoints" / "last_checkpoint.pth"
        checkpoint = torch.load(path, weights_only=True)
        checkpoint.pop("early_stopping_state_dict")
        torch.save(checkpoint, path)
        old = self.make_trainer()
        old.resume(path)
        self.assertEqual(old.early_stopping.bad_validations, 0)

    def test_history_plot_preserves_raw_losses_and_exports_image(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        trainer = self.make_trainer()
        trainer.train(5)
        rows = trainer.history.records
        self.assertEqual([row["global_step"] for row in rows], [1, 2, 4, 5])
        output = self.root / "loss.png"
        figure = plot_loss_history(self.root / "history.jsonl", output, smoothing_window=2)
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(figure.axes), 4)
        self.assertTrue(output.is_file())
        values = [row["losses"]["classification"] for row in rows]
        self.assertEqual(list(figure.axes[0].lines[0].get_ydata()), values)
        self.assertEqual(list(figure.axes[0].lines[1].get_ydata()),
                         [values[0]] + [(a + b) / 2 for a, b in zip(values, values[1:])])

    def test_early_stopping_counts_valid_checks_and_cumulative_significant_improvement(self):
        stopping = EarlyStopping(2, .001)
        for score in (.2, .2006):
            stopping.update(score)
        self.assertEqual(stopping.bad_validations, 1)
        stopping.update(.2012)
        self.assertEqual(stopping.bad_validations, 0)
        for score in (-1, float("nan"), float("inf")):
            stopping.update(score)
        self.assertEqual(stopping.bad_validations, 0)
        stopping.update(.2012)
        stopping.update(.20)
        self.assertTrue(stopping.should_stop)
        disabled = EarlyStopping(0)
        for _ in range(20):
            disabled.update(.2)
        self.assertFalse(disabled.should_stop)


if __name__ == "__main__":
    unittest.main()
