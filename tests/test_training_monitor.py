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
from training_monitor import plot_loss_history
from test_trainer import ScalarLoss, ScalarModel, empty_assignment


class TrainingMonitorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = patch.multiple(
            config, CHECKPOINT_DIR=self.root / "checkpoints", TRAIN_HISTORY_FILE=self.root / "history.jsonl",
            TRAIN_TIMING_FILE=None, TRAIN_LOG_INTERVAL=2, VALIDATION_INTERVAL=1,
            CHECKPOINT_INTERVAL=2, LR_SCHEDULER=None,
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


if __name__ == "__main__":
    unittest.main()
