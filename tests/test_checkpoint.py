import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from checkpoint import load_checkpoint, load_weights, save_checkpoint, save_weights


def train_steps(model, optimizer, scheduler=None):
    """Use fixed data to test optimizer/scheduler continuation without RNG state."""
    model.train()
    for _ in range(3):
        images = torch.tensor([[1., 2.], [3., 4.], [.5, 1.], [2., 1.]])
        target = torch.full((4, 1), .5)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(images) - target).square().mean()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "checkpoints" / "last_checkpoint.pth"

    def test_weights_round_trip_includes_bn_buffers_and_preserves_mode(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        model(torch.randn(4, 2))
        model.eval()
        images = torch.randn(3, 2)
        expected = model(images).detach()
        path = save_weights(model, self.path)
        self.assertEqual(path, self.path)
        # A plain state_dict is directly compatible with standard PyTorch loading.
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.assertIn("1.running_mean", state)
        restored = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)).eval()
        self.assertIs(load_weights(restored, path), restored)
        self.assertFalse(restored.training)
        torch.testing.assert_close(restored(images), expected, rtol=0, atol=0)

    def test_resumed_training_matches_uninterrupted_sgd_and_adamw(self):
        for optimizer_type in (torch.optim.SGD, torch.optim.AdamW):
            with self.subTest(optimizer=optimizer_type.__name__):
                torch.manual_seed(42)
                model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
                kwargs = {"momentum": .9} if optimizer_type is torch.optim.SGD else {}
                optimizer = optimizer_type(model.parameters(), lr=.01, **kwargs)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.5)
                train_steps(model, optimizer, scheduler)
                save_checkpoint(model, optimizer, self.path, scheduler=scheduler,
                                global_step=3, best_map=.35)
                train_steps(model, optimizer, scheduler)
                expected = {name: value.clone() for name, value in model.state_dict().items()}

                restored = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
                restored_optimizer = optimizer_type(restored.parameters(), lr=.5, **kwargs)
                restored_scheduler = torch.optim.lr_scheduler.StepLR(
                    restored_optimizer, step_size=10, gamma=.1,
                )
                progress = load_checkpoint(restored, restored_optimizer, self.path,
                                           scheduler=restored_scheduler)
                self.assertEqual(progress, {"global_step": 3, "best_map": .35, "validation_pending": False})
                self.assertAlmostEqual(restored_optimizer.param_groups[0]["lr"], .00125)
                self.assertEqual(restored_scheduler.last_epoch, 3)
                train_steps(restored, restored_optimizer, restored_scheduler)

                for name, value in restored.state_dict().items():
                    torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
                self.assertEqual(restored_scheduler.state_dict(), scheduler.state_dict())
                expected_state = optimizer.state_dict()
                actual_state = restored_optimizer.state_dict()
                self.assertEqual(actual_state["param_groups"], expected_state["param_groups"])
                for index, values in actual_state["state"].items():
                    for key, value in values.items():
                        torch.testing.assert_close(value, expected_state["state"][index][key], rtol=0, atol=0)

    def test_checkpoint_without_scheduler_or_best_result_does_not_restore_rng(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        save_checkpoint(model, optimizer, self.path, global_step=0)
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        self.assertNotIn("rng_state", checkpoint)
        torch.manual_seed(99)
        random_state = torch.get_rng_state()
        progress = load_checkpoint(model, optimizer, self.path)
        self.assertEqual(progress, {"global_step": 0, "best_map": None, "validation_pending": False})
        torch.testing.assert_close(torch.get_rng_state(), random_state, rtol=0, atol=0)

    def test_failed_save_preserves_previous_file_and_removes_temporary_file(self):
        model = nn.Linear(2, 1)
        save_weights(model, self.path)
        original = self.path.read_bytes()

        def fail_after_partial_write(payload, file):
            file.write(b"incomplete new checkpoint")
            raise OSError("test disk failure")

        with patch("checkpoint.torch.save", side_effect=fail_after_partial_write):
            with self.assertRaisesRegex(OSError, "disk failure"):
                save_weights(model, self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        load_weights(model, self.path)

    def test_optimizer_scheduler_mismatches_and_plain_weights_are_rejected(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        save_checkpoint(model, optimizer, self.path, scheduler=scheduler,
                        global_step=3)
        with self.assertRaisesRegex(ValueError, "optimizer type"):
            load_checkpoint(model, torch.optim.AdamW(model.parameters()), self.path)
        with self.assertRaisesRegex(ValueError, "scheduler type/presence"):
            load_checkpoint(model, optimizer, self.path)
        wrong_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9)
        with self.assertRaisesRegex(ValueError, "scheduler type/presence"):
            load_checkpoint(model, optimizer, self.path, scheduler=wrong_scheduler)
        save_weights(model, self.path)
        with self.assertRaisesRegex(ValueError, "not a complete resume checkpoint"):
            load_checkpoint(model, optimizer, self.path)

    def test_invalid_progress_does_not_create_a_checkpoint(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        for progress in (
            {"global_step": -1},
            {"global_step": True},
            {"global_step": 1.5},
            {"global_step": 3, "best_map": -1.},
            {"global_step": 3, "best_map": float("nan")},
            {"global_step": 3, "best_map": 1.1},
            {"global_step": 3, "validation_pending": 1},
        ):
            with self.subTest(progress=progress), self.assertRaises(ValueError):
                save_checkpoint(model, optimizer, self.path, **progress)
        self.assertFalse(self.path.exists())

    def test_cpu_loading_uses_existing_parameter_devices(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        train_steps(model, optimizer)
        save_checkpoint(model, optimizer, self.path, global_step=3)
        restored = nn.Linear(2, 1).to("cpu")
        restored_optimizer = torch.optim.SGD(restored.parameters(), lr=.5, momentum=.9)
        load_checkpoint(restored, restored_optimizer, self.path)
        self.assertTrue(all(parameter.device.type == "cpu" for parameter in restored.parameters()))
        for state in restored_optimizer.state.values():
            self.assertTrue(all(value.device.type == "cpu" for value in state.values()
                                if isinstance(value, torch.Tensor)))

    def test_pending_validation_and_legacy_global_step_are_restored(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        save_checkpoint(model, optimizer, self.path, global_step=6, best_map=.2, validation_pending=True)
        self.assertTrue(load_checkpoint(model, optimizer, self.path)["validation_pending"])
        checkpoint = torch.load(self.path, weights_only=True)
        checkpoint["format_version"] = 1
        checkpoint["progress"] = {"epoch": 2, "global_step": 6, "best_map": .2}
        torch.save(checkpoint, self.path)
        progress = load_checkpoint(model, optimizer, self.path)
        self.assertEqual(progress, {"global_step": 6, "best_map": .2, "validation_pending": False})


if __name__ == "__main__":
    unittest.main()
