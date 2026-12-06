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
from checkpoint import load_checkpoint, save_checkpoint
from data.dataloader import collate_fn
from data.sampler import ResumableBatchSampler
from models.fcos import FCOS
from trainer import Trainer


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 1, bias=False)
        nn.init.constant_(self.conv.weight, 0.1)
        self.output_dtype = None

    def forward(self, images):
        output = self.conv(images).mean()
        self.output_dtype = output.dtype
        return output, {}


class SmallLoss(nn.Module):
    def forward(self, prediction, assigned):
        prediction = prediction.float()
        return {"classification": prediction.square(),
                "regression": prediction * 0, "centerness": prediction * 0}


class AMPTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        capture = redirect_stdout(StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        settings = patch.multiple(
            config, create=True, AMP_ENABLED=True, OPTIMIZER="sgd",
            LEARNING_RATE=.01, MOMENTUM=.9, WEIGHT_DECAY=0.,
            LR_SCHEDULER="step", LR_STEP_SIZE=1, LR_GAMMA=.5,
            LR_WARMUP_ITERATIONS=0, GRAD_ACCUM_STEPS=1,
            CHECKPOINT_DIR=None, TRAIN_LOG_INTERVAL=0, TRAIN_TIMING_FILE=None,
        )
        settings.start()
        self.addCleanup(settings.stop)

    def make_trainer(self, *, cpu_amp=False):
        samples = [(torch.full((3, 32, 32), float(index + 1)), {}) for index in range(3)]
        sampler = ResumableBatchSampler(3, 1, shuffle=False)
        loader = DataLoader(samples, batch_sampler=sampler, collate_fn=collate_fn)
        trainer = Trainer(SmallModel(), loader, device="cpu", criterion=SmallLoss(),
                          assigner=lambda features, targets, sizes: {})
        if cpu_amp:
            # Use real CPU FP16 kernels/scaling to exercise the AMP update and
            # overflow paths without pretending that a CUDA device is available.
            trainer.amp_enabled = True
            trainer.scaler = torch.amp.GradScaler("cpu", init_scale=16., growth_interval=1)
        return trainer

    def test_cpu_falls_back_to_fp32_when_amp_is_requested(self):
        trainer = self.make_trainer()
        self.assertFalse(trainer.amp_enabled)
        self.assertFalse(trainer.scaler.is_enabled())
        before = trainer.model.conv.weight.detach().clone()
        trainer.train(max_iterations=1)
        self.assertEqual(trainer.model.output_dtype, torch.float32)
        self.assertFalse(torch.equal(trainer.model.conv.weight, before))

    def test_amp_uses_half_outputs_but_fp32_parameters_and_updates_weights(self):
        trainer = self.make_trainer(cpu_amp=True)
        before = trainer.model.conv.weight.detach().clone()
        summary = trainer.train(max_iterations=1)
        self.assertEqual(trainer.model.output_dtype, torch.float16)
        self.assertEqual(trainer.model.conv.weight.dtype, torch.float32)
        self.assertFalse(torch.equal(trainer.model.conv.weight, before))
        self.assertTrue(all(math.isfinite(value) for value in summary.values()))
        self.assertEqual(trainer.scaler.get_scale(), 32.)
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(trainer.scheduler.last_epoch, 1)
        self.assertEqual(trainer.batch_sampler.state_dict()["next_batch"], 1)

    def test_overflow_consumes_batch_without_advancing_weights_step_or_scheduler(self):
        trainer = self.make_trainer(cpu_amp=True)
        before = trainer.model.conv.weight.detach().clone()
        hook = trainer.model.conv.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        result = trainer.train_one_step()
        hook.remove()
        self.assertIsNone(result)
        torch.testing.assert_close(trainer.model.conv.weight, before, rtol=0, atol=0)
        self.assertEqual(trainer.global_step, 0)
        self.assertEqual(trainer.scheduler.last_epoch, 0)
        self.assertEqual(trainer.scaler.get_scale(), 8.)
        self.assertEqual(trainer.batch_sampler.state_dict()["next_batch"], 1)
        trainer.train(max_iterations=1)
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(trainer.scheduler.last_epoch, 1)
        self.assertEqual(trainer.batch_sampler.state_dict()["next_batch"], 2)

    def test_train_retries_overflow_and_excludes_it_from_loss_summary(self):
        trainer = self.make_trainer(cpu_amp=True)
        attempts = 0

        def overflow_first(gradient):
            nonlocal attempts
            attempts += 1
            return torch.full_like(gradient, float("inf")) if attempts == 1 else gradient

        hook = trainer.model.conv.weight.register_hook(overflow_first)
        summary = trainer.train(max_iterations=1)
        hook.remove()
        # First image (value 1) overflows; only the second image (value 2)
        # contributes to the successful-update summary: (3 * .1 * 2)^2.
        self.assertAlmostEqual(summary["classification"], .36, delta=.001)
        self.assertEqual(attempts, 2)
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(trainer.batch_sampler.state_dict()["next_batch"], 2)

    def test_resume_restores_scale_order_and_the_next_optimizer_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(config, "CHECKPOINT_DIR", Path(temporary)):
                trainer = self.make_trainer(cpu_amp=True)
                trainer.train(max_iterations=1)
                checkpoint = Path(temporary) / "last_checkpoint.pth"
                saved_bytes = checkpoint.read_bytes()
                payload = torch.load(checkpoint, weights_only=True)
                self.assertEqual(payload["scaler_state_dict"]["scale"], 32.)
                trainer.train(max_iterations=2)
                checkpoint.write_bytes(saved_bytes)
                resumed = self.make_trainer(cpu_amp=True)
                resumed.resume(checkpoint)
                self.assertEqual(resumed.scaler.get_scale(), 32.)
                resumed.train(max_iterations=2)
                torch.testing.assert_close(resumed.model.conv.weight, trainer.model.conv.weight, rtol=0, atol=0)
                self.assertEqual(resumed.scaler.state_dict(), trainer.scaler.state_dict())
                self.assertEqual(resumed.scheduler.state_dict(), trainer.scheduler.state_dict())
                self.assertEqual(resumed.batch_sampler.state_dict()["next_batch"], 2)

    def test_legacy_fp32_checkpoint_can_start_amp_with_a_fresh_scaler(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "old.pth"
            trainer = self.make_trainer()
            trainer.train(max_iterations=1)
            save_checkpoint(trainer.model, trainer.optimizer, path, global_step=1,
                            scheduler=trainer.scheduler, sampler=trainer.batch_sampler)
            payload = torch.load(path, weights_only=True)
            payload["format_version"] = 3
            payload.pop("scaler_state_dict", None)
            torch.save(payload, path)
            resumed = self.make_trainer(cpu_amp=True)
            resumed.resume(path)
            self.assertEqual(resumed.scaler.get_scale(), 16.)
            resumed.train(max_iterations=2)
            self.assertEqual(resumed.global_step, 2)
            self.assertEqual(resumed.model.output_dtype, torch.float16)

    def test_new_checkpoint_requires_scaler_field_before_mutating_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.pth"
            source = nn.Linear(2, 1)
            optimizer = torch.optim.SGD(source.parameters(), lr=.1)
            save_checkpoint(source, optimizer, path, global_step=0)
            payload = torch.load(path, weights_only=True)
            payload["format_version"] = 4
            payload.pop("scaler_state_dict", None)
            torch.save(payload, path)
            restored = nn.Linear(2, 1)
            before = restored.weight.detach().clone()
            with self.assertRaisesRegex(ValueError, "scaler_state_dict"):
                load_checkpoint(restored, torch.optim.SGD(restored.parameters(), lr=.1), path)
            torch.testing.assert_close(restored.weight, before, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_real_fcos_cuda_amp_update_has_finite_losses(self):
        samples = [(torch.randn(3, 64, 96), {"boxes": torch.tensor([[4., 4., 32., 32.]]),
                                          "labels": torch.tensor([1])})] * 2
        loader = DataLoader(samples, batch_size=2, collate_fn=collate_fn)
        trainer = Trainer(FCOS(), loader, device="cuda")
        self.assertTrue(trainer.amp_enabled)
        trainer.scaler = torch.amp.GradScaler("cuda", init_scale=128.)
        summary = trainer.train(max_iterations=1)
        self.assertTrue(all(math.isfinite(value) for value in summary.values()))
        self.assertEqual(trainer.global_step, 1)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in trainer.model.parameters()))


if __name__ == "__main__":
    unittest.main()
