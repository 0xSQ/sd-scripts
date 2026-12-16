"""CPU regression checks for independent SDXL noise variations."""

import hashlib
import math
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers import DDPMScheduler

from library.noise_variation import NoiseVariation
from sdxl_train_network import SdxlNetworkTrainer, setup_parser
from train_network import NetworkTrainer


class NoiseVariationTests(unittest.TestCase):
    def test_empty_namespace_preserves_defaults(self):
        self.assertIsNone(NoiseVariation.from_args(SimpleNamespace()))

    def test_independent_rank_streams(self):
        def draw(rank):
            with patch("torch.distributed.is_initialized", return_value=True), patch("torch.distributed.get_rank", return_value=rank):
                return NoiseVariation(5, 1.0).mix(torch.zeros(16))

        self.assertTrue(torch.equal(draw(0), draw(0)))
        self.assertFalse(torch.equal(draw(0), draw(1)))

    def test_training_draws_leave_offsets_timesteps_and_validation_alone(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        seed = 2**64 - 1
        stream = hashlib.sha256(f"sdxl.variation.v1:{seed}".encode("ascii")).digest()
        args = setup_parser().parse_args(["--noise_offset", "0.03"])
        args.variation_seed = str(seed)
        scheduler = DDPMScheduler()
        accelerator = SimpleNamespace(autocast=nullcontext)
        latents = torch.zeros(3, 4, 8, 8)

        for strength in (0.0, 0.001, 0.25, 1.0):
            with self.subTest(strength=strength):
                args.variation_strength = strength
                trainer = SdxlNetworkTrainer()
                with patch.object(NetworkTrainer, "train", autospec=True):
                    trainer.train(args)
                self.assertEqual(trainer.noise_variation is None, strength == 0)
                base = torch.Generator().manual_seed(17)
                extra = torch.Generator().manual_seed(int.from_bytes(stream[:8], "little"))
                torch.random.default_generator.manual_seed(17)
                with patch.object(trainer, "call_unet", return_value=latents):
                    for is_train in (True, False, True):
                        _, target, times, _ = trainer.get_noise_pred_and_target(
                            args, accelerator, scheduler, latents, {}, [], None, None, torch.float32, False, is_train=is_train
                        )
                        expected = torch.randn(latents.shape, generator=base)
                        if is_train and strength:
                            expected.mul_(math.sqrt(1 - strength**2)).add_(torch.randn(latents.shape, generator=extra), alpha=strength)
                        expected += 0.03 * torch.randn((3, 4, 1, 1), generator=base)
                        self.assertTrue(torch.equal(target, expected))
                        self.assertTrue(torch.equal(times, torch.randint(0, 1000, (3,), generator=base)))
                        self.assertTrue(torch.equal(torch.get_rng_state(), base.get_state()))

    def test_reject_invalid_config_values(self):
        for seed, strength in [(-1, 0.5), (str(2**64), 1), (0.3, 1), (0, -1), (0, float("nan")), (0, 1.01)]:
            with self.subTest(seed=seed, strength=strength), self.assertRaises(ValueError):
                NoiseVariation.from_args(SimpleNamespace(variation_seed=seed, variation_strength=strength))
