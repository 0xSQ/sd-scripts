"""Regression tests for reproducible SDXL CLI runs and cache reuse."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from library.determinism import configure_determinism
from library.strategy_sd import SdSdxlLatentsCachingStrategy
from sdxl_train_network import PreparedLatentsStrategy, SdxlNetworkTrainer, setup_parser
from tools.cache_latents import setup_parser as cache_parser


class DeterminismTests(unittest.TestCase):
    def test_default_leaves_global_state_alone(self):
        with patch("torch.use_deterministic_algorithms") as use, patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG="custom"):
            configure_determinism(setup_parser().parse_args([]))
            use.assert_not_called()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], "custom")

    def test_seed_and_cache_checks(self):
        for parser in (setup_parser(), cache_parser()):
            for options in ([], ["--seed", "-1"], ["--seed", "4294967296"], ["--seed", "1", "--skip_cache_check"]):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    configure_determinism(parser.parse_args(["--force_deterministic", *options]))

    def test_deterministic_process(self):
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        for parser in (setup_parser(), cache_parser()):
            args = parser.parse_args(["--force_deterministic", "--seed", "0"])
            with patch.dict(os.environ), patch("torch.cuda.is_initialized", return_value=True):
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
                with torch.backends.cudnn.flags(benchmark=True):
                    configure_determinism(args)
                    self.assertTrue(torch.are_deterministic_algorithms_enabled())
                    self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
                    self.assertFalse(torch.backends.cudnn.benchmark)
                    self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")

    def test_explicit_workspace_config(self):
        args = setup_parser().parse_args(["--force_deterministic", "--seed", "42"])
        with patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG="invalid"), self.assertRaisesRegex(ValueError, "CUBLAS"):
            configure_determinism(args)
        with patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":16:8"), patch("torch.use_deterministic_algorithms"):
            with torch.backends.cudnn.flags():
                configure_determinism(args)
                self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")

    def test_strict_only_for_disk_cache(self):
        trainer = SdxlNetworkTrainer()
        args = setup_parser().parse_args(["--force_deterministic", "--seed", "7"])
        self.assertIs(type(trainer.get_latents_caching_strategy(args)), SdSdxlLatentsCachingStrategy)
        args.cache_latents_to_disk = True
        self.assertIsInstance(trainer.get_latents_caching_strategy(args), PreparedLatentsStrategy)
        del args.require_cached_latents, args.force_deterministic
        self.assertIs(type(trainer.get_latents_caching_strategy(args)), SdSdxlLatentsCachingStrategy)

    def test_missing_prepared_latent_fails_before_vae_access(self):
        trainer = SdxlNetworkTrainer()
        args = setup_parser().parse_args([])
        self.assertIs(type(trainer.get_latents_caching_strategy(args)), SdSdxlLatentsCachingStrategy)
        args.require_cached_latents = True
        with self.assertRaises(ValueError):
            trainer.get_latents_caching_strategy(args)
        args.cache_latents_to_disk = True
        strategy = trainer.get_latents_caching_strategy(args)
        self.assertIsInstance(strategy, PreparedLatentsStrategy)
        with self.assertRaisesRegex(RuntimeError, "sample.png"):
            strategy.cache_batch_latents(None, [SimpleNamespace(absolute_path="sample.png")], False, False, False)
        args.skip_cache_check = True
        with self.assertRaises(ValueError):
            trainer.get_latents_caching_strategy(args)
