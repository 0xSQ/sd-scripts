"""Regression tests for SDXL checkpoint hashing and CLIP embedding gradients."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sdxl_train_network import SdxlNetworkTrainer, setup_parser
from train_network import NetworkTrainer


class SdxlNetworkSetupTests(unittest.TestCase):
    def test_model_hash_is_scoped_to_training_and_rechecks_the_file(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "checkpoint"
            path.write_bytes(b"original")
            args = setup_parser().parse_args(["--pretrained_model_name_or_path", str(path)])
            trainer = SdxlNetworkTrainer()

            def check_metadata(trainer, args):
                self.assertEqual(trainer.checkpoint_sha256(path), hashlib.sha256(b"original").hexdigest())
                path.write_bytes(b"updated model")
                return trainer.checkpoint_sha256(path)

            with patch.object(NetworkTrainer, "train", check_metadata):
                self.assertEqual(trainer.train(args), hashlib.sha256(b"updated model").hexdigest())
            path.write_bytes(b"next run")
            self.assertEqual(trainer.checkpoint_sha256(path), hashlib.sha256(b"next run").hexdigest())

    def test_checkpointing_keeps_clip_embeddings_frozen_with_input_grads(self):
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
        from library.clip_text_model import wrap_clip_text_model
        from networks.lora import LoRAModule

        config = CLIPTextConfig(
            vocab_size=12, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
            num_attention_heads=2, max_position_embeddings=6, projection_dim=8, bos_token_id=1, eos_token_id=2,
        )
        trainer = SdxlNetworkTrainer()
        for index, cls in enumerate((CLIPTextModel, CLIPTextModelWithProjection)):
            with self.subTest(encoder=cls), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(19)
                encoder = wrap_clip_text_model(cls(config)).requires_grad_(False).train()
                proj = encoder.text_model.encoder.layers[0].self_attn.q_proj
                adapter = LoRAModule("adapter", proj, lora_dim=2, alpha=2)
                adapter.apply_to()
                torch.nn.init.normal_(adapter.lora_up.weight)
                encoder.gradient_checkpointing_enable()
                trainer.prepare_text_encoder_grad_ckpt_workaround(index, encoder)
                tables = encoder.text_model.embeddings
                self.assertFalse(any(p.requires_grad for p in tables.parameters()))

                def gradients():
                    adapter.zero_grad()
                    output = encoder(torch.tensor([[1, 7, 5, 2]]), output_hidden_states=True)
                    output.hidden_states[-2].square().sum().backward()
                    return [p.grad.clone() for p in adapter.parameters()]

                actual = gradients()
                self.assertTrue(all(p.grad is None for p in tables.parameters()))
                encoder.disable_input_require_grads()
                trainer.prepare_text_encoder_grad_ckpt_workaround(index, encoder)
                self.assertTrue(all(p.requires_grad for p in tables.parameters()))
                for a, b in zip(actual, gradients()):
                    self.assertGreater(a.abs().sum().item(), 0)
                    self.assertTrue(torch.equal(a, b))
