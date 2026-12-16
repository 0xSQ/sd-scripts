"""Regression checks for LoRA scaling and gradient reduction."""

import unittest
from unittest.mock import Mock

import torch
from accelerate.utils import DistributedType
from torch import nn

from networks import lora, lora_anima
from train_network import NetworkTrainer


class FastPathTests(unittest.TestCase):
    def test_adapter_scaling_and_gradients(self):
        for module in (lora, lora_anima):
            for multiplier, scale, rank_dropout in (
                (1.0, 1.0, None),
                (0.0, 1.0, None),
                (1.0, 0.75, None),
                (1.0, 1.0, 0.5),
                (torch.tensor(1.0, requires_grad=True), 1.0, None),
                (1.0, torch.tensor(1.0, requires_grad=True), None),
            ):
                with self.subTest(module=module, multiplier=multiplier, scale=scale, rank_dropout=rank_dropout):
                    with torch.random.fork_rng(devices=[]):
                        self.check_adapter(module, multiplier, scale, rank_dropout)

    def check_adapter(self, module, multiplier, scale, rank_dropout):
        torch.random.default_generator.manual_seed(17)
        base = nn.Linear(4, 3)
        layer = module.LoRAModule(
            "adapter", base, multiplier=multiplier, lora_dim=2, alpha=2, rank_dropout=rank_dropout
        )
        layer.scale = scale
        layer.apply_to()
        with torch.no_grad():
            layer.lora_up.weight.normal_()
        x = torch.randn(5, 4, requires_grad=True)

        # Replay the same dropout draw with the original two multiplications.
        with torch.random.fork_rng(devices=[]):
            actual = base(x)
        hidden = layer.lora_down(x)
        if rank_dropout is not None:
            hidden = hidden * (torch.rand(hidden.shape) > rank_dropout)
            scale = scale * (1.0 / (1.0 - rank_dropout))
        expected = layer.org_forward(x) + layer.lora_up(hidden) * multiplier * scale
        self.assertTrue(torch.equal(actual, expected))

        factors = [v for v in (multiplier, scale) if torch.is_tensor(v)]
        inputs = [x, *layer.parameters(), *factors]
        actual_grads = torch.autograd.grad(actual.sum(), inputs)
        expected_grads = torch.autograd.grad(expected.sum(), inputs)
        for a, b in zip(actual_grads, expected_grads):
            self.assertTrue(torch.equal(a, b))

    def test_single_process_keeps_original_gradients(self):
        accelerator = Mock(distributed_type=DistributedType.NO)
        network = nn.Linear(3, 2)
        gradient = torch.ones_like(network.weight)
        network.weight.grad = gradient
        NetworkTrainer().all_reduce_network(accelerator, network)
        accelerator.reduce.assert_not_called()
        self.assertIs(network.weight.grad, gradient)
        self.assertIsNone(network.bias.grad)

    def test_distributed_training_still_averages_present_gradients(self):
        accelerator = Mock(distributed_type=DistributedType.MULTI_GPU)
        network = nn.Linear(3, 2)
        gradient = torch.ones_like(network.weight)
        network.weight.grad = gradient
        accelerator.reduce.return_value = torch.zeros_like(gradient)
        NetworkTrainer().all_reduce_network(accelerator, network)
        accelerator.reduce.assert_called_once_with(gradient, reduction="mean")
        self.assertIs(network.weight.grad, accelerator.reduce.return_value)
        self.assertIsNone(network.bias.grad)
