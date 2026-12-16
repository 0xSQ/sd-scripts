"""Exact regression checks for the LoRA weight norm cap."""

import unittest

import torch
from torch import nn

from networks import lora, lora_anima


class WeightNormTests(unittest.TestCase):
    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda(self):
        self.check_device("cuda")

    def check_device(self, device):
        types = (torch.float32, torch.float16, torch.bfloat16, torch.float64)
        for module, dtypes in [(lora, (t,)) for t in types] + [(lora, types), (lora_anima, types)]:
            with self.subTest(device=device, module=module, dtypes=dtypes):
                with torch.random.fork_rng(devices=[]):
                    network = sample_network(module, dtypes).to(device)
                expected = {key: value.clone() for key, value in network.state_dict().items()}
                for cap in (1.0, 1.0, 0.5, 0.123456, 0.0625):
                    stats = reference_step(expected, cap)
                    self.assertEqual(network.apply_max_norm_regularization(cap, torch.device(device)), stats)
                    for key, actual in network.state_dict().items():
                        self.assertEqual(actual.dtype, expected[key].dtype, key)
                        self.assertTrue(
                            torch.equal(actual.reshape(-1).view(torch.uint8), expected[key].reshape(-1).view(torch.uint8)), key
                        )


@torch.no_grad()
def sample_network(module, dtypes):
    network = module.LoRANetwork([], nn.Module())
    rng = torch.Generator().manual_seed(17)
    for i, value in enumerate((0.0, 0.01, 0.5, 1.0, 1.5)):
        layer = module.LoRAModule(f"lora_te_{i}", nn.Linear(1, 1), lora_dim=1, alpha=1.0)
        layer.lora_down.weight.fill_(1.0)
        layer.lora_up.weight.fill_(value)
        network.text_encoder_loras.append(layer.to(dtypes[i % len(dtypes)]))
    for i, base in enumerate((nn.Linear(7, 5), nn.Conv2d(7, 5, 1), nn.Conv2d(7, 5, 3))):
        layer = module.LoRAModule(f"lora_unet_{i}", base, lora_dim=3, alpha=3.0)
        # Simulate loading a checkpoint with a different alpha from the initial scale.
        layer.alpha.fill_(1.25)
        layer.lora_down.weight.normal_(generator=rng)
        layer.lora_up.weight.normal_(generator=rng)
        network.unet_loras.append(layer.to(dtypes[i % len(dtypes)]))
    network.apply_to(None, None)
    network.add_module("auxiliary", nn.Linear(2, 2))
    return network


def reference_step(weights, cap):
    """Reproduces the scalar operations and rounding of sd-scripts v0.13.1."""
    norms = []
    scaled = 0
    for name, down in weights.items():
        if not name.endswith(".lora_down.weight"):
            continue
        prefix = name.removesuffix("lora_down.weight")
        up = weights[prefix + "lora_up.weight"]
        if down.ndim == 2:
            delta = up @ down
        elif down.shape[-1] == 1:
            delta = (up[:, :, 0, 0] @ down[:, :, 0, 0])[:, :, None, None]
        else:
            delta = nn.functional.conv2d(down.transpose(0, 1), up).transpose(0, 1)
        delta *= weights[prefix + "alpha"] / down.shape[0]
        norm = delta.norm().clamp(min=cap / 2)
        ratio = norm.clamp(max=cap).cpu() / norm.cpu()
        if ratio != 1:
            scaled += 1
            factor = ratio**0.5
            up.mul_(factor)
            down.mul_(factor)
        norms.append((delta.norm() * ratio).item())
    return scaled, sum(norms) / len(norms), max(norms)
