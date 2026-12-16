"""Independent, per-training SDXL noise variations."""

import hashlib
import math

import torch


class NoiseVariation:
    @classmethod
    def from_args(cls, args):
        # TOML has signed integers. Accept decimal text for the full unsigned range.
        seed = getattr(args, "variation_seed", 0)
        if isinstance(seed, str) and seed.isascii() and seed.isdecimal():
            seed = int(seed)
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("variation_seed must be an unsigned 64-bit integer.")
        strength = getattr(args, "variation_strength", 0.0)
        if type(strength) not in (int, float) or not 0 <= strength <= 1:
            raise ValueError("variation_strength must be between 0 and 1.")
        return cls(seed, strength) if strength else None

    def __init__(self, seed: int, strength: float):
        # Preserve the original stream even when the variation and training seeds coincide.
        key = f"sdxl.variation.v1:{seed}".encode("ascii")
        self.stream_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        self.generators = {}
        self.strength = strength
        self.base_weight = math.sqrt(1.0 - strength**2)

    def mix(self, base: torch.Tensor) -> torch.Tensor:
        """Mixes a fresh draw into the regular training draw without advancing the global RNG."""
        if base.device not in self.generators:
            # Accelerate may initialize distributed training after the arguments are read.
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            seed = (self.stream_seed + rank) % 2**64
            self.generators[base.device] = torch.Generator(device=base.device).manual_seed(seed)
        extra = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=self.generators[base.device])
        return base.mul_(self.base_weight).add_(extra, alpha=self.strength)
