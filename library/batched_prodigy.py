"""Batched single-device steps for prodigyopt 1.1.2 on the validated PyTorch build."""

import math
from importlib.metadata import PackageNotFoundError, version

import torch
from prodigyopt import Prodigy


class BatchedProdigy(Prodigy):
    """Uses upstream Prodigy for initialization and all unsupported configurations."""

    def step(self, closure=None):
        if closure is None:
            params = [p for group in self.param_groups for p in group["params"] if p.grad is not None]
            if params and self._can_batch(params):
                return self._fast_step(params)

        # PyTorch wraps each optimizer class's step on first use. If a plain Prodigy was
        # constructed too, its wrapper would run our pre/post hooks a second time.
        step = Prodigy.step
        if getattr(step, "hooked", False):
            step = step.__wrapped__
        return step(self, closure)

    def _can_batch(self, params):
        # Check before mutating anything. Schedulers, resumed state and newly active
        # parameters can change eligibility from one step to the next.
        if not SUPPORTED_VERSIONS or torch.distributed.is_initialized() or torch.is_autocast_enabled():
            return False
        first = self.param_groups[0]
        for group in self.param_groups:
            for key in ("lr", "d_coef", "growth_rate"):
                if type(group.get(key)) not in (int, float) or group[key] != first[key]:
                    return False
            if any(group.get(key) != value for key, value in _OPTIONS.items()):
                return False
            if any(type(group.get(key)) not in (int, float) for key in ("d", "d_max", "d_numerator", "k")):
                return False

        if not (0 < first["lr"] < math.inf and 0 < first["d_coef"] < math.inf and first["growth_rate"] >= 1):
            return False

        device = params[0].device
        if device.type != "cuda" or len(set(params)) != len(params):
            return False
        for p in params:
            if type(p) is not torch.nn.Parameter or hasattr(p, "_fsdp_flattened"):
                return False
            state = self.state.get(p)
            if not state or type(state.get("step")) is not int:
                return False
            for t in (p, p.grad, state.get("s"), state.get("p0"), state.get("exp_avg"), state.get("exp_avg_sq")):
                if not isinstance(t, torch.Tensor) or t.device != device or t.dtype != torch.float32 or not t.is_contiguous():
                    return False
            if state["s"].shape != (p.numel(),) or state["p0"].shape not in ((), (p.numel(),)):
                return False
            if state["exp_avg"].shape != p.shape or state["exp_avg_sq"].shape != p.shape:
                return False
        return True

    @torch.no_grad()
    def _fast_step(self, params):
        # Adapted from prodigyopt 1.1.2. Only the independent elementwise operations
        # are batched. Each parameter retains its own dot product and reduction.
        group = self.param_groups[0]
        beta1, beta2 = group["betas"]
        beta3 = math.sqrt(beta2)
        d = group["d"]
        dlr = d * group["lr"]
        factor = (d / group["d0"]) * dlr

        states = [self.state[p] for p in params]
        grads = [p.grad for p in params]
        flat_grads = [g.flatten() for g in grads]
        averages = [state["exp_avg"] for state in states]
        squares = [state["exp_avg_sq"] for state in states]
        sums = [state["s"] for state in states]
        dots = [torch.dot(g, state["p0"] - p.flatten()) for p, g, state in zip(params, flat_grads, states)]

        torch._foreach_mul_(averages, beta1)
        torch._foreach_add_(averages, grads, alpha=d * (1 - beta1))
        torch._foreach_mul_(squares, beta2)
        torch._foreach_addcmul_(squares, grads, grads, value=d * d * (1 - beta2))
        torch._foreach_mul_(sums, beta3)
        torch._foreach_add_(sums, flat_grads, alpha=factor)

        # One host transfer. Accumulate in the original Python float order because
        # changing rounding here changes the learned step size on subsequent steps.
        values = torch.stack(dots + [s.abs().sum() for s in sums]).tolist()
        delta = denominator = 0.0
        for i, dot in enumerate(values[:len(params)]):
            delta += factor * dot
            denominator += values[len(params) + i]
        if denominator == 0:
            return

        numerator = group["d_numerator"] * beta3 + delta
        d_hat = group["d_coef"] * numerator / denominator
        # Prodigy allows the initial jump from d0 before limiting subsequent growth.
        if d == group["d0"]:
            d = max(d, d_hat)
        d_max = max(group["d_max"], d_hat)
        d = min(d_max, d * group["growth_rate"])
        for group in self.param_groups:
            group.update(d_numerator=numerator, d_denom=denominator, d=d, d_max=d_max, d_hat=d_hat, k=group["k"] + 1)
        for state in states:
            state["step"] += 1

        # Bound the temporary square roots. Use the previous dlr but the new d for epsilon.
        for start in range(0, len(params), 128):
            batch = slice(start, start + 128)
            denoms = torch._foreach_sqrt(squares[batch])
            torch._foreach_add_(denoms, d * group["eps"])
            torch._foreach_addcdiv_([p.data for p in params[batch]], averages[batch], denoms, value=-dlr)


try:
    SUPPORTED_VERSIONS = version("prodigyopt") == "1.1.2" and torch.__version__ == "2.6.0+cu124"
except PackageNotFoundError:
    SUPPORTED_VERSIONS = False

_OPTIONS = dict(
    betas=(0.9, 0.999), beta3=None, eps=1e-8, weight_decay=0, decouple=True, use_bias_correction=False,
    safeguard_warmup=False, d0=1e-6, fsdp_in_use=False, slice_p=1,
)


# MIT License
#
# Copyright (c) 2023 Konstantin Mishchenko
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
