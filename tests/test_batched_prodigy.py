"""Regression checks for batched Prodigy updates."""

import unittest
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from prodigyopt import Prodigy
from torch.nn import Parameter

from library.batched_prodigy import BatchedProdigy, SUPPORTED_VERSIONS
from library.optimizer import get_optimizer


class ProdigyTests(unittest.TestCase):
    cases = (
        {},
        {"d_coef": 0.5},
        {"d_coef": 1.0},
        {"d_coef": 2.0},
        {"growth_rate": 1.02},
        {"d_coef": 1.3, "growth_rate": 1.02},
    )

    def test_factory_preserves_metadata_and_custom_options(self):
        args = SimpleNamespace(
            optimizer_type="Prodigy", learning_rate=0.8,
            use_8bit_adam=False, use_lion_optimizer=False, fused_backward_pass=False,
        )
        for options in (*self.cases, {"d_coef": 0.5, "slice_p": 2}):
            args.optimizer_args = [f"{k}={v}" for k, v in options.items()]
            name, settings, optimizer = get_optimizer(args, [Parameter(torch.ones(2))])
            self.assertEqual(name, "prodigyopt.prodigy.Prodigy")
            self.assertEqual(settings, ",".join(args.optimizer_args))
            self.assertIs(type(optimizer), Prodigy)
            with patch.object(args, "network_module", "networks.lora", create=True), patch("torch.cuda.is_available", return_value=True):
                with patch("library.batched_prodigy.SUPPORTED_VERSIONS", False):
                    self.assertIs(type(get_optimizer(args, [Parameter(torch.ones(2))])[2]), Prodigy)
                with patch("library.batched_prodigy.SUPPORTED_VERSIONS", True):
                    name, _, optimizer = get_optimizer(args, [Parameter(torch.ones(2))])
                self.assertEqual(name, "prodigyopt.prodigy.Prodigy")
                self.assertIs(type(optimizer), Prodigy if "slice_p" in options else BatchedProdigy)
            for key, value in options.items():
                self.assertEqual(optimizer.param_groups[0][key], value)

    def test_fallback_runs_step_hooks_once(self):
        param = Parameter(torch.ones(2))
        Prodigy([param])  # Installs the parent class's own PyTorch hook wrapper.
        opt = BatchedProdigy([param])
        calls = []
        opt.register_step_pre_hook(lambda *args: calls.append("before"))
        opt.register_step_post_hook(lambda *args: calls.append("after"))
        param.grad = torch.ones_like(param)
        opt.step()
        self.assertEqual(calls, ["before", "after"])

    def test_cpu(self):
        self.check_steps("cpu")
        self.check_fallback("cpu")

    @unittest.skipUnless(SUPPORTED_VERSIONS and torch.cuda.is_available(), "Requires the supported CUDA build")
    def test_cuda(self):
        self.check_steps("cuda")
        self.check_fallback("cuda")

    def check_steps(self, device):
        for options in self.cases:
            with self.subTest(options=options):
                self.compare_steps(device, options)

    def compare_steps(self, device, options):
        rng = torch.Generator().manual_seed(17)
        weights = [torch.randn(4, 29, generator=rng), torch.zeros(13, 4), torch.randn(28, 768, generator=rng)]
        # Cross the 128-tensor update boundary and leave a partial final batch.
        if not options:
            weights.extend(torch.zeros(3) for _ in range(126))
        original = [Parameter(w.to(device).clone()) for w in weights]
        candidate = [Parameter(p.detach().clone()) for p in original]
        reference = Prodigy(groups(original), lr=0.8, **options)
        optimizer = BatchedProdigy(groups(candidate), lr=0.8, **options)
        jumped_from_d0 = False

        for step in range(12):
            if step == 6:
                # Resume from an independent copy of the upstream optimizer state.
                optimizer = BatchedProdigy(groups(candidate), lr=0.8)
                optimizer.load_state_dict(deepcopy(reference.state_dict()))
            for group in reference.param_groups + optimizer.param_groups:
                group["lr"] = 0.8 / (1 + step / 10)
            for i, (p, q) in enumerate(zip(original, candidate)):
                if step == 4 and i == 1:
                    p.grad = q.grad = None
                else:
                    grad = torch.rand(p.shape, generator=rng) if step >= 2 else torch.zeros(p.shape)
                    p.grad = grad.to(device)
                    q.grad = p.grad.clone()

            previous_d = optimizer.param_groups[0]["d"]
            reference.step()
            # Initialize through upstream. Exercise the arithmetic even on CPU-only test machines.
            force = device == "cpu" and step > 0
            eligibility = patch.object(optimizer, "_can_batch", return_value=True) if force else nullcontext()
            with eligibility, patch.object(optimizer, "_fast_step", wraps=optimizer._fast_step) as fast:
                optimizer.step()
                self.assertEqual(fast.called, step > 0)
            torch.testing.assert_close(candidate, original, rtol=0, atol=0)
            torch.testing.assert_close(optimizer.state_dict(), reference.state_dict(), rtol=0, atol=0)
            state = optimizer.param_groups[0]
            if previous_d == optimizer.d0 and state["d"] > previous_d * state["growth_rate"]:
                jumped_from_d0 = True

        self.assertGreater(state["d"], optimizer.d0)
        if "growth_rate" in options:
            self.assertEqual(state["d"], previous_d * state["growth_rate"])
            self.assertLess(state["d"], state["d_max"])
            if options.get("d_coef", 1) > 1:
                # Prodigy allows the first rise above d0 to exceed the growth limit.
                self.assertTrue(jumped_from_d0)

    def check_fallback(self, device):
        params = [Parameter(torch.ones(5, device=device)) for _ in range(2)]
        optimizer = BatchedProdigy(groups(params), lr=0.8)
        params[0].grad = torch.ones_like(params[0])
        optimizer.step()
        with patch.object(optimizer, "_fast_step", side_effect=AssertionError("expected upstream Prodigy")):
            # A parameter gaining its first gradient has no state yet.
            params[1].grad = torch.ones_like(params[1])
            optimizer.step()
            self.assertEqual(optimizer.state[params[1]]["step"], 1)
            self.assertEqual(optimizer.step(closure=lambda: 42), 42)
            optimizer.param_groups[1]["growth_rate"] = 1.02
            optimizer.step()
            optimizer.param_groups[1]["growth_rate"] = float("inf")
            optimizer.param_groups[1]["lr"] = 0.0
            optimizer.step()
            optimizer.param_groups[1]["lr"] = 0.4
            with self.assertRaisesRegex(RuntimeError, "different lr"):
                optimizer.step()


def groups(params):
    return [{"params": params[:1]}, {"params": params[1:]}]
