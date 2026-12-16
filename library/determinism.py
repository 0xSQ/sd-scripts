"""Process-level reproducibility settings shared by the SDXL network and cache commands."""

import argparse
import os

import torch


def add_determinism_argument(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--force_deterministic",
        action="store_true",
        help="Require an explicit seed and deterministic PyTorch operations. SDXL disk training requires prepared latents.",
    )


def configure_determinism(args: argparse.Namespace):
    """Configure a fresh CLI process before loading models or sampling any random values."""
    if not getattr(args, "force_deterministic", False):
        return
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError("--force_deterministic requires --seed in the range 0 to 4294967295.")
    if args.skip_cache_check:
        raise ValueError("--force_deterministic is incompatible with --skip_cache_check.")

    # Imports may have initialized CUDA already. Device initialization alone does not
    # imply that cuBLAS has created a handle or read its workspace configuration.
    config = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if config not in (":4096:8", ":16:8"):
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the process.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
