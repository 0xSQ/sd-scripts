# Reproducible SDXL LoRA experiments

This fork is based on [sd-scripts v0.13.1](https://github.com/kohya-ss/sd-scripts/tree/v0.13.1).
Follow the [standard installation instructions](../README.md). All new training options
default to off. The examples assume a working SDXL network training configuration
`train.toml` and a single process started from the repository root. You can also put
the options in TOML using their names without the leading `--`.

## Repeat a training run

For a run without disk caching, start with an explicit seed and zero data loader workers.

```sh
python sdxl_train_network.py --config_file train.toml --force_deterministic --seed 17 --max_data_loader_n_workers 0
```

`--force_deterministic` requires a seed from 0 through 4294967295, disables cuDNN
benchmarking and enables strict deterministic PyTorch algorithms. An operation without a
deterministic implementation may raise an error. The command sets `CUBLAS_WORKSPACE_CONFIG`
to `:4096:8` if unset. If another library creates a cuBLAS handle before argument
parsing, set that variable before starting Python.

Compare the **saved tensors** on the same hardware and software stack, with identical
inputs, ordering, cache contents and training settings. Checkpoint metadata may include
timestamps. Third-party kernels, distributed execution and random data augmentation
can affect reproducibility.

### Disk latents

VAE sampling consumes random numbers. Filling a missing disk cache during training
can therefore change the entire run. Prepare latents once in a separate process,
then reuse the complete cache across training seeds.

```sh
python -m tools.cache_latents --sdxl --config_file train.toml --force_deterministic --seed 42
python sdxl_train_network.py --config_file train.toml --force_deterministic --seed 17 --cache_latents_to_disk --max_data_loader_n_workers 0
```

Use the same dataset, model, VAE, precision, bucket and preprocessing settings for
both commands. The cache tool writes files next to the images and can reuse existing
files. Start with a clean copy of the dataset when building or rebuilding a cache.
A partial rebuild can change VAE samples even with the same cache seed. The tool prepares
the training split. If you use separate validation images, prepare their latents too.

With `--cache_latents_to_disk`, deterministic training requires previously prepared
latents. Use `--require_cached_latents` to request the same check independently.
Neither option permits `--skip_cache_check`. The standard cache checks detect missing
or incompatible entries but cannot establish which image contents, seed or VAE made them.

## Vary the training noise

Keep the training seed fixed and add the following to the SDXL training TOML.

```toml
variation_seed = 5
variation_strength = 0.001
```

For strength `s` in [0, 1], training uses `sqrt(1 - s²) * base + s * extra` before
noise offsets and timestep sampling. The extra draw has its own generator. Changing
its seed leaves the regular random stream and validation draws alone. Zero strength
disables mixing. Quote seeds above the signed TOML integer range as decimal strings.
The largest supported seed is `"18446744073709551615"`.

The variation generator starts fresh for each process. Its state is not part of
a saved training state, so use uninterrupted runs for repeatability comparisons.

## Record training statistics

Add `--training_stats_csv run.csv` to a network training command. Choose a distinct
path for each run. The main process replaces the file at training start and writes
one row per global step. Loss is from the last microbatch. Empty cells indicate
unavailable metrics. A skipped update has `skipped=1`.

- `lr` is the highest group learning rate before the scheduler advances.
- For Prodigy, `d_used` and `effective_lr` describe the current step. The latter
  includes bias correction when enabled. Compare the new estimate `d_hat`, its
  running maximum `d_max` and the next multiplier `d` to inspect growth limits.
- With `--scale_weight_norms`, `mean_norm` and `max_norm` report norms after scaling.
  `keys_scaled` counts the rescaled LoRA modules.

## Automatic optimizations

The LoRA implementations for SDXL and Anima batch weight norm transfers and skip
multiplication by scalar unit factors. Single-process network training skips redundant
gradient copies. The SDXL trainer overlaps checkpoint hashing with startup and avoids
allocating CLIP embedding gradients when Transformers already tracks input gradients.

For `networks.lora` and `networks.lora_anima` on PyTorch 2.6.0+cu124 and prodigyopt
1.1.2, compatible single-device CUDA steps can batch Prodigy tensor operations.
The optimization supports the defaults, `d_coef` and `growth_rate`. Other optimizer
arguments, unsupported layouts or dtypes, and state initialization use upstream
Prodigy. The accelerated path retains the original per-parameter reduction order.

## Performance comparison

One pair of deterministic SDXL LoRA runs on a GeForce RTX 4090 produced identical
weights. Both runs used the same cached latents, seed, rank 8 adapters, batch size 2
and eight optimizer steps. The system ran PyTorch 2.6.0+cu124 with BF16 mixed precision,
xFormers and Prodigy 1.1.2 (`d_coef = 1.3`, `growth_rate = 1.1`, `scale_weight_norms = 1.0`).

| Measure | Upstream v0.13.1 | This fork |
| --- | ---: | ---: |
| Wall time including startup and checkpoint saving | 53.2 s | 38.0 s |
| Average time per step reported by the trainer | 3.77 s | 2.30 s |

The 29% reduction uses wall time and excludes latent preparation. Startup accounts for
a large share of a short run. Longer runs, different optimizers and other hardware can
give different results. The comparison checked the dtype, shape and raw bytes of all
2,958 saved tensors. Checkpoint metadata such as timestamps can differ.

## Source revision in checkpoints

When installing from a source archive, set `SD_SCRIPTS_COMMIT_HASH` to the full
Git commit ID of the extracted source. This sets `ss_sd_scripts_commit_hash` and
the revision in `modelspec.implementation_version` without running Git. If the
value is missing or invalid, sd-scripts checks its own Git checkout and reports
an unknown revision when no commit is available.

## Tests

Run `python -m pytest` after installing the test dependencies listed in
[the upstream test workflow](../.github/workflows/tests.yml). The tests compare
optimizer state, adapter weights and gradients against reference calculations.
GPU-specific checks skip when the required hardware or software is unavailable.
