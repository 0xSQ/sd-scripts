"""Optional per-update statistics for network training."""

import csv
from pathlib import Path


class TrainingStats:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow([
                "epoch", "step", "loss", "lr", "d_used", "effective_lr", "d_hat", "d", "d_max",
                "mean_norm", "max_norm", "keys_scaled", "skipped",
            ])

    def before_step(self, optimizer):
        # Prodigy uses the previous d and the largest group LR, before the scheduler advances.
        self.lr = max(float(group["lr"]) for group in optimizer.param_groups)
        group = optimizer.param_groups[0]
        prodigy_fields = ("d_coef", "k", "d", "d_max", "use_bias_correction", "growth_rate")
        self.k = group["k"] if all(key in group for key in prodigy_fields) else None
        if self.k is not None:
            self.d = float(group["d"])
            self.effective_lr = self.d * self.lr
            if group["use_bias_correction"]:
                beta1, beta2 = group["betas"]
                self.effective_lr *= (1 - beta2 ** (self.k + 1)) ** 0.5 / (1 - beta1 ** (self.k + 1))

    def write_step(self, optimizer, epoch, step, loss, mean_norm, max_norm, keys_scaled):
        skipped = getattr(optimizer, "step_was_skipped", False)
        d_used = effective_lr = d_hat = d = d_max = None
        if self.k is not None:
            group = optimizer.param_groups[0]
            # A zero denominator also skips the update, independently of mixed-precision overflow.
            skipped = skipped or group["k"] == self.k
            if not skipped:
                d_used, effective_lr, d_hat = self.d, self.effective_lr, group["d_hat"]
            d, d_max = group["d"], group["d_max"]

        # Publish each row immediately, even if the user interrupts the bake.
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow([
                epoch, step, loss, self.lr, d_used, effective_lr, d_hat, d, d_max,
                mean_norm, max_norm, keys_scaled, int(skipped),
            ])
