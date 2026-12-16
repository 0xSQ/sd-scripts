"""Checks that step statistics describe the update that actually ran."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from prodigyopt import Prodigy

from library.training_stats import TrainingStats


class TestTrainingStats(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "train-example.v1.2.csv"
        self.stats = TrainingStats(self.path)
        self.param = torch.nn.Parameter(torch.ones(4))

    def rows(self):
        with self.path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_prodigy(self):
        opt = Prodigy([self.param], lr=0.8, d_coef=1.3, growth_rate=1.1)
        group = opt.param_groups[0]
        for step in range(1, 6):
            self.param.grad = torch.ones_like(self.param)
            lr, d = group["lr"], group["d"]
            self.stats.before_step(opt)
            opt.step()
            group["lr"] *= 0.95
            self.stats.write_step(opt, 1, step, 0.1, 0.4, 1.0, 3)
            rows = self.rows()
            self.assertEqual(len(rows), step)
            row = rows[-1]
            self.assertEqual(float(row["lr"]), lr)
            self.assertEqual(float(row["d_used"]), d)
            self.assertEqual(float(row["effective_lr"]), lr * d)
            for key in ("d", "d_max", "d_hat"):
                self.assertEqual(float(row[key]), group[key])
            self.assertEqual((row["mean_norm"], row["max_norm"], row["keys_scaled"]), ("0.4", "1.0", "3"))
            self.assertEqual(row["skipped"], "0")
        self.assertGreater(group["d"], group["d0"])

    def test_skipped_update_and_bias_correction(self):
        opt = Prodigy([self.param], lr=0.5, use_bias_correction=True)
        for step, grad in enumerate((0.0, 1.0), 1):
            self.param.grad = torch.full_like(self.param, grad)
            self.stats.before_step(opt)
            opt.step()
            self.stats.write_step(opt, 1, step, 0.2, None, None, None)
        skipped, updated = self.rows()
        self.assertEqual(skipped["skipped"], "1")
        for key in ("effective_lr", "d_used", "d_hat", "mean_norm", "keys_scaled"):
            self.assertEqual(skipped[key], "")
        self.assertEqual(updated["skipped"], "0")
        self.assertAlmostEqual(float(updated["effective_lr"]), 0.5e-6 * (1 - 0.999) ** 0.5 / (1 - 0.9))

    def test_other_optimizer_and_restart(self):
        opt = torch.optim.AdamW([self.param], lr=0.01)
        self.stats.before_step(opt)
        opt.step()
        self.stats.write_step(opt, 2, 9, 0.3, None, None, None)
        row, = self.rows()
        self.assertEqual((row["epoch"], row["step"], row["lr"], row["loss"]), ("2", "9", "0.01", "0.3"))
        for key in ("d_used", "d", "d_max", "effective_lr", "d_hat", "keys_scaled"):
            self.assertEqual(row[key], "")
        TrainingStats(self.path)
        self.assertFalse(self.rows())
