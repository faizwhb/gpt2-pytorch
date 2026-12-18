"""End-to-end tests of scripts/train.py: a few CPU steps of a tiny model on random tokens."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gpt.config import load_config
from tests.helpers import write_tokens

ROOT = Path(__file__).resolve().parents[1]


class TestTrainScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        data = cls.dir / "data"
        data.mkdir()
        rng = np.random.default_rng(0)
        write_tokens(data / "train.bin", rng.integers(0, 50257, 20_000))
        write_tokens(data / "val.bin", rng.integers(0, 50257, 2_000))
        cls.common = [
            f"train.data_dir={data}", "train.device=cpu",
            "model.seq_len=16", "model.n_layer=1", "model.n_head=2", "model.n_embd=32",
            "train.batch_size=4", "train.grad_accum_steps=2", "train.max_steps=6", "train.eval_interval=3",
            "train.eval_batches=2", "train.sample_interval=1000", "train.log_interval=1", "optim.warmup_steps=2",
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def train(self, out_dir: Path, *overrides: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", "tiny",
               *self.common, f"train.out_dir={out_dir}", *overrides]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)

    def log_steps(self, out_dir: Path) -> list[int]:
        with open(out_dir / "log.csv") as f:
            return [int(row["step"]) for row in csv.DictReader(f)]

    def test_train_then_resume(self):
        out = self.dir / "run"
        result = self.train(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[eval] step 5", result.stdout)
        self.assertEqual(self.log_steps(out), [0, 3, 5])

        ckpt = torch.load(out / "ckpt.pt", map_location="cpu")
        self.assertEqual(ckpt["step"], 5)
        self.assertEqual(ckpt["model_config"]["n_embd"], 32)
        self.assertEqual(load_config(str(out / "config.yaml")).model.n_layer, 1)  # resolved config is saved

        result = self.train(out, "train.init_from=resume", "train.max_steps=9")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.log_steps(out), [0, 3, 5, 6, 8])  # resumed at step 6, appended to the log
        self.assertEqual(torch.load(out / "ckpt.pt", map_location="cpu")["step"], 8)

        result = self.train(out, "train.init_from=resume", "model.n_layer=2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model config differs", result.stderr)

    def test_scratch_run_does_not_overwrite(self):
        out = self.dir / "protected"
        self.assertEqual(self.train(out).returncode, 0)
        result = self.train(out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(self.train(out, "train.overwrite=true").returncode, 0)

    def test_architecture_and_optimizer_variants(self):
        variants = [
            ["model.pos_emb=sinusoidal", "model.tie_embeddings=false", "model.activation=relu", "model.bias=false"],
            ["optim.name=sgd", "optim.lr=0.05", "optim.schedule=linear"],
            ["optim.name=adam", "optim.schedule=constant", "optim.grad_clip=0"],
        ]
        for i, overrides in enumerate(variants):
            with self.subTest(overrides=overrides):
                result = self.train(self.dir / f"variant{i}", *overrides)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("[eval] step 5", result.stdout)

    def test_divergence_stops_cleanly(self):
        result = self.train(self.dir / "diverge", "optim.name=sgd", "optim.lr=1e6", "optim.grad_clip=0",
                            "optim.warmup_steps=1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("training diverged", result.stderr)

    def test_dry_run(self):
        out = self.dir / "dry"
        result = self.train(out, "--dry_run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("params", result.stdout)
        self.assertFalse(out.exists())  # nothing written


if __name__ == "__main__":
    unittest.main()
