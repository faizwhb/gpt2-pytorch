"""Package-level checks: imports, consistency between modules, and compatibility with saved checkpoints."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch

from gpt.model.config import ACTIVATIONS
from gpt.model.mlp import ACTIVATION_LAYERS

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
    for p in (ROOT / "gpt").rglob("*.py")
)
TRAINED_CKPT = ROOT / "out" / "tiny" / "ckpt.pt"


class TestPackage(unittest.TestCase):
    def test_every_module_imports_on_its_own(self):
        """Importing any module first, in a fresh interpreter, must work (catches circular imports)."""
        for module in MODULES:
            with self.subTest(module):
                result = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=ROOT,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_activation_lists_agree(self):
        self.assertEqual(set(ACTIVATIONS), set(ACTIVATION_LAYERS))

    @unittest.skipUnless(TRAINED_CKPT.exists(), "no trained checkpoint at out/tiny/ckpt.pt")
    def test_trained_checkpoint_still_loads(self):
        """The checkpoint trained before the restructure must load into the current code and give sane predictions."""
        from gpt.inference import GPTInference

        inf = GPTInference.from_checkpoint(str(TRAINED_CKPT), device="cpu")
        ids = inf.encode("Once upon a time, there was a little girl named Lily.")
        _, summary = inf.teacher_forced(ids)
        self.assertLess(summary["loss"], 2.0)  # an untrained model would be ~10.8
        probs = inf.next_token_probs(inf.encode("Once upon a"))
        self.assertEqual(inf.decode([probs.argmax().item()]), " time")
        self.assertIsInstance(probs, torch.Tensor)


if __name__ == "__main__":
    unittest.main()
