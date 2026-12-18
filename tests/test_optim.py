import unittest

import torch

from gpt.config import OptimConfig
from gpt.model import GPT
from gpt.training.optim import build_optimizer, get_lr
from tests.helpers import small_config


class TestSchedule(unittest.TestCase):
    def cfg(self, **kw):
        return OptimConfig(**{**dict(lr=1.0, min_lr=0.1, warmup_steps=10), **kw})

    def test_warmup(self):
        cfg = self.cfg()
        self.assertAlmostEqual(get_lr(0, cfg, 110), 0.1)  # (step + 1) / warmup * lr
        self.assertAlmostEqual(get_lr(9, cfg, 110), 1.0)

    def test_cosine(self):
        cfg = self.cfg(schedule="cosine")
        self.assertAlmostEqual(get_lr(10, cfg, 110), 1.0)
        self.assertAlmostEqual(get_lr(60, cfg, 110), 0.55)  # halfway: (lr + min_lr) / 2
        self.assertAlmostEqual(get_lr(110, cfg, 110), 0.1)
        self.assertAlmostEqual(get_lr(500, cfg, 110), 0.1)  # stays at min_lr past the end
        lrs = [get_lr(s, cfg, 110) for s in range(10, 111)]
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))  # never increases after warmup

    def test_linear(self):
        cfg = self.cfg(schedule="linear")
        self.assertAlmostEqual(get_lr(35, cfg, 110), 1.0 - 0.25 * 0.9)
        self.assertAlmostEqual(get_lr(110, cfg, 110), 0.1)

    def test_constant(self):
        cfg = self.cfg(schedule="constant")
        self.assertEqual({get_lr(s, cfg, 110) for s in range(10, 200)}, {1.0})


class TestOptimizer(unittest.TestCase):
    def test_each_optimizer(self):
        model = GPT(small_config())
        expected = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}
        for name, cls in expected.items():
            with self.subTest(name):
                self.assertIsInstance(build_optimizer(model, OptimConfig(name=name)), cls)

    def test_settings_are_passed_through(self):
        model = GPT(small_config())
        adamw = build_optimizer(model, OptimConfig(name="adamw", lr=0.01, beta1=0.8, beta2=0.9, eps=1e-6))
        self.assertEqual(adamw.defaults["betas"], (0.8, 0.9))
        self.assertEqual((adamw.defaults["lr"], adamw.defaults["eps"]), (0.01, 1e-6))
        sgd = build_optimizer(model, OptimConfig(name="sgd", momentum=0.5))
        self.assertEqual(sgd.defaults["momentum"], 0.5)

    def test_weight_decay_only_on_matrices(self):
        model = GPT(small_config())
        decay, no_decay = build_optimizer(model, OptimConfig(weight_decay=0.1)).param_groups
        self.assertEqual((decay["weight_decay"], no_decay["weight_decay"]), (0.1, 0.0))
        self.assertTrue(all(p.dim() >= 2 for p in decay["params"]))  # linear weights, embeddings
        self.assertTrue(all(p.dim() == 1 for p in no_decay["params"]))  # biases, LayerNorm
        self.assertEqual(sum(p.numel() for g in (decay, no_decay) for p in g["params"]), model.num_params())


if __name__ == "__main__":
    unittest.main()
