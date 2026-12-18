import tempfile
import unittest
from pathlib import Path

from gpt.config import Config, OptimConfig, TrainConfig, load_config, resolve_config_path, save_config
from gpt.model import GPT, GPTConfig


class TestConfig(unittest.TestCase):
    def test_tiny_config_matches_the_trained_model(self):
        cfg = load_config("tiny")
        self.assertEqual(cfg.model, GPTConfig(seq_len=256, n_layer=6, n_head=6, n_embd=384))
        self.assertEqual(round(GPT(cfg.model).num_params() / 1e6, 2), 30.04)
        self.assertEqual((cfg.optim.lr, cfg.optim.min_lr), (1e-3, 1e-4))
        self.assertEqual(cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.model.seq_len, 32_768)

    def test_gpt2_config(self):
        cfg = load_config("gpt2")
        self.assertEqual((cfg.model.n_layer, cfg.model.n_head, cfg.model.n_embd), (12, 12, 768))
        self.assertEqual(cfg.optim.lr, 6e-4)
        self.assertEqual(cfg.train.out_dir, "out/gpt2")
        self.assertEqual(cfg.model.activation, "gelu")  # unlisted options fall back to defaults

    def test_no_file_gives_defaults(self):
        self.assertEqual(load_config(), Config())

    def test_overrides_are_typed(self):
        cfg = load_config("tiny", ["model.n_layer=8", "optim.lr=3e-4", "model.bias=false",
                                   "optim.name=sgd", "train.sample_prompt=Hello there"])
        self.assertEqual(cfg.model.n_layer, 8)
        self.assertEqual(cfg.optim.lr, 3e-4)
        self.assertIsInstance(cfg.optim.lr, float)
        self.assertIs(cfg.model.bias, False)
        self.assertEqual(cfg.optim.name, "sgd")
        self.assertEqual(cfg.train.sample_prompt, "Hello there")

    def test_scientific_notation_in_yaml(self):
        """PyYAML reads `1e-3` (no dot) as a string; it must still become a float."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.yaml"
            path.write_text("optim:\n  lr: 1e-3\n  warmup_steps: 100\n")
            cfg = load_config(str(path))
        self.assertEqual(cfg.optim.lr, 1e-3)
        self.assertEqual(cfg.optim.warmup_steps, 100)

    def test_save_and_reload(self):
        cfg = load_config("tiny", ["model.pos_emb=sinusoidal", "optim.schedule=linear"])
        with tempfile.TemporaryDirectory() as d:
            save_config(cfg, Path(d) / "config.yaml")
            self.assertEqual(load_config(str(Path(d) / "config.yaml")), cfg)

    def test_errors(self):
        cases = {
            "unknown key": (["model.n_layers=8"], ValueError),
            "unknown section": (["optimizer.lr=1"], ValueError),
            "no section": (["n_layer=8"], ValueError),
            "no value": (["model.n_layer"], ValueError),
            "wrong type": (["model.n_layer=abc"], ValueError),
            "float for int": (["model.n_layer=2.5"], ValueError),
            "int for bool": (["model.bias=1"], ValueError),
            "bad optimizer": (["optim.name=lion"], AssertionError),
            "bad schedule": (["optim.schedule=step"], AssertionError),
            "bad init_from": (["train.init_from=pretrained"], AssertionError),
            "heads don't divide width": (["model.n_head=5"], AssertionError),
        }
        for name, (overrides, error) in cases.items():
            with self.subTest(name), self.assertRaises(error):
                load_config("tiny", overrides)

    def test_resolve_config_path(self):
        self.assertEqual(resolve_config_path("tiny").name, "tiny.yaml")
        with self.assertRaises(FileNotFoundError):
            resolve_config_path("does_not_exist")

    def test_dataclass_defaults_are_valid(self):
        OptimConfig()
        TrainConfig()


if __name__ == "__main__":
    unittest.main()
