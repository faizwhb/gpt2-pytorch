import math
import unittest

import torch

from gpt.training.loss import lm_loss
from gpt.model import GPT, GPTConfig
from gpt.model.embeddings import sinusoidal_table
from tests.helpers import small_config


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_output_shape(self):
        model = GPT(small_config())
        logits = model(torch.randint(0, 100, (3, 20)))
        self.assertEqual(logits.shape, (3, 20, 100))

    def test_causal(self):
        """Changing future tokens must not change the logits at earlier positions."""
        model = GPT(small_config()).eval()
        x = torch.randint(0, 100, (2, 20))
        x2 = x.clone()
        x2[:, 12:] = torch.randint(0, 100, (2, 8))
        a, b = model(x), model(x2)
        torch.testing.assert_close(a[:, :12], b[:, :12])
        self.assertFalse(torch.allclose(a[:, 12:], b[:, 12:]))

    def test_rejects_too_long_input(self):
        with self.assertRaises(AssertionError):
            GPT(small_config(seq_len=8))(torch.zeros(1, 9, dtype=torch.long))

    def test_init_loss_is_close_to_uniform(self):
        """With 0.02-std init, the untrained model predicts ~uniformly: loss ≈ ln(vocab)."""
        model = GPT(small_config(vocab_size=1000, n_embd=64))
        x = torch.randint(0, 1000, (4, 32))
        loss = lm_loss(model(x), torch.randint(0, 1000, (4, 32))).item()
        self.assertAlmostEqual(loss, math.log(1000), delta=0.1)

    def test_gpt2_small_param_count(self):
        self.assertEqual(round(GPT(GPTConfig()).num_params() / 1e6, 2), 124.44)

    def test_overfits_one_batch(self):
        model = GPT(small_config(seq_len=16))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        batch = torch.randint(0, 100, (4, 17))
        x, y = batch[:, :-1], batch[:, 1:]
        for _ in range(150):
            loss = lm_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.1)

    def test_weight_tying(self):
        tied = GPT(small_config())
        untied = GPT(small_config(tie_embeddings=False))
        self.assertIs(tied.lm_head.weight, tied.wte.weight)
        self.assertIsNot(untied.lm_head.weight, untied.wte.weight)
        self.assertEqual(untied.num_params() - tied.num_params(), 100 * 32)  # one extra vocab x n_embd matrix

    def test_learned_vs_sinusoidal_positions(self):
        learned = GPT(small_config())
        sinus = GPT(small_config(pos_emb="sinusoidal"))
        self.assertIn("wpe.weight", learned.state_dict())
        self.assertNotIn("wpe.weight", sinus.state_dict())  # fixed table: not a parameter, not saved
        self.assertEqual(learned.num_params() - sinus.num_params(), 32 * 32)  # seq_len x n_embd
        self.assertEqual(sinus(torch.randint(0, 100, (2, 10))).shape, (2, 10, 100))

    def test_sinusoidal_table(self):
        table = sinusoidal_table(64, 16)
        self.assertEqual(table.shape, (64, 16))
        self.assertLessEqual(table.abs().max().item(), 1.0)
        torch.testing.assert_close(table[0, 0::2], torch.zeros(8))  # sin(0) = 0
        torch.testing.assert_close(table[0, 1::2], torch.ones(8))  # cos(0) = 1
        self.assertEqual(len({tuple(row.tolist()) for row in table}), 64)  # every position is distinct

    def test_architecture_options(self):
        model = GPT(small_config(activation="relu", bias=False, mlp_ratio=2))
        self.assertIsInstance(model.blocks[0].mlp.act, torch.nn.ReLU)
        self.assertEqual(model.blocks[0].mlp.c_fc.out_features, 64)
        self.assertFalse(any(name.endswith("bias") for name, _ in model.named_parameters()))
        self.assertEqual(model(torch.randint(0, 100, (1, 5))).shape, (1, 5, 100))

    def test_invalid_config(self):
        for bad in (dict(n_head=3), dict(activation="swish"), dict(pos_emb="rope"), dict(pos_emb="sinusoidal", n_embd=33, n_head=1)):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                small_config(**bad)

    def test_old_checkpoint_config_still_valid(self):
        """Checkpoints from before the extra options only store these six fields; the defaults must be vanilla GPT-2."""
        old = {"seq_len": 256, "vocab_size": 50257, "n_layer": 6, "n_head": 6, "n_embd": 384, "dropout": 0.0}
        cfg = GPTConfig(**old)
        self.assertEqual((cfg.mlp_ratio, cfg.activation, cfg.bias, cfg.tie_embeddings, cfg.pos_emb),
                         (4, "gelu", True, True, "learned"))

    def test_generate(self):
        model = GPT(small_config()).eval()
        idx = torch.randint(0, 100, (2, 5))
        out = model.generate(idx, max_new_tokens=7, top_k=10)
        self.assertEqual(out.shape, (2, 12))
        torch.testing.assert_close(out[:, :5], idx)  # the prompt is kept
        # top_k=1 is greedy: each new token is the argmax of the logits for the prefix before it
        greedy = model.generate(idx, max_new_tokens=3, top_k=1)
        for t in range(5, 8):
            torch.testing.assert_close(greedy[:, t], model(greedy[:, :t])[:, -1].argmax(-1))

    def test_generate_crops_to_seq_len(self):
        model = GPT(small_config(seq_len=8)).eval()
        out = model.generate(torch.randint(0, 100, (1, 8)), max_new_tokens=5)
        self.assertEqual(out.shape, (1, 13))


if __name__ == "__main__":
    unittest.main()
