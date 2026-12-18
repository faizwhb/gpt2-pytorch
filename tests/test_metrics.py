import math
import unittest

import torch

from gpt.training.loss import lm_loss
from gpt.data.tokenizer import token_byte_lengths
from gpt.metrics import bits_per_token, evaluate, perplexity, token_accuracy
from gpt.model import GPT
from tests.helpers import EOS_ID, small_config, tokenizer


class FixedLoader:
    """Stands in for TokenLoader: always returns the same batch."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def get_batch(self):
        return self.x, self.y


class TestMetrics(unittest.TestCase):
    def test_simple_conversions(self):
        self.assertEqual(perplexity(0.0), 1.0)
        self.assertAlmostEqual(perplexity(math.log(50)), 50)
        self.assertAlmostEqual(bits_per_token(math.log(2)), 1.0)
        self.assertEqual(perplexity(1e6), float("inf"))  # a diverged loss must not crash logging

    def test_token_accuracy(self):
        logits = torch.tensor([[[0.0, 5.0], [5.0, 0.0], [5.0, 0.0]]])  # predicts 1, 0, 0
        self.assertAlmostEqual(token_accuracy(logits, torch.tensor([[1, 0, 1]])), 2 / 3)

    def test_token_byte_lengths_match_utf8(self):
        tok = tokenizer()
        lengths = token_byte_lengths(tok)
        self.assertEqual(len(lengths), 50257)
        self.assertEqual(lengths[EOS_ID].item(), 1)  # special token counted as one separator byte
        for text in ["Once upon a time", " émojis 🙂 and 中文", "tabs\tand\n\nnewlines"]:
            with self.subTest(text=text):
                self.assertEqual(lengths[tok.encode(text)].sum().item(), len(text.encode("utf-8")))

    def test_evaluate(self):
        torch.manual_seed(0)
        model = GPT(small_config()).train()
        x, y = torch.randint(0, 100, (4, 16)), torch.randint(0, 100, (4, 16))
        token_bytes = torch.randint(1, 5, (100,))
        m = evaluate(model, FixedLoader(x, y), num_batches=3, token_bytes=token_bytes)

        with torch.no_grad():
            expected_loss = lm_loss(model(x), y).item()
        self.assertAlmostEqual(m["loss"], expected_loss, places=5)
        self.assertAlmostEqual(m["ppl"], math.exp(m["loss"]), places=4)
        self.assertAlmostEqual(m["bits_per_token"], m["loss"] / math.log(2), places=6)
        nats = m["loss"] * y.numel()
        self.assertAlmostEqual(m["bits_per_byte"], nats / (math.log(2) * token_bytes[y].sum().item()), places=5)
        self.assertTrue(0.0 <= m["acc"] <= 1.0)
        self.assertTrue(model.training)  # evaluate() puts the model back in training mode

    def test_evaluate_without_token_bytes(self):
        model = GPT(small_config())
        x = torch.randint(0, 100, (2, 8))
        self.assertNotIn("bits_per_byte", evaluate(model, FixedLoader(x, x), num_batches=1))


if __name__ == "__main__":
    unittest.main()
