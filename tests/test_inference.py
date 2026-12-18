import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from gpt.inference import GPTInference
from gpt.model import GPT
from tests.helpers import GPT2_VOCAB, small_config, tokenizer

TEXT = "Once upon a time, there was a little dog named Max. Max loved to play."


def make_inference(seq_len: int = 32) -> GPTInference:
    torch.manual_seed(0)
    return GPTInference(GPT(small_config(vocab_size=GPT2_VOCAB, seq_len=seq_len)), tokenizer(), device="cpu")


class TestInference(unittest.TestCase):
    def test_teacher_forced_matches_step_by_step(self):
        """One forward pass gives the same predictions as feeding each true prefix separately (causal mask)."""
        inf = make_inference()
        ids = inf.encode(TEXT)
        preds, summary = inf.teacher_forced(ids, top_k=3)
        self.assertEqual(len(preds), len(ids) - 1)
        for t, p in enumerate(preds):
            step_probs = inf.next_token_probs(ids[:t + 1])
            self.assertAlmostEqual(p.target_prob, step_probs[ids[t + 1]].item(), places=5)
            # an untrained model's ~50k probabilities are nearly tied, so float rounding between the two
            # forward passes can shift a low rank by a place or two
            expected_rank = int((step_probs > step_probs[ids[t + 1]]).sum()) + 1
            self.assertLessEqual(abs(p.target_rank - expected_rank), 2)
            self.assertEqual(p.top[0][0], inf.decode([step_probs.argmax().item()]))
        self.assertTrue(0 <= summary["top1_acc"] <= summary["top3_acc"] <= 1)

    def test_simulate_walks(self):
        inf = make_inference()
        ids = inf.encode(TEXT)
        steps, summary = inf.simulate(ids, prompt_len=4, max_steps=10)
        self.assertEqual(len(steps), 10)
        self.assertEqual([s.position for s in steps], list(range(4, 14)))
        self.assertEqual(summary["steps"], 10)

        # Until the free-running walk makes its first mistake both walks see the same prefix,
        # so their predictions are identical.
        for s in steps:
            if s.diverged:
                break
            self.assertEqual(s.free_pred, s.forced_pred)
            self.assertAlmostEqual(s.free_truth_prob, s.forced_truth_prob, places=5)

        first_miss = next((i for i, s in enumerate(steps) if not s.free_correct), None)
        self.assertEqual(summary["free_tokens_before_divergence"], 10 if first_miss is None else first_miss)
        self.assertEqual([s.diverged for s in steps], [first_miss is not None and i > first_miss for i in range(10)])
        self.assertAlmostEqual(summary["forced_top1_acc"], sum(s.forced_correct for s in steps) / 10)
        for s in steps:  # the true token is what the "truth" column shows
            self.assertEqual(s.truth, inf.decode([ids[s.position]]))

    def test_simulate_on_text_the_model_would_write(self):
        """If the ground truth IS the model's greedy output, the free-running walk never diverges."""
        inf = make_inference()
        prompt = inf.encode("Once upon a time")
        greedy = inf.model.generate(torch.tensor([prompt]), max_new_tokens=8, top_k=1)[0].tolist()
        steps, summary = inf.simulate(greedy, prompt_len=len(prompt), max_steps=8)
        self.assertEqual(summary["free_tokens_before_divergence"], 8)
        self.assertEqual(summary["free_matches"], 1.0)
        self.assertEqual(summary["forced_top1_acc"], 1.0)
        self.assertFalse(any(s.diverged for s in steps))

    def test_simulate_respects_context_length(self):
        inf = make_inference(seq_len=8)
        steps, _ = inf.simulate(inf.encode(TEXT), prompt_len=3, max_steps=100)
        self.assertEqual(len(steps), 6)  # positions 3..8: the teacher-forced pass can hold at most seq_len tokens

    def test_generate_returns_text_starting_with_prompt(self):
        inf = make_inference()
        self.assertTrue(inf.generate("Once upon a time", max_new_tokens=5).startswith("Once upon a time"))

    def test_from_checkpoint(self):
        inf = make_inference()
        ids = torch.tensor([inf.encode(TEXT)[:20]])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ckpt.pt"
            torch.save({"model": inf.model.state_dict(), "model_config": asdict(inf.model.config), "step": 7}, path)
            loaded = GPTInference.from_checkpoint(str(path), device="cpu")
        torch.testing.assert_close(loaded.model(ids), inf.model(ids))


if __name__ == "__main__":
    unittest.main()
