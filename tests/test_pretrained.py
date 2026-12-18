"""Our GPT must be architecturally identical to Hugging Face's GPT-2: same weights in, same logits out."""

import unittest

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import GPT2Config, GPT2LMHeadModel

from gpt.model.pretrained import convert_hf_state_dict, gpt_from_hf_model
from tests.helpers import tokenizer

GPT2_CACHED = isinstance(try_to_load_from_cache("gpt2", "model.safetensors"), str)


def small_hf_gpt2(**kw) -> GPT2LMHeadModel:
    """A randomly initialized HF GPT-2 small enough to build in milliseconds (no download)."""
    torch.manual_seed(0)
    config = GPT2Config(**{**dict(vocab_size=100, n_positions=32, n_embd=32, n_layer=2, n_head=2,
                                  resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0), **kw})
    return GPT2LMHeadModel(config).eval()


class TestConversion(unittest.TestCase):
    def test_random_hf_model_gives_identical_logits(self):
        hf = small_hf_gpt2()
        ours = gpt_from_hf_model(hf).eval()
        x = torch.randint(0, 100, (3, 32))
        with torch.no_grad():
            torch.testing.assert_close(ours(x), hf(x).logits, atol=1e-5, rtol=1e-5)

    def test_config_is_read_from_hf(self):
        ours = gpt_from_hf_model(small_hf_gpt2(n_layer=3, n_head=4, n_embd=64))
        c = ours.config
        self.assertEqual((c.n_layer, c.n_head, c.n_embd, c.seq_len, c.vocab_size), (3, 4, 64, 32, 100))
        self.assertIs(ours.lm_head.weight, ours.wte.weight)  # still tied after loading

    def test_conv1d_weights_are_transposed(self):
        hf = small_hf_gpt2()
        sd = convert_hf_state_dict(hf.state_dict())
        hf_w = hf.state_dict()["transformer.h.0.mlp.c_fc.weight"]  # Conv1D: (in, out) = (32, 128)
        self.assertEqual(tuple(hf_w.shape), (32, 128))
        torch.testing.assert_close(sd["blocks.0.mlp.c_fc.weight"], hf_w.t())  # Linear: (out, in)
        torch.testing.assert_close(sd["blocks.0.ln_1.weight"], hf.state_dict()["transformer.h.0.ln_1.weight"])

    def test_rejects_non_gpt2_activation(self):
        with self.assertRaises(AssertionError):
            gpt_from_hf_model(small_hf_gpt2(activation_function="relu"))


@unittest.skipUnless(GPT2_CACHED, "GPT-2 weights not downloaded yet (run scripts/check_hf_parity.py once)")
class TestRealGPT2(unittest.TestCase):
    def test_openai_gpt2_matches_hugging_face(self):
        hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
        ours = gpt_from_hf_model(hf).eval()
        self.assertEqual(ours.num_params(), hf.num_parameters())  # 124,439,808
        ids = torch.tensor([tokenizer().encode("Once upon a time, there was a little girl named Lily.")])
        with torch.no_grad():
            a, b = ours(ids), hf(ids).logits
        self.assertLess((a - b).abs().max().item(), 1e-3)
        self.assertTrue(torch.equal(a.argmax(-1), b.argmax(-1)))
        greedy = ours.generate(ids[:, :5], max_new_tokens=10, top_k=1)
        hf_greedy = hf.generate(ids[:, :5], attention_mask=torch.ones_like(ids[:, :5]), max_new_tokens=10,
                                do_sample=False, pad_token_id=50256)
        self.assertTrue(torch.equal(greedy, hf_greedy))


if __name__ == "__main__":
    unittest.main()
