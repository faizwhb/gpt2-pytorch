import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

from gpt.data import TokenLoader, random_story
from gpt.data.prepare import _iter_stories, _write_bin
from tests.helpers import EOS_ID, write_tokens


class TestData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_iter_stories_splits_on_eos(self):
        path = self.dir / "stories.txt"
        path.write_text("first line\nsecond line\n<|endoftext|>\nshort<|endoftext|>next\n"
                        "<|endoftext|>\n<|endoftext|>\nlast, without EOS\n", encoding="utf-8")
        stories = [row["text"] for row in _iter_stories(str(path))]
        self.assertEqual(stories, ["first line\nsecond line", "short", "next", "last, without EOS"])

    def test_write_bin_concatenates_in_order(self):
        """Including datasets with fewer rows than chunks."""
        tokenized = Dataset.from_dict({"ids": [[1, 2, EOS_ID], [3, EOS_ID]], "len": [3, 2]})
        n = _write_bin(tokenized, self.dir / "x.bin")
        self.assertEqual(n, 5)
        self.assertEqual(np.fromfile(self.dir / "x.bin", dtype=np.uint16).tolist(), [1, 2, EOS_ID, 3, EOS_ID])

    def test_token_loader(self):
        path = write_tokens(self.dir / "t.bin", np.arange(1000) % 60000)
        loader = TokenLoader(path, batch_size=4, seq_len=16)
        self.assertEqual(len(loader), 1000)
        x, y = loader.get_batch()
        self.assertEqual((x.shape, y.shape), ((4, 16), (4, 16)))
        self.assertEqual(x.dtype, torch.int64)
        torch.testing.assert_close(y, x + 1)  # tokens are 0, 1, 2, ... so the target is the next number
        torch.testing.assert_close(x[:, 1:], y[:, :-1])  # y is x shifted left by one

    def test_token_loader_stays_in_bounds(self):
        path = write_tokens(self.dir / "t.bin", np.arange(20))
        loader = TokenLoader(path, batch_size=64, seq_len=16)
        for _ in range(20):
            x, y = loader.get_batch()
            self.assertEqual(x.shape, (64, 16))
            self.assertLess(y.max().item(), 20)

    def test_random_story(self):
        ids = [9, 9, EOS_ID, 1, 2, 3, EOS_ID, 4, 5, EOS_ID, 6, 7, 8, 8, EOS_ID]  # token files end with EOS
        path = write_tokens(self.dir / "v.bin", ids)
        stories = {tuple(random_story(path, EOS_ID, max_tokens=3, seed=s)) for s in range(30)}
        # every pick starts right after an EOS, and stops at the story's EOS or after max_tokens
        self.assertTrue(stories <= {(1, 2, 3), (4, 5, EOS_ID), (6, 7, 8)})
        self.assertGreater(len(stories), 1)
        self.assertEqual(random_story(path, EOS_ID, 3, seed=1), random_story(path, EOS_ID, 3, seed=1))
        self.assertEqual(random_story(path, EOS_ID, max_tokens=5, seed=0)[-1], EOS_ID)


if __name__ == "__main__":
    unittest.main()
