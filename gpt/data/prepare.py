"""Data preparation: download TinyStories V2, tokenize it with Hugging Face, write flat uint16 token files."""

import os
from pathlib import Path

import numpy as np

from gpt.data.tokenizer import EOS_TEXT, load_tokenizer

TINYSTORIES_FILES = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "val": "TinyStoriesV2-GPT4-valid.txt",
}


def _iter_stories(path: str):
    """Stream stories from a text file where stories are separated by <|endoftext|>."""
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            *finished, rest = line.split(EOS_TEXT)
            for part in finished:
                story = "".join(buf + [part]).strip()
                if story:
                    yield {"text": story}
                buf = []
            buf.append(rest)
    story = "".join(buf).strip()
    if story:
        yield {"text": story}


def _write_bin(tokenized, path: Path, num_chunks: int = 64):
    """Concatenate the 'ids' column of a tokenized HF Dataset into one flat uint16 file."""
    total = int(np.sum(tokenized["len"], dtype=np.int64))
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
    offset = 0
    num_chunks = max(1, min(num_chunks, len(tokenized)))  # no empty chunks for small datasets
    for i in range(num_chunks):
        chunk = tokenized.shard(num_shards=num_chunks, index=i, contiguous=True).with_format("numpy")
        ids = np.concatenate(chunk["ids"])
        arr[offset:offset + len(ids)] = ids
        offset += len(ids)
    arr.flush()
    return total


def prepare_tinystories(out_dir: str, num_proc: int = 8):
    """Download TinyStories V2, tokenize with GPT-2 BPE, write train.bin / val.bin.

    Each story is followed by the EOS token, so the model learns where stories end.
    """
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # we parallelize with num_proc instead
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    eos_id = tok.eos_token_id

    def tokenize(batch):
        ids = [x + [eos_id] for x in tok(batch["text"])["input_ids"]]
        return {"ids": ids, "len": [len(x) for x in ids]}

    for split, fname in TINYSTORIES_FILES.items():
        path = hf_hub_download("roneneldan/TinyStories", fname, repo_type="dataset")
        # from_generator writes to an on-disk Arrow cache, so the 2 GB of text never sits in RAM
        ds = Dataset.from_generator(_iter_stories, gen_kwargs={"path": path})
        tokenized = ds.map(tokenize, batched=True, num_proc=num_proc, remove_columns=["text"],
                           desc=f"tokenizing {split}")
        n_tokens = _write_bin(tokenized, out / f"{split}.bin")
        print(f"{split}: {len(ds):,} stories, {n_tokens:,} tokens -> {out / f'{split}.bin'}")
