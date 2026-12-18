"""Inference: load a trained checkpoint, generate text, and inspect next-token predictions."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from gpt.data import load_tokenizer
from gpt.model import GPT
from gpt.training.checkpoint import load_checkpoint, model_from_checkpoint


@dataclass
class TokenPrediction:
    position: int
    target: str  # ground-truth next token
    target_prob: float  # probability the model gave the ground-truth token
    target_rank: int  # 1 = the model's top choice
    top: list[tuple[str, float]]  # model's top-k (token, prob)


@dataclass
class SimulationStep:
    position: int  # index (in the ground-truth sequence) of the token being predicted
    truth: str  # ground-truth token at this position
    # teacher-forced: the model sees the TRUE prefix ids[:position]
    forced_pred: str  # its top-1 guess
    forced_pred_prob: float
    forced_truth_prob: float  # probability it gave the true token
    forced_correct: bool
    # free-running: the model sees the prompt followed by ITS OWN earlier outputs
    free_pred: str  # the token it chose (greedy or sampled)
    free_pred_prob: float
    free_truth_prob: float  # probability it gave the true token, given its own (possibly wrong) prefix
    free_correct: bool
    diverged: bool  # True once the free-running prefix no longer matches the ground truth


class GPTInference:
    def __init__(self, model: GPT, tokenizer, device: str = "cuda"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.seq_len = model.config.seq_len

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda") -> "GPTInference":
        """Load a training checkpoint, or OpenAI's GPT-2 with "hf:gpt2" (also hf:gpt2-medium / -large / -xl)."""
        if str(path).startswith("hf:"):
            return cls.from_hf(str(path)[3:], device)
        ckpt = load_checkpoint(path, device)
        model = model_from_checkpoint(ckpt)
        print(f"loaded {path} (step {ckpt['step']}, {model.num_params() / 1e6:.1f}M params)")
        return cls(model, load_tokenizer(), device)

    @classmethod
    def from_hf(cls, name: str = "gpt2", device: str = "cuda") -> "GPTInference":
        """OpenAI's pretrained GPT-2 weights loaded into our GPT class (see gpt/model/pretrained.py)."""
        from gpt.model.pretrained import load_hf_gpt2

        model = load_hf_gpt2(name)
        print(f"loaded {name} from Hugging Face ({model.num_params() / 1e6:.1f}M params)")
        return cls(model, load_tokenizer(), device)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    @torch.no_grad()
    def next_token_probs(self, ids: list[int]) -> torch.Tensor:
        """(vocab_size,) probability distribution over the token that follows ids."""
        idx = torch.tensor([ids[-self.seq_len:]], device=self.device)
        return F.softmax(self.model(idx)[0, -1], dim=-1)

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8, top_k: int | None = 50) -> str:
        idx = torch.tensor([self.encode(prompt)], device=self.device)
        out = self.model.generate(idx, max_new_tokens, temperature, top_k, eos_id=self.tokenizer.eos_token_id)
        return self.decode(out[0].tolist())

    @torch.no_grad()
    def teacher_forced(self, ids: list[int], top_k: int = 5) -> tuple[list[TokenPrediction], dict]:
        """Walk through a ground-truth sequence; at each position predict the next token from the true prefix.

        A single forward pass is enough: thanks to the causal mask, the logits at position t only depend on
        ids[0..t], which is exactly "feed the true prefix, predict the next token", done for every t at once.
        """
        ids = ids[:self.seq_len + 1]
        x = torch.tensor([ids[:-1]], device=self.device)
        y = torch.tensor(ids[1:], device=self.device)
        probs = F.softmax(self.model(x)[0], dim=-1)  # (T, V)

        target_probs = probs[torch.arange(len(y)), y]  # (T,)
        ranks = (probs > target_probs[:, None]).sum(dim=-1) + 1  # how many tokens beat the target
        top_p, top_i = probs.topk(top_k, dim=-1)

        preds = [
            TokenPrediction(
                position=t,
                target=self.decode([y[t].item()]),
                target_prob=target_probs[t].item(),
                target_rank=ranks[t].item(),
                top=[(self.decode([i]), p) for i, p in zip(top_i[t].tolist(), top_p[t].tolist())],
            )
            for t in range(len(y))
        ]
        loss = -target_probs.log().mean().item()
        summary = {
            "tokens": len(y),
            "loss": loss,
            "ppl": math.exp(loss),
            "top1_acc": (ranks == 1).float().mean().item(),
            f"top{top_k}_acc": (ranks <= top_k).float().mean().item(),
        }
        return preds, summary

    @torch.no_grad()
    def simulate(self, ids: list[int], prompt_len: int, max_steps: int, temperature: float = 0.0,
                 top_k: int | None = None) -> tuple[list[SimulationStep], dict]:
        """Run a teacher-forced walk and a free-running walk over the same ground-truth sequence.

        Both start from the true prompt ids[:prompt_len]. For each later position t:
        - teacher-forced: predict ids[t] from the true prefix ids[:t]
        - free-running:   predict position t from the prompt + the model's own earlier choices
        temperature=0 means greedy (always take the most likely token); >0 samples.
        """
        prompt_len = max(1, min(prompt_len, len(ids) - 1))
        steps = min(max_steps, len(ids) - prompt_len, self.seq_len + 1 - prompt_len)
        truth = ids[:prompt_len + steps]

        # Teacher-forced: one forward pass; row t-1 of probs is the distribution for position t
        forced_probs = F.softmax(self.model(torch.tensor([truth[:-1]], device=self.device))[0], dim=-1)

        # Free-running: one forward pass per step, feeding back the model's own choices
        context = list(truth[:prompt_len])
        result, diverged = [], False
        forced_hits, free_hits, first_miss = 0, 0, None
        for i in range(steps):
            t = prompt_len + i
            free_probs = self.next_token_probs(context)
            if temperature == 0:
                choice = free_probs.argmax().item()
            else:
                logits = free_probs.log() / temperature
                if top_k is not None:
                    kth = logits.topk(top_k).values[-1]
                    logits[logits < kth] = float("-inf")
                choice = torch.multinomial(F.softmax(logits, dim=-1), 1).item()

            fp = forced_probs[t - 1]
            forced_choice = fp.argmax().item()
            result.append(SimulationStep(
                position=t,
                truth=self.decode([truth[t]]),
                forced_pred=self.decode([forced_choice]),
                forced_pred_prob=fp[forced_choice].item(),
                forced_truth_prob=fp[truth[t]].item(),
                forced_correct=forced_choice == truth[t],
                free_pred=self.decode([choice]),
                free_pred_prob=free_probs[choice].item(),
                free_truth_prob=free_probs[truth[t]].item(),
                free_correct=choice == truth[t],
                diverged=diverged,
            ))
            forced_hits += forced_choice == truth[t]
            free_hits += choice == truth[t]
            if choice != truth[t] and first_miss is None:
                first_miss = i
            diverged = first_miss is not None
            context.append(choice)

        n = len(result)
        forced_loss = -sum(math.log(max(s.forced_truth_prob, 1e-12)) for s in result) / n
        summary = {
            "steps": n,
            "forced_top1_acc": forced_hits / n,
            "forced_loss": forced_loss,
            "forced_ppl": math.exp(forced_loss),
            "free_matches": free_hits / n,  # position-by-position agreement with the ground truth
            "free_tokens_before_divergence": n if first_miss is None else first_miss,
        }
        return result, summary
