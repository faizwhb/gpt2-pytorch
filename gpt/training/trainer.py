"""The training loop: AdamW/Adam/SGD, LR schedule, gradient accumulation, periodic eval, sampling, checkpoints."""

import csv
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from gpt.config import Config, save_config
from gpt.data import TokenLoader, load_tokenizer
from gpt.data.tokenizer import token_byte_lengths
from gpt.metrics import evaluate, perplexity
from gpt.model import GPT, GPTConfig
from gpt.training.checkpoint import load_checkpoint, save_checkpoint
from gpt.training.loss import lm_loss
from gpt.training.optim import build_optimizer, get_lr

LOG_COLUMNS = ["step", "tokens", "lr", "train_loss", "val_loss", "val_ppl", "val_bits_per_token",
               "val_bits_per_byte", "val_acc"]


class TrainingError(Exception):
    """A problem with the run's setup or a diverged run; the message says what to change."""


@torch.no_grad()
def sample_text(model: GPT, tokenizer, prompt: str, device: str, autocast_ctx, max_new_tokens: int = 150) -> str:
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], device=device)
    with autocast_ctx:
        out = model.generate(idx, max_new_tokens, temperature=0.8, top_k=50, eos_id=tokenizer.eos_token_id)
    model.train()
    return tokenizer.decode(out[0].tolist())


def train(cfg: Config):
    mc, oc, tc = cfg.model, cfg.optim, cfg.train
    out_dir = Path(tc.out_dir)
    ckpt_path = out_dir / "ckpt.pt"
    if tc.init_from == "scratch" and ckpt_path.exists() and not tc.overwrite:
        raise TrainingError(f"{ckpt_path} already exists. Pick another train.out_dir, resume with "
                            f"train.init_from=resume, or replace it with train.overwrite=true.")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    torch.manual_seed(tc.seed)

    device = tc.device
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()

    # data
    data_dir = Path(tc.data_dir)
    train_loader = TokenLoader(data_dir / "train.bin", tc.batch_size, mc.seq_len, device)
    val_loader = TokenLoader(data_dir / "val.bin", tc.batch_size, mc.seq_len, device)
    tokenizer = load_tokenizer()
    token_bytes = token_byte_lengths(tokenizer)  # for bits-per-byte

    # model + optimizer
    model = GPT(mc).to(device)
    optimizer = build_optimizer(model, oc)
    start_step, best_val = 0, float("inf")
    if tc.init_from == "resume":
        ckpt = load_checkpoint(ckpt_path, device)
        if GPTConfig(**ckpt["model_config"]) != mc:
            raise TrainingError(f"model config differs from the checkpoint's:\n  checkpoint: {ckpt['model_config']}\n"
                                f"  config:     {asdict(mc)}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, best_val = ckpt["step"] + 1, ckpt["best_val_loss"]

    tokens_per_step = tc.batch_size * tc.grad_accum_steps * mc.seq_len
    print(f"model: {model.num_params() / 1e6:.2f}M params | optimizer: {oc.name}, {oc.schedule} schedule")
    print(f"train tokens: {len(train_loader):,} | tokens/step: {tokens_per_step:,} | "
          f"total tokens: {tokens_per_step * tc.max_steps / 1e6:.0f}M ({tokens_per_step * tc.max_steps / len(train_loader):.2f} epochs)")

    log_path = out_dir / "log.csv"
    new_log = not (log_path.exists() and tc.init_from == "resume")
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(LOG_COLUMNS)

    max_grad_norm = oc.grad_clip if oc.grad_clip > 0 else float("inf")  # inf: measure the norm but don't clip
    model.train()
    try:
        for step in range(start_step, tc.max_steps):
            last_step = step == tc.max_steps - 1

            # --- eval + checkpoint ---
            if step % tc.eval_interval == 0 or last_step:
                train_m = evaluate(model, train_loader, tc.eval_batches, autocast_ctx)
                val_m = evaluate(model, val_loader, tc.eval_batches, autocast_ctx, token_bytes)
                print(f"[eval] step {step} | train loss {train_m['loss']:.4f} | val loss {val_m['loss']:.4f} "
                      f"| val ppl {val_m['ppl']:.2f} | val bits/byte {val_m['bits_per_byte']:.4f} | val acc {val_m['acc']:.3f}")
                log.writerow([step, step * tokens_per_step, get_lr(step, oc, tc.max_steps), train_m["loss"],
                              val_m["loss"], val_m["ppl"], val_m["bits_per_token"], val_m["bits_per_byte"], val_m["acc"]])
                log_file.flush()
                if step > start_step:
                    best_val = min(best_val, val_m["loss"])
                    save_checkpoint(ckpt_path, model, optimizer, step, cfg, best_val)

            if step % tc.sample_interval == 0 or last_step:
                print(f"[sample] {sample_text(model, tokenizer, tc.sample_prompt, device, autocast_ctx)!r}")

            # --- one optimizer step (with gradient accumulation) ---
            t0 = time.time()
            lr = get_lr(step, oc, tc.max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(tc.grad_accum_steps):
                x, y = train_loader.get_batch()
                with autocast_ctx:
                    loss = lm_loss(model(x), y) / tc.grad_accum_steps
                loss.backward()
                loss_accum += loss.item()
            if not math.isfinite(loss_accum):
                raise TrainingError(f"loss became {loss_accum} at step {step}: training diverged. "
                                    f"Try a lower optim.lr or enable gradient clipping (optim.grad_clip=1.0).")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            if step % tc.log_interval == 0:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.time() - t0
                print(f"step {step:6d} | loss {loss_accum:.4f} | ppl {perplexity(loss_accum):.2f} | lr {lr:.2e} "
                      f"| grad norm {grad_norm:.2f} | {dt * 1000:.0f} ms/step | {tokens_per_step / dt:,.0f} tok/s")
    finally:
        log_file.close()
