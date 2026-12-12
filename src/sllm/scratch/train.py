"""Pretrain a from-scratch GPT on a token stream (CPU-friendly)."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from sllm.scratch.model import (
    GPT,
    generate,
    load_checkpoint,
    profile_config,
    save_checkpoint,
)
from sllm.scratch.output import safe_text
from sllm.scratch.tokenizer import load_tokenizer


def get_batch(
    data: np.ndarray | np.memmap,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(data) <= block_size:
        raise ValueError(
            f"Corpus has {len(data)} tokens, needs more than block_size={block_size}"
        )
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack(
        [
            torch.from_numpy(np.asarray(data[i : i + block_size], dtype=np.int64))
            for i in starts.tolist()
        ]
    )
    y = torch.stack(
        [
            torch.from_numpy(np.asarray(data[i + 1 : i + 1 + block_size], dtype=np.int64))
            for i in starts.tolist()
        ]
    )
    return x.to(device), y.to(device)


def train_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    train_data: np.ndarray,
    batch_size: int,
    grad_accum: int,
    grad_clip: float,
    device: torch.device,
) -> float:
    """One full optimizer step, also used by the CPU calibration script."""
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for _ in range(grad_accum):
        x, y = get_batch(train_data, model.config.block_size, batch_size, device)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("Model did not return a loss")
        (loss / grad_accum).backward()
        step_loss += float(loss.detach()) / grad_accum

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return step_loss


def learning_rate_at(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_ratio: float = 0.1,
) -> float:
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: np.ndarray | np.memmap,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, y)
        if loss is not None:
            losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def _log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def train_scratch(
    data_dir: str | Path,
    out_path: str | Path,
    profile: str = "small",
    n_layer: int | None = None,
    n_head: int | None = None,
    n_embd: int | None = None,
    block_size: int = 256,
    dropout: float | None = None,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 3e-4,
    epochs: float = 1.0,
    max_steps: int = 0,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 200,
    eval_iters: int = 20,
    log_interval: int = 10,
    save_interval: int = 500,
    threads: int = 6,
    device: str | None = None,
    seed: int = 1337,
    resume: str | Path | None = None,
    sample_every: int = 0,
    sample_prompt: str = "def ",
    init_from: str | Path | None = None,
) -> dict:
    if init_from and resume:
        raise ValueError("Choose one of init_from and resume")
    if init_from:
        target = Path(out_path)
        outputs = [target] + [
            target.with_name(f"{target.stem}-{tag}.pt") for tag in ("best", "latest")
        ]
        if Path(init_from).resolve() in {p.resolve() for p in outputs}:
            raise ValueError("Use a new output stem; do not overwrite the scratch base")
    data_path = Path(data_dir)
    meta = json.loads((data_path / "meta.json").read_text(encoding="utf-8"))
    corpus_tokenizer = load_tokenizer(
        data_path / meta.get("tokenizer_file", "tokenizer.json")
    )
    tokenizer = corpus_tokenizer
    train_data = np.memmap(data_path / "train.bin", dtype=np.uint16, mode="r")
    val_path = data_path / "val.bin"
    if not val_path.exists() or not val_path.stat().st_size:
        raise ValueError("Missing val.bin: provide held-out validation data, not training data")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")

    torch.set_num_threads(max(1, min(threads, os.cpu_count() or 1)))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    origin = init_from or resume
    if origin:
        model, checkpoint_tokenizer, payload = load_checkpoint(origin, device=device_obj)
        if checkpoint_tokenizer.to_dict() != corpus_tokenizer.to_dict():
            raise ValueError(
                f"Checkpoint tokenizer does not match {data_path / 'tokenizer.json'}. "
                "Rebuild the corpus the same way or resume the matching corpus."
            )
        tokenizer = checkpoint_tokenizer
        config = model.config
        if init_from:
            if payload.get("stage") != "pretrain":
                raise ValueError("--init-from expects your own scratch pretraining checkpoint")
            start_step = 0
            del payload  # New optimizer, LR schedule, counters and validation baseline.
            print(f"Initialized from {init_from}; starting a new pretraining run")
        else:
            start_step = int(payload.get("step", 0))
            print(f"Resumed {resume} at step {start_step}")
    else:
        config = profile_config(profile, tokenizer.vocab_size, block_size)
        overrides = {
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "dropout": dropout,
        }
        config = replace(
            config, **{key: value for key, value in overrides.items() if value is not None}
        )
        model = GPT(config).to(device_obj)
        start_step = 0

    if min(len(train_data), len(val_data)) <= config.block_size:
        raise ValueError(f"Both splits need more than {config.block_size} tokens")
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Checkpoint vocab {config.vocab_size} does not match corpus "
            f"vocab {tokenizer.vocab_size}. Resume a matching checkpoint."
        )
    if config.block_size != block_size:
        print(
            f"Using checkpoint block_size={config.block_size} instead of {block_size}"
        )

    tokens_per_step = batch_size * grad_accum * config.block_size
    steps_per_epoch = max(1, len(train_data) // tokens_per_step)
    total_steps = (
        max(1, max_steps)
        if max_steps > 0
        else max(1, int(steps_per_epoch * epochs))
    )
    if start_step >= total_steps:
        raise ValueError("Resume requires a total step target larger than the checkpoint step")
    warmup_steps = min(warmup_steps, max(1, total_steps // 10))
    optimizer = model.configure_optimizers(
        weight_decay=weight_decay,
        learning_rate=lr,
        device_type=device_obj.type,
    )
    best_val = float("inf")
    previous_tokens = 0
    if resume:
        extra = payload.get("extra", {})
        if "optimizer" in extra:
            optimizer.load_state_dict(extra["optimizer"])
        if "cpu_rng" in extra:
            torch.set_rng_state(extra["cpu_rng"])
        if payload.get("val_loss") is not None:
            best_val = payload["val_loss"]
        previous_tokens = extra.get("tokens_seen", start_step * tokens_per_step)
        del payload, extra  # Release duplicate weights before the first batch.

    tokens_seen = previous_tokens

    def training_state() -> dict:
        return {
            "optimizer": optimizer.state_dict(),
            "tokens_seen": tokens_seen,
            "cpu_rng": torch.get_rng_state(),
        }

    print(
        f"Model: {model.num_parameters():,} params "
        f"(non-embedding {model.num_parameters(non_embedding=True):,}) | "
        f"layers={config.n_layer} heads={config.n_head} dim={config.n_embd} "
        f"block={config.block_size}"
    )
    print(
        f"Data: {len(train_data):,} train tokens, {len(val_data):,} val tokens | "
        f"tokens/step={tokens_per_step:,} | total steps={total_steps:,} | "
        f"device={device_obj.type}"
    )

    log_path = Path(out_path).with_suffix(".log.jsonl")
    started = time.perf_counter()
    model.train()
    running_loss = 0.0
    running_count = 0

    for step in range(start_step, total_steps):
        current_lr = learning_rate_at(
            step, total_steps, lr, warmup_steps, min_lr_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        step_loss = train_step(
            model, optimizer, train_data, batch_size, grad_accum, grad_clip, device_obj
        )
        completed = step + 1
        running_loss += step_loss
        running_count += 1
        session_tokens = (completed - start_step) * tokens_per_step
        tokens_seen = previous_tokens + session_tokens
        elapsed = time.perf_counter() - started
        rate = session_tokens / max(elapsed, 1e-9)

        if completed % log_interval == 0:
            average = running_loss / max(1, running_count)
            remaining = max(0, total_steps - completed) * tokens_per_step
            eta = remaining / max(rate, 1e-9)
            print(
                f"step {completed}/{total_steps} | loss {average:.4f} | "
                f"lr {current_lr:.2e} | {rate:,.0f} tok/s | "
                f"ETA {eta / 60:.1f} min"
            )
            running_loss = 0.0
            running_count = 0

        if completed % eval_interval == 0 or completed == total_steps:
            val_loss = estimate_loss(
                model,
                val_data,
                config.block_size,
                batch_size,
                eval_iters,
                device_obj,
            )
            print(
                f"  eval step {completed}: val loss {val_loss:.4f}"
            )
            _log(
                log_path,
                {
                    "ts": time.time(),
                    "step": completed,
                    "train_loss": step_loss,
                    "val_loss": val_loss,
                    "lr": current_lr,
                    "tokens_seen": tokens_seen,
                    "tokens_per_second": round(rate),
                },
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    Path(out_path).with_name(Path(out_path).stem + "-best.pt"),
                    model,
                    tokenizer,
                    completed,
                    val_loss,
                    stage="pretrain",
                    extra=training_state(),
                )

        if completed % save_interval == 0 and completed != total_steps:
            save_checkpoint(
                Path(out_path).with_name(Path(out_path).stem + "-latest.pt"),
                model,
                tokenizer,
                completed,
                best_val if best_val != float("inf") else None,
                stage="pretrain",
                extra=training_state(),
            )

        if sample_every and completed % sample_every == 0:
            prompt_ids = torch.tensor(
                [tokenizer.encode(sample_prompt)], dtype=torch.long, device=device_obj
            )
            generated = list(
                generate(
                    model,
                    prompt_ids,
                    max_new_tokens=120,
                    temperature=0.8,
                    top_k=40,
                    top_p=0.95,
                    eot_id=tokenizer.eot_id,
                )
            )
            print(f"  sample: {safe_text(sample_prompt + tokenizer.decode(generated))!r}")
            model.train()

    final_path = save_checkpoint(
        out_path,
        model,
        tokenizer,
        total_steps,
        best_val if best_val != float("inf") else None,
        stage="pretrain",
        extra=training_state(),
    )
    elapsed = time.perf_counter() - started
    result = {
        "model": str(final_path),
        "params": model.num_parameters(),
        "steps": total_steps,
        "best_val_loss": None if best_val == float("inf") else best_val,
        "elapsed_seconds": round(elapsed),
        "tokens": tokens_seen,
        "device": device_obj.type,
    }
    print(
        f"Saved {final_path} after {elapsed / 60:.1f} min | "
        f"best val loss {result['best_val_loss']}"
    )
    return result
