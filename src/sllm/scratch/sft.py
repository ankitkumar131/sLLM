"""Supervised fine-tuning for the from-scratch model (own training loop)."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch

from sllm.finetune.build_dataset import normalize_record
from sllm.scratch.model import GPT, generate, load_checkpoint, save_checkpoint
from sllm.scratch.output import safe_text
from sllm.scratch.prompting import build_inference_prompt
from sllm.scratch.tokenizer import ScratchTokenizer
from sllm.scratch.train import learning_rate_at


def encode_example(
    messages: list[dict], tokenizer: ScratchTokenizer, max_len: int
) -> tuple[list[int], list[int]] | None:
    ids: list[int] = []
    labels: list[int] = []

    def add(text: str, train: bool) -> None:
        encoded = tokenizer.encode(text)
        ids.extend(encoded)
        labels.extend(encoded if train else [-100] * len(encoded))

    for message in messages:
        role = message["role"]
        add(f"### {role.title()}\n", False)
        add(message["content"].strip() + "\n\n", role == "assistant")
        if role == "assistant":
            ids.append(tokenizer.eot_id)
            labels.append(tokenizer.eot_id)

    if len(ids) < 2:
        return None
    if len(ids) > max_len:
        # Keep the answer (and the assistant header) and truncate the prompt from
        # the left. This mirrors how chat trims over-long prompts at inference.
        answer_start = next(
            (index for index, label in enumerate(labels) if label != -100), None
        )
        if answer_start is None:
            return None
        answer_ids = ids[answer_start:]
        answer_labels = labels[answer_start:]
        header_len = len(tokenizer.encode("### Assistant\n"))
        if max_len <= header_len + 1:
            return None
        if len(answer_ids) > max_len - header_len:
            keep = max_len - header_len - 1
            answer_ids = answer_ids[:keep] + [tokenizer.eot_id]
            answer_labels = answer_labels[:keep] + [tokenizer.eot_id]
        context_budget = max_len - len(answer_ids)
        context_ids = ids[:answer_start][-context_budget:]
        ids = context_ids + answer_ids
        labels = [-100] * len(context_ids) + answer_labels

    if len(ids) < 2 or len(ids) > max_len:
        return None
    if not any(label != -100 for label in labels):
        return None
    return ids, labels


def _collate(
    batch: list[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids, _ in batch)
    inputs, labels = [], []
    for ids, label in batch:
        pad = width - len(ids)
        inputs.append(ids + [pad_id] * pad)
        labels.append(label + [-100] * pad)
    # GPT.forward compares each logit with the target at that position. As
    # in pretraining, predict the next token, not the token already visible.
    return (
        torch.tensor(inputs, dtype=torch.long)[:, :-1],
        torch.tensor(labels, dtype=torch.long)[:, 1:],
    )


def _load_chat_rows(path: Path) -> list[list[dict]]:
    rows: list[list[dict]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages") or normalize_record(record)
            if not messages:
                continue
            cleaned = normalize_record({"messages": messages})
            if cleaned:
                rows.append(cleaned)
    return rows


def _estimate_loss(
    model: GPT,
    dataset: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    iters: int,
    device: torch.device,
) -> float:
    if not dataset:
        return float("nan")
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(min(iters, len(dataset))):
            batch = random.sample(dataset, min(batch_size, len(dataset)))
            x, y = _collate(batch, pad_id)
            _, loss = model(x.to(device), y.to(device))
            if loss is not None:
                losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def sft_scratch(
    base_model: str | Path,
    train_file: str | Path,
    out_path: str | Path,
    val_file: str | Path | None = None,
    epochs: int = 3,
    max_len: int = 512,
    batch_size: int = 8,
    grad_accum: int = 1,
    lr: float = 1e-4,
    warmup_steps: int = 20,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    eval_interval: int = 50,
    eval_iters: int = 10,
    log_interval: int = 5,
    max_examples: int = 0,
    threads: int = 6,
    device: str | None = None,
    seed: int = 42,
) -> dict:
    import os

    torch.set_num_threads(max(1, min(threads, os.cpu_count() or 1)))
    torch.manual_seed(seed)
    random.seed(seed)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, tokenizer, payload = load_checkpoint(base_model, device=device_obj)
    del payload  # Do not retain the pretraining optimizer or a second state dict.
    max_len = min(max_len, model.config.block_size)

    rows = _load_chat_rows(Path(train_file))
    if max_examples:
        rows = rows[:max_examples]
    rng = random.Random(seed)
    rng.shuffle(rows)
    val_rows: list[list[dict]] = []
    if val_file and Path(val_file).exists():
        val_rows = _load_chat_rows(Path(val_file))
    elif len(rows) > 20:
        val_count = max(1, int(len(rows) * 0.05))
        val_rows = rows[:val_count]
        rows = rows[val_count:]

    encoded: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for messages in rows:
        item = encode_example(messages, tokenizer, max_len)
        if item is None:
            skipped += 1
            continue
        encoded.append(item)
    val_encoded = [
        item
        for messages in val_rows
        if (item := encode_example(messages, tokenizer, max_len)) is not None
    ]
    if not encoded:
        raise RuntimeError(
            "No usable SFT examples after tokenization. The assistant answer may be "
            f"truncated before it starts (model block_size={model.config.block_size}, "
            f"max_len={max_len}). Use a larger checkpoint block_size or shorter prompts."
        )
    print(
        f"Model: {model.num_parameters():,} params | "
        f"SFT examples: {len(encoded)} ({skipped} skipped), val: {len(val_encoded)} | "
        f"max_len={max_len} device={device_obj.type}"
    )

    optimizer = model.configure_optimizers(
        weight_decay=weight_decay,
        learning_rate=lr,
        device_type=device_obj.type,
    )
    tokens_per_step = batch_size * grad_accum
    steps_per_epoch = max(1, math.ceil(len(encoded) / tokens_per_step))
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(warmup_steps, max(1, total_steps // 10))
    pad_id = tokenizer.eot_id
    started = time.time()
    step = 0
    best_val = float("inf")
    current_lr = lr
    model.train()

    for epoch in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch = [encoded[index] for index in batch_indices]
            x, y = _collate(batch, pad_id)
            _, loss = model(x.to(device_obj), y.to(device_obj))
            if loss is None:
                raise RuntimeError("Model did not return a loss")
            (loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                current_lr = learning_rate_at(
                    step, total_steps, lr, warmup_steps, min_lr_ratio
                )
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            loss_value = float(loss.detach())
            if step % log_interval == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} | step {step}/{total_steps} | "
                    f"loss {loss_value:.4f} | lr {current_lr:.2e}"
                )
            if step % eval_interval == 0 or step == total_steps:
                val_loss = _estimate_loss(
                    model, val_encoded, batch_size, pad_id, eval_iters, device_obj
                )
                print(f"  eval step {step}: val loss {val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(
                        Path(out_path).with_name(Path(out_path).stem + "-best.pt"),
                        model,
                        tokenizer,
                        step,
                        val_loss,
                        stage="sft",
                        extra={"optimizer": optimizer.state_dict()},
                    )
                model.train()
        if step % grad_accum != 0:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        save_checkpoint(
            Path(out_path).with_name(Path(out_path).stem + f"-epoch{epoch + 1}.pt"),
            model,
            tokenizer,
            step,
            None,
            stage="sft",
            extra={"optimizer": optimizer.state_dict()},
        )

    final_path = save_checkpoint(
        out_path,
        model,
        tokenizer,
        step,
        None if best_val == float("inf") else best_val,
        stage="sft",
        extra={"optimizer": optimizer.state_dict()},
    )
    elapsed = time.time() - started
    prompt = build_inference_prompt(
        "You are sLLM, a concise coding assistant.", "Write a Python function."
    )
    generated = list(
        generate(
            model,
            torch.tensor([tokenizer.encode(prompt)], dtype=torch.long),
            max_new_tokens=120,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            eot_id=tokenizer.eot_id,
        )
    )
    print("Sample output:")
    print(safe_text(tokenizer.decode(generated)))
    result = {
        "model": str(final_path),
        "examples": len(encoded),
        "val_examples": len(val_encoded),
        "steps": step,
        "best_val_loss": None if best_val == float("inf") else best_val,
        "elapsed_seconds": round(elapsed),
        "device": device_obj.type,
    }
    print(f"Saved {final_path} after {elapsed / 60:.1f} min")
    return result
