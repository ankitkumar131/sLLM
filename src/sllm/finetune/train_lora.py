"""LoRA SFT on a small causal LM (CPU or CUDA)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path


def _encode_example(messages: list[dict], tokenizer, max_seq_len: int):
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    encoded = tokenizer(
        full_text,
        truncation=True,
        max_length=max_seq_len,
        add_special_tokens=False,
    )
    input_ids = list(encoded["input_ids"])
    if not input_ids:
        return None

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_seq_len,
        add_special_tokens=False,
    )["input_ids"]

    labels = list(input_ids)
    prefix = min(len(prompt_ids), len(input_ids))
    for index in range(prefix):
        labels[index] = -100
    if all(label == -100 for label in labels):
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
        "labels": labels,
    }


class SFTCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            pad = max_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(feature["attention_mask"] + [0] * pad)
            labels.append(feature["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _detect_target_modules(model) -> list[str]:
    import torch

    linear_names = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    found = [name for name in preferred if name in linear_names]
    if found:
        return found
    fallback = sorted(
        name for name in linear_names if name not in {"lm_head", "embed_tokens"}
    )
    if not fallback:
        raise RuntimeError("Could not detect linear layers for LoRA.")
    return fallback


def train_lora(
    base_model: str,
    train_file: str | Path,
    output_dir: str | Path,
    max_seq_len: int = 512,
    epochs: float = 2,
    batch_size: int = 1,
    grad_accum: int = 8,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = False,
    logging_steps: int = 5,
    max_examples: int = 0,
    num_threads: int = 6,
    seed: int = 42,
) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from sllm.finetune.compat import checkpointing_kwarg, dtype_kwarg

    train_path = Path(train_file)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}. Run `sllm build-dataset` first."
        )

    torch.set_num_threads(max(1, min(num_threads, os.cpu_count() or 1)))
    set_seed(seed)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
        size_match = re.search(r"(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", base_model.lower())
        if size_match and float(size_match.group(1)) >= 1.0:
            print(
                "WARNING: CPU LoRA training is only practical for <=1B models.\n"
                "         Fine-tune Qwen2.5-Coder-0.5B here, or run the 1.5B model on\n"
                "         a free Colab/Kaggle GPU (see docs/FINETUNE_PIPELINE.md)."
            )

    rows = []
    with train_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_examples:
        rows = rows[:max_examples]
    if not rows:
        raise ValueError(f"{train_path} contains no training examples.")

    print(f"Loading tokenizer and base model: {base_model} ({dtype})")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        low_cpu_mem_usage=True,
        **dtype_kwarg(dtype),
    )
    model.config.use_cache = False

    encoded_rows = []
    skipped = 0
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list):
            skipped += 1
            continue
        encoded = _encode_example(messages, tokenizer, max_seq_len)
        if encoded is None:
            skipped += 1
            continue
        encoded_rows.append(encoded)
    if not encoded_rows:
        raise ValueError("No usable examples after chat-template tokenization.")
    print(f"Prepared {len(encoded_rows)} examples ({skipped} skipped)")

    dataset = Dataset.from_list(encoded_rows)
    targets = _detect_target_modules(model)
    print(f"LoRA target modules: {targets}")
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    use_fp16 = dtype == torch.float16
    use_bf16 = dtype == torch.bfloat16
    args = TrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        fp16=use_fp16,
        bf16=use_bf16,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
        **{checkpointing_kwarg(): gradient_checkpointing},
        optim="adamw_torch",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=SFTCollator(tokenizer.pad_token_id),
    )

    started = time.time()
    trainer.train()
    elapsed = time.time() - started
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    metadata = {
        "base_model": base_model,
        "train_file": str(train_path),
        "examples": len(encoded_rows),
        "skipped": skipped,
        "epochs": epochs,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "learning_rate": learning_rate,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": targets,
        "train_seconds": round(elapsed, 1),
        "device": "cuda" if use_cuda else "cpu",
    }
    (out_path / "training_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Adapter saved to {out_path} in {elapsed / 60:.1f} min")
    return metadata
