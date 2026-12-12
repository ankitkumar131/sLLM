"""One-shot text generation with a scratch checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

from sllm.scratch.model import generate, load_checkpoint


def generate_text(
    model_path: str | Path,
    prompt: str,
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    seed: int = 1337,
    device: str | None = None,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, payload = load_checkpoint(model_path, device=device)
    del payload  # Optimizer state and duplicate weight tensors are not needed for inference.
    ids = tokenizer.encode(prompt)
    limit = model.config.block_size
    if len(ids) > limit:
        ids = ids[-limit:]
        prompt = tokenizer.decode(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    output = []
    for token in generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eot_id=tokenizer.eot_id,
        generator=generator,
    ):
        if token == tokenizer.eot_id:
            break
        output.append(token)
    return prompt + tokenizer.decode(output)
