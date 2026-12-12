"""Merge a LoRA adapter into the base model and save a standalone HF model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def merge_lora(adapter_dir: str | Path, output_dir: str | Path, base_model: str | None = None) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sllm.finetune.compat import dtype_kwarg

    adapter_path = Path(adapter_dir)
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(f"No adapter_config.json in {adapter_path}")

    if not base_model:
        config = json.loads(
            (adapter_path / "adapter_config.json").read_text(encoding="utf-8")
        )
        base_model = config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError("Could not determine base model; pass --base-model.")

    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model, low_cpu_mem_usage=True, **dtype_kwarg(dtype)
    )
    if use_cuda:
        model = model.to("cuda")
    print(f"Applying adapter: {adapter_path} (device={'cuda' if use_cuda else 'cpu'})")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))
    print(f"Merged model saved to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model", default=None)
    args = parser.parse_args()
    merge_lora(args.adapter, args.output, args.base_model)


if __name__ == "__main__":
    main()
