"""Small compatibility helpers for transformers 4.x and 5.x."""

from __future__ import annotations

import inspect


def _major_version() -> int:
    try:
        import transformers

        return int(str(transformers.__version__).split(".")[0])
    except (ImportError, ValueError):
        return 4


def dtype_kwarg(dtype) -> dict:
    """`torch_dtype` was renamed to `dtype` in transformers 5."""
    return {"dtype": dtype} if _major_version() >= 5 else {"torch_dtype": dtype}


def checkpointing_kwarg() -> str:
    """TrainingArguments renamed gradient_checkpointing in transformers 5."""
    from transformers import TrainingArguments

    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "activation_checkpointing" in parameters:
        return "activation_checkpointing"
    return "gradient_checkpointing"
