"""Configuration loading with defaults and path resolution."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Keep in sync with config.yaml. Only used as a fallback when keys are missing.
DEFAULTS: dict[str, Any] = {
    "ollama": {
        "host": "http://127.0.0.1:11434",
        "model": "qwen2.5-coder:1.5b",
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_thread": 6,
            "top_p": 0.9,
        },
        "history_max_chars": 6000,
    },
    "rag": {
        "store_path": "data/index/sllm.db",
        "embed_model": "BAAI/bge-small-en-v1.5",
        "batch_size": 32,
        "collection": "default",
        "chunk": {"max_chars": 1400, "overlap_lines": 8},
        "retrieve": {
            "top_k": 6,
            "pool": 30,
            "min_score": 0.25,
            "mmr_lambda": 0.7,
            "max_context_chars": 6000,
        },
        "include": ["**/*.py", "**/*.md", "**/*.txt"],
        "exclude_dirs": [".git", ".venv", "node_modules", "__pycache__"],
        "max_file_kb": 512,
        "system_prompt": "You are sLLM, a concise senior software engineer.",
    },
    "finetune": {
        "base_model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "dataset_dir": "data/datasets",
        "train_file": "train.jsonl",
        "val_file": "val.jsonl",
        "output_dir": "models/sllm-coder-0.5b-lora",
        "merged_dir": "models/sllm-coder-0.5b-merged",
        "max_seq_len": 512,
        "epochs": 2,
        "batch_size": 1,
        "grad_accum": 8,
        "learning_rate": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "gradient_checkpointing": False,
        "logging_steps": 5,
        "max_examples": 0,
        "num_threads": 6,
        "system_prompt": "You are sLLM, a concise senior software engineer.",
    },
    "eval": {"qa_file": "data/eval/qa.jsonl", "k_values": [1, 3, 5, 10]},
}


def project_root() -> Path:
    """Project root; override with the SLLM_HOME environment variable."""
    return Path(os.environ.get("SLLM_HOME", str(PROJECT_ROOT))).resolve()


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict:
    root = project_root()
    cfg_path = Path(path).resolve() if path else root / "config.yaml"
    data: dict = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = _deep_merge(DEFAULTS, data)
    cfg["_root"] = str(root)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_path(cfg: dict, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(cfg["_root"]) / path


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
