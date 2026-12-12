"""Environment and setup diagnostics."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.table import Table

from sllm.config import get, project_root, resolve_path
from sllm.rag.store import VectorStore


def memory_gb() -> tuple[float, float]:
    if os.name == "nt":
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullTotalPhys / 1e9, status.ullAvailPhys / 1e9
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        return total / 1e9, total / 1e9
    except (ValueError, OSError, AttributeError):
        return 0.0, 0.0


def _ollama_tags(host: str, timeout: float = 2.0) -> list[str]:
    url = host.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [model.get("name", "") for model in payload.get("models", [])]


def _module(name: str) -> str:
    return "installed" if importlib.util.find_spec(name) else "missing"


def run_doctor(cfg: dict) -> int:
    console = Console()
    root = project_root()
    total_ram, free_ram = memory_gb()
    usage = shutil.disk_usage(str(root))

    table = Table(title="sLLM environment check", show_lines=False)
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")

    def add(check: str, ok: bool | None, detail: str) -> None:
        icon = "[green]OK[/green]" if ok else ("[yellow]WARN[/yellow]" if ok is None else "[red]FAIL[/red]")
        table.add_row(check, icon, detail)

    add("Python", sys.version_info >= (3, 10), sys.version.split()[0])
    add(
        "CPU",
        None,
        f"{os.cpu_count()} logical cores",
    )
    ram_ok = total_ram >= 7.0
    add(
        "RAM",
        ram_ok,
        f"{total_ram:.1f} GB total, {free_ram:.1f} GB free"
        + ("" if total_ram >= 15 else " - close apps; 1.5B models fit, 3B is tight"),
    )
    add("Disk", usage.free > 15e9, f"{usage.free / 1e9:.0f} GB free")

    model = get(cfg, "ollama.model")
    host = get(cfg, "ollama.host")
    try:
        tags = _ollama_tags(host)
        add("Baseline server", True, f"optional Qwen baseline at {host}")
        normalized = model if ":" in model else f"{model}:latest"
        present = normalized in tags
        add(
            "Baseline model",
            present if present else None,
            f"{model} "
            + ("is ready" if present else f"missing - run: ollama pull {model}"),
        )
    except Exception as exc:  # noqa: BLE001
        add(
            "Baseline server",
            None,
            f"optional and unreachable at {host} - start: ollama serve",
        )

    add("Embedding deps", importlib.util.find_spec("sentence_transformers") is not None, "sentence-transformers")
    add("Training deps", importlib.util.find_spec("peft") is not None, "transformers + peft + datasets")
    add("GGUF export dep", importlib.util.find_spec("gguf") is not None, "gguf")

    torch_status = _module("torch")
    cuda_detail = "torch not installed"
    if torch_status == "installed":
        try:
            import torch

            cuda_detail = f"torch {torch.__version__}, CUDA: {torch.cuda.is_available()}"
        except Exception as exc:  # noqa: BLE001
            cuda_detail = f"torch import failed: {exc}"
    add("Torch", torch_status == "installed", cuda_detail)

    scratch_sft = root / "models" / "scratch-sft.pt"
    scratch_base = root / "models" / "scratch-base.pt"
    if scratch_sft.exists():
        add("Scratch model", True, f"{scratch_sft.name} ready - run: sllm chat (default)")
    elif scratch_base.exists():
        add(
            "Scratch model",
            None,
            "base only - run: sllm scratch sft, or chat with the base now",
        )
    else:
        add(
            "Scratch model",
            None,
            "none - run: sllm scratch prepare --path <corpus>, then scratch train",
        )

    try:
        store = VectorStore(resolve_path(cfg, get(cfg, "rag.store_path")))
        collections = store.collections()
        store.close()
        if collections:
            detail = ", ".join(
                f"{c['collection']}: {c['chunks']} chunks/{c['paths']} files"
                for c in collections
            )
            add("Index", True, detail)
        else:
            add("Index", None, "empty - run: sllm ingest --path . --collection default")
    except Exception as exc:  # noqa: BLE001
        add("Index", False, f"{exc}")

    console.print(table)

    console.print("\n[bold]Recommendations for this machine[/bold]")
    if total_ram and total_ram < 10:
        console.print(
            "  - 8 GB RAM: the own model is tiny; the Qwen baseline 1.5B "
            "(Q4, ~1.1 GB) fits with num_ctx 4096.\n"
            "  - 3B baseline models are possible after closing apps, but expect swapping.\n"
            "  - A 16 GB RAM upgrade is the single biggest speed/quality win for this laptop."
        )
    console.print(
        "  - No CUDA GPU: local LoRA fine-tuning is limited to 0.5B models. "
        "Use Colab/Kaggle for 1.5B (docs/FINETUNE_PIPELINE.md)."
    )
    console.print(
        "  - First ingest downloads the embedding model (~130 MB); the first "
        "'--baseline' chat downloads the Ollama model."
    )
    console.print(
        "  - Your model is the default: 'sllm chat' runs the checkpoint trained by "
        "'scratch prepare/train/sft' (docs/SCRATCH_MODEL.md)."
    )
    return 0
