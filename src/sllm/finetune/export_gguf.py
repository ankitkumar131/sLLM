"""Convert a merged HF model to GGUF, quantize, and register it with Ollama."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _find_convert_script(llama_cpp: Path) -> Path:
    for candidate in (
        llama_cpp / "convert_hf_to_gguf.py",
        llama_cpp / "convert-hf-to-gguf.py",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"convert_hf_to_gguf.py not found in {llama_cpp}. "
        "Pass --llama-cpp pointing at a llama.cpp checkout."
    )


def _find_quantizer(llama_cpp: Path) -> Path | None:
    candidates = [
        llama_cpp / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp / "build" / "bin" / "llama-quantize.exe",
        llama_cpp / "build" / "bin" / "llama-quantize",
        llama_cpp / "llama-quantize.exe",
        llama_cpp / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    found = shutil.which("llama-quantize") or shutil.which("llama-quantize.exe")
    return Path(found) if found else None


def _find_ollama() -> Path | None:
    found = shutil.which("ollama")
    if found:
        return Path(found)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidate = Path(local) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.exists():
            return candidate
    return None


def export_gguf(
    model_dir: str | Path,
    llama_cpp: str | Path,
    name: str = "sllm-coder",
    quant: str = "q4_k_m",
    register: bool = False,
) -> dict:
    model_path = Path(model_dir).resolve()
    llama_path = Path(llama_cpp).resolve()
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(
            f"{model_path} does not look like an HF model (missing config.json). "
            "Run `sllm merge` first."
        )
    convert_script = _find_convert_script(llama_path)
    quantizer = _find_quantizer(llama_path)

    out_dir = Path("models").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_dir / f"{name}-f16.gguf"
    quant_path = out_dir / f"{name}-{quant}.gguf"

    cmd = [
        sys.executable,
        str(convert_script),
        str(model_path),
        "--outfile",
        str(f16_path),
        "--outtype",
        "f16",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(llama_path), check=True)
    print(f"Wrote {f16_path}")

    if quantizer:
        cmd = [str(quantizer), str(f16_path), str(quant_path), quant.upper()]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"Wrote {quant_path}")
    else:
        print(
            "WARNING: llama-quantize was not found; keeping f16 GGUF.\n"
            "Build llama.cpp or download release binaries and re-run, or import\n"
            f"{f16_path} directly (larger, slower)."
        )
        quant_path = f16_path

    modelfile = out_dir / f"Modelfile.{name}"
    gguf_for_ollama = quant_path.relative_to(out_dir).as_posix()
    modelfile.write_text(
        f"FROM ./{gguf_for_ollama}\n"
        "PARAMETER temperature 0.2\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER top_p 0.9\n",
        encoding="utf-8",
    )
    print(f"Wrote {modelfile}")

    result = {
        "f16": str(f16_path),
        "quantized": str(quant_path) if quant_path.exists() else None,
        "modelfile": str(modelfile),
        "registered": False,
    }

    if register:
        ollama = _find_ollama()
        if not ollama:
            print("Ollama executable not found; skipping registration.")
            return result
        cmd = [str(ollama), "create", name, "-f", str(modelfile)]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(out_dir), check=True)
        result["registered"] = True
        print(f"Registered in Ollama as '{name}'.")
        print(f"Use it with: sllm chat --model {name}")
    else:
        print(
            "Next step (from the models folder):\n"
            f"  ollama create {name} -f Modelfile.{name}\n"
            f"  sllm chat --model {name}"
        )
    return result
