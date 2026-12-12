"""Time the repo's GPT, optimizer and uncached decoder on this CPU. No data or weights needed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sllm.scratch.model import GPT, generate, profile_config
from sllm.scratch.train import train_step


def peak_mib() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def benchmark_train(model: GPT, batch: int, steps: int, target: int) -> None:
    cfg = model.config
    accum = 8 // batch  # Keep 2,048 target tokens per update across batch sizes.
    optimizer = model.configure_optimizers()
    data = np.random.default_rng(42).integers(cfg.vocab_size, size=1_000_000, dtype=np.uint16)
    device = torch.device("cpu")
    model.train()
    for _ in range(3):
        train_step(model, optimizer, data, batch, accum, 1.0, device)
    tokens_per_step = batch * accum * cfg.block_size
    start = last = perf_counter()
    for step in range(1, steps + 1):
        train_step(model, optimizer, data, batch, accum, 1.0, device)
        if step % 50 == 0:
            now = perf_counter()
            recent = 50 * tokens_per_step / (now - last)
            print(f"  step {step}: last 50 updates {recent:,.0f} tokens/s", flush=True)
            last = now
    elapsed = perf_counter() - start
    rate = steps * tokens_per_step / elapsed
    hours = target / rate / 3600
    print(
        f"train: {steps} timed updates ({batch} x {accum} x {cfg.block_size}), "
        f"{elapsed:.1f} s, {rate:,.0f} target tokens/s"
    )
    print(f"{target:,} tokens: {hours:.2f} h at this rate, {1.2 * hours:.2f} h with 20% margin")
    model.zero_grad(set_to_none=True)


@torch.inference_mode()
def benchmark_decode(model: GPT) -> None:
    prompt = torch.randint(model.config.vocab_size, (1, 192))
    # No EOT stop: every trial does the same amount of work, even with random weights.
    list(generate(model, prompt, max_new_tokens=3, temperature=0))
    start = perf_counter()
    stream = generate(model, prompt, max_new_tokens=64, temperature=0)
    next(stream)
    first = perf_counter()
    remaining = len(list(stream))
    end = perf_counter()
    print(
        f"greedy, 192 in + 64 out, no KV cache: first token {(first - start) * 1000:.0f} ms, "
        f"decode {remaining / (end - first):.1f} tokens/s, total {end - start:.2f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("small", "medium"), default="small")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--steps", type=int, default=20, help="Measured updates after 3 warm-ups")
    parser.add_argument("--target-tokens", type=int, default=100_000_000)
    parser.add_argument("--decode-only", action="store_true", help="Skip training for a fresh peak RSS")
    args = parser.parse_args()
    if min(args.threads, args.steps, args.target_tokens) <= 0:
        parser.error("threads, steps and target-tokens must be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model = GPT(profile_config(args.profile, vocab_size=4096, block_size=256))
    print(
        f"PyTorch {torch.__version__}, CPU fp32, {torch.get_num_threads()} threads, "
        f"{model.num_parameters():,} parameters, synthetic IDs; not a quality test",
        flush=True,
    )
    if not args.decode_only:
        benchmark_train(model, args.batch_size, args.steps, args.target_tokens)
    benchmark_decode(model)
    print(f"process peak resident memory: {peak_mib():,.0f} MiB (no corpus mmap or checkpoint I/O)")


if __name__ == "__main__":
    main()
