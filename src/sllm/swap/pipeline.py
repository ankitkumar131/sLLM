"""One local slot. Launch a fresh interpreter per operation and reap before advancing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

from sllm.swap.fixture import DOMAINS, canonical, plan, verify_handoff

ROOT = Path(__file__).resolve().parents[3]
SLOT = ROOT / "outputs" / "swap.active"
DEFAULT_DIR = ROOT / "models" / "swap-demo"
SUFFIX = {"torch": ".pt", "fp16": ".fp16.xml", "int8": ".int8.xml"}


class Busy(RuntimeError):
    pass


@contextmanager
def single_slot():
    # Atomic across CLI and service invocations in this checkout, even on Windows.
    # After a hard kill leave the guard behind: an orphan may still own RAM.
    try:
        SLOT.mkdir(parents=True)
    except FileExistsError as exc:
        raise Busy(f"Specialist slot busy: {SLOT}") from exc
    try:
        yield
    finally:
        SLOT.rmdir()


def _worker(operation: str, model: Path, threads: int, timeout: int = 90, **options) -> dict:
    request = {"op": operation, "model": str(model.resolve()), "threads": threads, **options}
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env.update(
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENVINO_TELEMETRY_DISABLED="1",
        PYTHONUTF8="1",
    )
    start = perf_counter_ns()
    with subprocess.Popen(
        [sys.executable, "-m", "sllm.swap.worker"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            stdout, stderr = child.communicate(canonical(request).encode(), timeout=timeout)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
    end = perf_counter_ns()
    if child.returncode:
        raise RuntimeError(
            f"{operation} failed: {stderr.decode('utf-8', errors='replace')[-1000:]}"
        )
    result = json.loads(stdout)
    result["pid"] = child.pid
    timing = result.setdefault("ms", {})
    timing["spawn"] = round((result.pop("start_ns") - start) / 1e6, 2)
    timing["exit_ipc"] = round((end - result.pop("finish_ns")) / 1e6, 2)
    timing["worker_total"] = round((end - start) / 1e6, 2)
    return result


def run(
    label: str,
    directory: Path = DEFAULT_DIR,
    threads: int = 4,
    runtime: str = "torch",
    train: bool = False,
) -> dict:
    job = plan(label)
    report = {"plan": job, "runtime": runtime, "steps": []}
    with single_slot():
        if train:
            directory.mkdir(parents=True, exist_ok=True)
            report["training"] = [
                _worker("train", directory / f"{d}.pt", threads, timeout=300, domain=d)
                for d in DOMAINS
            ]
        previous = None
        for index, step in enumerate(job["steps"]):
            start = perf_counter_ns()
            model = directory / (step["domain"] + SUFFIX[runtime])
            result = _worker(
                "infer", model, threads, job=job, index=index, previous=previous, limit=40
            )
            # The producer has exited. Verify its serialized evidence before advancing.
            envelope = result["handoff"]
            verify_handoff(job, index, envelope, previous)
            previous = envelope
            timing = result["ms"]
            timing["step_total"] = round((perf_counter_ns() - start) / 1e6, 2)
            timing["coordinator"] = round(timing["step_total"] - timing["worker_total"], 2)
            report["steps"].append(result)
        report["status"] = "verified_fixture"
    return report


def benchmark(model: Path, threads: int, repeat: int) -> list[dict]:
    with single_slot():
        return [_worker("bench", model, threads) for _ in range(repeat)]


def score(model: Path, cases: Path, threads: int, limit: int) -> dict:
    with single_slot():
        return _worker(
            "score", model, threads, timeout=1800, cases=str(cases.resolve()), limit=limit
        )


def export(models: list[Path], threads: int, ir: bool) -> list[dict]:
    results = []
    with single_slot():
        for model in models:
            results.append(_worker("export", model, threads, timeout=300, ir=ir))
            if ir:
                # Compress from disk after the PyTorch conversion process is gone.
                results.append(_worker("compress", model, threads, timeout=300))
    return results
