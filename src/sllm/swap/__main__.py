"""Command line for the one-model-at-a-time experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from sllm.swap.fixture import BUTTONS
from sllm.swap.pipeline import DEFAULT_DIR, SUFFIX, benchmark, export, run, score


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m sllm.swap", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="Verify a two-process button + test fixture")
    demo.add_argument("--train", action="store_true", help="Train both toy checkpoints first")
    demo.add_argument("--label", choices=BUTTONS, default="Save")
    bench = commands.add_parser("bench", help="Measure a fresh worker per trial")
    bench.add_argument("model", type=Path)
    bench.add_argument("--repeat", type=int, default=1)
    evaluate = commands.add_parser(
        "score", help="Compare greedy next-span hits with a fixed baseline"
    )
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("cases", type=Path, help="JSONL: id, prefix, expected, baseline")
    evaluate.add_argument("--limit", type=int, default=32, help="New tokens per case (1–64)")
    convert = commands.add_parser("export", help="Strip optimizer; optionally export OpenVINO IR")
    convert.add_argument("models", type=Path, nargs="+")
    convert.add_argument("--ir", action="store_true", help="Also emit FP16 and weight-only INT8 IR")
    serve = commands.add_parser("serve", help="Local A2A fixture only (optional dependencies)")
    serve.add_argument("--host", default="0.0.0.0", help="Bind address; use loopback on a laptop")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--url", required=True, help="Service base URL advertised in the Agent Card")
    for cmd in (demo, serve):
        cmd.add_argument("--dir", type=Path, default=DEFAULT_DIR)
        cmd.add_argument("--runtime", choices=SUFFIX, default="torch")
    for cmd in (demo, bench, evaluate, convert, serve):
        cmd.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    try:
        if args.action == "demo":
            if args.train and args.runtime != "torch":
                parser.error("Train with torch, then export both models before using IR")
            result = run(args.label, args.dir, args.threads, args.runtime, args.train)
        elif args.action == "bench":
            if not 1 <= args.repeat <= 100:
                parser.error("--repeat must be 1–100")
            result = benchmark(args.model, args.threads, args.repeat)
        elif args.action == "score":
            result = score(args.model, args.cases, args.threads, args.limit)
        elif args.action == "export":
            result = export(args.models, args.threads, args.ir)
        else:
            try:
                import uvicorn

                from sllm.swap.server import create_app
            except ImportError as exc:
                parser.error(f"Install requirements-swap.txt to serve the fixture: {exc}")

            app = create_app(args.url, args.dir, args.threads, args.runtime)
            uvicorn.run(app, host=args.host, port=args.port, workers=1, limit_concurrency=8)
            return 0
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
