"""Command line interface: sllm <command>."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rich.console import Console

from sllm.config import get, load_config, project_root, resolve_path


def _add_common(parser: argparse.ArgumentParser, suppress: bool = False) -> None:
    parser.add_argument(
        "--config",
        default=argparse.SUPPRESS if suppress else None,
        help="Path to config.yaml (default: project root config.yaml)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sllm",
        description=(
            "Local small-LLM coding assistant: RAG, LoRA fine-tuning, and a "
            "from-scratch model track."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index files or a repository for RAG")
    _add_common(ingest)
    ingest.add_argument("--path", default=".", help="File or directory to index")
    ingest.add_argument("--collection", default=None, help="Index/collection name")
    ingest.add_argument("--force", action="store_true", help="Re-index unchanged files")
    ingest.add_argument(
        "--prune", action="store_true", help="Remove files that no longer exist"
    )
    ingest.set_defaults(func=cmd_ingest)

    chat = sub.add_parser(
        "chat",
        help="Chat with your own from-scratch model (use --baseline for Qwen)",
    )
    _add_common(chat)
    chat.add_argument(
        "--baseline",
        action="store_true",
        help="Use the pretrained Ollama/Qwen baseline instead of your own model",
    )
    chat.add_argument(
        "--checkpoint",
        default=None,
        help="Own-model checkpoint (default: models/scratch-sft.pt)",
    )
    chat.add_argument("--collection", default=None)
    chat.add_argument("--model", default=None, help="Ollama model name (with --baseline)")
    chat.add_argument("--k", type=int, default=None, help="Retrieved chunks per question")
    chat.add_argument("--no-rag", action="store_true", help="Disable retrieval")
    chat.add_argument("--temperature", type=float, default=0.8)
    chat.add_argument("--max-new-tokens", type=int, default=300)
    chat.set_defaults(func=cmd_chat)

    ask = sub.add_parser(
        "ask",
        help="One-shot question to your own model (use --baseline for Qwen)",
    )
    _add_common(ask)
    ask.add_argument("question", nargs="+")
    ask.add_argument(
        "--baseline",
        action="store_true",
        help="Use the pretrained Ollama/Qwen baseline instead of your own model",
    )
    ask.add_argument(
        "--checkpoint",
        default=None,
        help="Own-model checkpoint (default: models/scratch-sft.pt)",
    )
    ask.add_argument("--collection", default=None)
    ask.add_argument("--model", default=None, help="Ollama model name (with --baseline)")
    ask.add_argument("--k", type=int, default=None)
    ask.add_argument("--no-rag", action="store_true")
    ask.add_argument("--temperature", type=float, default=0.8)
    ask.add_argument("--max-new-tokens", type=int, default=300)
    ask.set_defaults(func=cmd_ask)

    stats = sub.add_parser("stats", help="Show index statistics")
    _add_common(stats)
    stats.set_defaults(func=cmd_stats)

    build = sub.add_parser(
        "build-dataset", help="Normalize datasets into chat-format train/val JSONL"
    )
    _add_common(build)
    build.add_argument(
        "--input",
        action="append",
        default=None,
        help="Input .jsonl/.json file; repeat for multiple files",
    )
    build.add_argument(
        "--seed", action="store_true", help="Include the bundled seed examples"
    )
    build.add_argument("--out", default=None, help="Output directory")
    build.add_argument("--val-ratio", type=float, default=0.05)
    build.add_argument("--min-chars", type=int, default=20)
    build.add_argument("--max-chars", type=int, default=16000)
    build.add_argument("--max-examples", type=int, default=0)
    build.set_defaults(func=cmd_build_dataset)

    train = sub.add_parser("train", help="LoRA fine-tune a small coding model")
    _add_common(train)
    train.add_argument("--base-model", default=None)
    train.add_argument("--train-file", default=None)
    train.add_argument("--output-dir", default=None)
    train.add_argument("--epochs", type=float, default=None)
    train.add_argument("--max-seq-len", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--grad-accum", type=int, default=None)
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--lora-r", type=int, default=None)
    train.add_argument("--max-examples", type=int, default=None)
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.set_defaults(func=cmd_train)

    merge = sub.add_parser("merge", help="Merge LoRA adapter into the base model")
    _add_common(merge)
    merge.add_argument("--adapter", default=None)
    merge.add_argument("--output", default=None)
    merge.add_argument("--base-model", default=None)
    merge.set_defaults(func=cmd_merge)

    export = sub.add_parser("export-gguf", help="Convert merged model to GGUF for Ollama")
    _add_common(export)
    export.add_argument("--model-dir", default=None)
    export.add_argument(
        "--llama-cpp",
        default=os.environ.get("LLAMA_CPP_DIR"),
        help="Path to a llama.cpp checkout (or set LLAMA_CPP_DIR)",
    )
    export.add_argument("--name", default="sllm-coder")
    export.add_argument("--quant", default="q4_k_m")
    export.add_argument(
        "--register", action="store_true", help="Run ollama create automatically"
    )
    export.set_defaults(func=cmd_export)

    scratch = sub.add_parser(
        "scratch",
        help="Own the stack: train a model from scratch (tokenizer, pretraining, SFT)",
    )
    _add_common(scratch)
    scratch_sub = scratch.add_subparsers(dest="scratch_command", required=True)

    sp = scratch_sub.add_parser("prepare", help="Build tokenizer and token stream")
    _add_common(sp, suppress=True)
    sp.add_argument(
        "--path",
        action="append",
        default=None,
        help="Directory/file of code or text; repeat for multiple roots",
    )
    sp.add_argument("--hf-dataset", default=None, help="Optional HF dataset to stream")
    sp.add_argument("--hf-config", default=None)
    sp.add_argument("--hf-split", default="train")
    sp.add_argument("--hf-field", default="content")
    sp.add_argument("--out", default=None, help="Output dir (default data/scratch)")
    sp.add_argument("--max-mb", type=float, default=25.0)
    sp.add_argument("--val-fraction", type=float, default=0.05)
    sp.add_argument("--extensions", default=None, help="Comma-separated extensions")
    sp.add_argument("--max-file-kb", type=int, default=512)
    sp.add_argument("--seed", type=int, default=1337)
    sp.set_defaults(func=cmd_scratch_prepare)

    sf = scratch_sub.add_parser(
        "prepare-frontend", help="Train byte BPE on approved, pre-split local frontend code"
    )
    _add_common(sf, suppress=True)
    sf.add_argument("--train-dir", required=True, help="Training repositories")
    sf.add_argument("--val-dir", required=True, help="Separate validation repositories")
    sf.add_argument("--out", default="data/scratch/frontend")
    sf.add_argument("--vocab-size", type=int, default=4096)
    sf.set_defaults(func=cmd_scratch_prepare_frontend)

    sd = scratch_sub.add_parser(
        "prepare-code", help="Prepare reviewed web, Python and SQL trees with new or frozen BPE"
    )
    _add_common(sd, suppress=True)
    sd.add_argument("--train-dir", required=True)
    sd.add_argument("--val-dir", required=True)
    sd.add_argument("--out", required=True)
    vocab = sd.add_mutually_exclusive_group()
    vocab.add_argument("--vocab-size", type=int, default=4096)
    vocab.add_argument("--tokenizer", help="Reuse your base corpus tokenizer.json unchanged")
    sd.set_defaults(func=cmd_scratch_prepare_frontend)

    st = scratch_sub.add_parser(
        "train", help="Pretrain from random weights or continue your own scratch model"
    )
    _add_common(st, suppress=True)
    st.add_argument("--data-dir", default=None)
    st.add_argument("--out", default=None)
    st.add_argument("--profile", choices=["nano", "small", "medium"], default="small")
    st.add_argument("--n-layer", type=int, default=None)
    st.add_argument("--n-head", type=int, default=None)
    st.add_argument("--n-embd", type=int, default=None)
    st.add_argument("--block-size", type=int, default=256)
    st.add_argument("--dropout", type=float, default=None)
    st.add_argument("--batch-size", type=int, default=8)
    st.add_argument("--grad-accum", type=int, default=2)
    st.add_argument("--lr", type=float, default=3e-4)
    st.add_argument("--epochs", type=float, default=1.0)
    st.add_argument("--max-steps", type=int, default=0)
    st.add_argument("--warmup", type=int, default=100)
    st.add_argument("--eval-interval", type=int, default=200)
    st.add_argument("--eval-iters", type=int, default=20)
    st.add_argument("--log-interval", type=int, default=10)
    st.add_argument("--save-interval", type=int, default=500)
    st.add_argument("--threads", type=int, default=6)
    st.add_argument("--device", default=None)
    st.add_argument("--seed", type=int, default=1337)
    checkpoint = st.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", help="Resume a run with its optimizer and schedule")
    checkpoint.add_argument(
        "--init-from", help="Start a fresh schedule from your own scratch pretraining weights"
    )
    st.add_argument("--sample-every", type=int, default=0)
    st.add_argument("--sample-prompt", default="def ")
    st.set_defaults(func=cmd_scratch_train)

    ss = scratch_sub.add_parser("sft", help="Instruction-tune the scratch model")
    _add_common(ss, suppress=True)
    ss.add_argument("--base", default=None, help="Base checkpoint")
    ss.add_argument("--train-file", default=None)
    ss.add_argument("--val-file", default=None)
    ss.add_argument("--out", default=None)
    ss.add_argument("--epochs", type=int, default=3)
    ss.add_argument("--max-len", type=int, default=256)
    ss.add_argument("--batch-size", type=int, default=8)
    ss.add_argument("--grad-accum", type=int, default=1)
    ss.add_argument("--lr", type=float, default=1e-4)
    ss.add_argument("--max-examples", type=int, default=0)
    ss.add_argument("--threads", type=int, default=6)
    ss.add_argument("--device", default=None)
    ss.add_argument("--seed", type=int, default=42)
    ss.set_defaults(func=cmd_scratch_sft)

    sc = scratch_sub.add_parser("chat", help="Chat with your own checkpoint")
    _add_common(sc, suppress=True)
    sc.add_argument("--model", default=None)
    sc.add_argument("--collection", default=None)
    sc.add_argument("--no-rag", action="store_true")
    sc.add_argument("--temperature", type=float, default=0.8)
    sc.add_argument("--top-k", type=int, default=40)
    sc.add_argument("--top-p", type=float, default=0.95)
    sc.add_argument("--max-new-tokens", type=int, default=200)
    sc.set_defaults(func=cmd_scratch_chat)

    sg = scratch_sub.add_parser("sample", help="One-shot completion")
    _add_common(sg, suppress=True)
    sg.add_argument("prompt", nargs="+")
    sg.add_argument("--model", default=None)
    sg.add_argument("--max-new-tokens", type=int, default=300)
    sg.add_argument("--temperature", type=float, default=0.8)
    sg.add_argument("--top-k", type=int, default=40)
    sg.add_argument("--top-p", type=float, default=0.95)
    sg.add_argument("--seed", type=int, default=1337)
    sg.set_defaults(func=cmd_scratch_sample)

    evaluate = sub.add_parser("eval", help="Evaluate retrieval (and optionally answers)")
    _add_common(evaluate)
    evaluate.add_argument("--qa", default=None, help="QA JSONL file")
    evaluate.add_argument("--collection", default=None)
    evaluate.add_argument("--k", default=None, help="Comma-separated k values, e.g. 1,3,5")
    evaluate.add_argument("--generation", action="store_true", help="Also generate answers")
    evaluate.add_argument("--limit", type=int, default=10)
    evaluate.set_defaults(func=cmd_eval)

    doctor = sub.add_parser("doctor", help="Check environment and hardware fit")
    _add_common(doctor)
    doctor.set_defaults(func=cmd_doctor)

    return parser


# ---------------------------------------------------------------- ingestion
def cmd_ingest(cfg: dict, args) -> int:
    from sllm.rag.ingest import ingest_path

    stats = ingest_path(
        cfg,
        args.path,
        collection=args.collection,
        force=args.force,
        prune=args.prune,
    )
    print(
        f"\nAsk: sllm chat --collection {args.collection or get(cfg, 'rag.collection')}"
    )
    return 0 if stats.files_failed == 0 else 1


def cmd_stats(cfg: dict, args) -> int:
    from rich.table import Table

    from sllm.rag.store import VectorStore

    store = VectorStore(resolve_path(cfg, get(cfg, "rag.store_path")))
    try:
        collections = store.collections()
        total_chunks, total_files = store.counts()
    finally:
        store.close()

    console = Console()
    if not collections:
        console.print(
            "Index is empty. Run: sllm ingest --path . --collection default"
        )
        return 0
    table = Table(title=f"Index: {get(cfg, 'rag.store_path')}")
    table.add_column("Collection")
    table.add_column("Files", justify="right")
    table.add_column("Chunks", justify="right")
    for row in collections:
        table.add_row(row["collection"], str(row["paths"]), str(row["chunks"]))
    table.add_row("[bold]total[/bold]", str(total_files), str(total_chunks))
    console.print(table)
    return 0


# --------------------------------------------------------------------- chat
def _baseline_banner(
    console: Console, model: str, collection: str, use_rag: bool, top_k: int
) -> None:
    console.print(
        "[bold]sLLM baseline[/bold] "
        "[yellow](pretrained Qwen via Ollama - not your model)[/yellow]"
    )
    console.print(
        f"  model=[cyan]{model}[/cyan]  collection=[cyan]{collection}[/cyan]  "
        f"rag={'on' if use_rag else 'off'}  top_k={top_k}"
    )
    console.print(
        "[dim]Your own from-scratch model: sllm chat   |   "
        "/help for commands, /quit to exit.[/dim]\n"
    )


def _baseline_chat(cfg: dict, args) -> int:
    from sllm.chat.chat import ChatSession

    console = Console()
    model = args.model or get(cfg, "ollama.model")
    collection = args.collection or get(cfg, "rag.collection")
    top_k = args.k or int(get(cfg, "rag.retrieve.top_k", 6))
    use_rag = not args.no_rag

    try:
        session = ChatSession(
            cfg,
            collection=collection,
            use_rag=use_rag,
            model=model,
            top_k=top_k,
            console=console,
        )
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1

    _baseline_banner(console, session.model, session.collection, session.use_rag, session._top_k)
    try:
        while True:
            try:
                line = console.input("[bold cyan]you[/bold cyan] > ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue
            if line.startswith("/"):
                if not session.handle_command(line):
                    break
                continue
            try:
                for token in session.stream_answer(line):
                    console.print(token, end="", markup=False, highlight=False, soft_wrap=True)
                console.print()
            except KeyboardInterrupt:
                console.print("\n[dim]interrupted[/dim]")
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]{exc}[/red]")
    finally:
        session.close()
    return 0


def cmd_chat(cfg: dict, args) -> int:
    if args.baseline:
        return _baseline_chat(cfg, args)

    from sllm.scratch.chat import run_chat

    return run_chat(
        args.checkpoint,
        cfg,
        collection=args.collection,
        use_rag=not args.no_rag,
        temperature=args.temperature,
        top_k=40,
        top_p=0.95,
        max_new_tokens=args.max_new_tokens,
        retrieval_k=args.k,
    )


def _baseline_ask(cfg: dict, args, question: str) -> int:
    from sllm.chat.chat import ChatSession

    console = Console()
    session = ChatSession(
        cfg,
        collection=args.collection,
        use_rag=not args.no_rag,
        model=args.model,
        top_k=args.k,
        console=console,
    )
    try:
        session.ask(question)
        if session.last_hits:
            console.print("[bold]Sources[/bold]")
            for index, hit in enumerate(session.last_hits, start=1):
                console.print(
                    f"  [{index}] {hit.path} lines {hit.start_line}-{hit.end_line} "
                    f"(score {hit.score:.3f})"
                )
    finally:
        session.close()
    return 0


def cmd_ask(cfg: dict, args) -> int:
    question = " ".join(args.question)
    if args.baseline:
        return _baseline_ask(cfg, args, question)

    from rich.markup import escape

    from sllm.scratch.chat import ScratchChat, resolve_model_path

    console = Console()
    path = resolve_model_path(args.checkpoint)
    if not path.exists():
        console.print(
            f"[red]Own model not found: {escape(str(path))}[/red]\n"
            "Train one first:\n"
            "  sllm scratch prepare --path <corpus>\n"
            "  sllm scratch train\n"
            "  sllm scratch sft\n"
            "Or use the pretrained baseline: sllm ask --baseline ..."
        )
        return 1
    try:
        session = ScratchChat(
            path,
            collection=args.collection,
            use_rag=not args.no_rag,
            cfg=cfg,
            temperature=args.temperature,
            top_k=40,
            top_p=0.95,
            max_new_tokens=args.max_new_tokens,
            retrieval_k=args.k,
            console=console,
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]{escape(str(exc))}[/red]")
        return 1
    try:
        console.print(f"[dim]own model: {escape(str(path))} (trained from scratch)[/dim]")
        session.ask(question)
        if session.sources:
            console.print("[bold]Sources[/bold]")
            for index, hit in enumerate(session.sources, start=1):
                console.print(
                    f"  [{index}] {escape(hit.path)} lines {hit.start_line}-{hit.end_line} "
                    f"(score {hit.score:.3f})"
                )
    finally:
        session.close()
    return 0


# ----------------------------------------------------------------- datasets
def cmd_build_dataset(cfg: dict, args) -> int:
    from sllm.finetune.build_dataset import build_dataset

    inputs = args.input or []
    include_seed = args.seed or not inputs
    out_dir = (
        resolve_path(cfg, args.out)
        if args.out
        else resolve_path(cfg, get(cfg, "finetune.dataset_dir", "data/datasets"))
    )
    stats = build_dataset(
        inputs,
        out_dir,
        include_seed=include_seed,
        val_ratio=args.val_ratio,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        max_examples=args.max_examples,
    )
    print("Next: sllm train" + ("" if include_seed else " --train-file ..."))
    return 0 if stats["train"] > 0 else 1


# --------------------------------------------------------------- fine-tune
def cmd_train(cfg: dict, args) -> int:
    try:
        from sllm.finetune.train_lora import train_lora
    except ImportError as exc:
        Console().print(
            "[red]Training dependencies are missing.[/red] Install them with:\n"
            '  .venv\\Scripts\\python.exe -m pip install -e ".[train]"'
        )
        return 1

    dataset_dir = resolve_path(cfg, get(cfg, "finetune.dataset_dir", "data/datasets"))
    train_file = (
        resolve_path(cfg, args.train_file)
        if args.train_file
        else dataset_dir / get(cfg, "finetune.train_file", "train.jsonl")
    )
    output_dir = (
        resolve_path(cfg, args.output_dir)
        if args.output_dir
        else resolve_path(cfg, get(cfg, "finetune.output_dir"))
    )
    base_model = args.base_model or get(cfg, "finetune.base_model")
    metadata = train_lora(
        base_model=base_model,
        train_file=train_file,
        output_dir=output_dir,
        max_seq_len=args.max_seq_len or int(get(cfg, "finetune.max_seq_len", 512)),
        epochs=args.epochs if args.epochs is not None else float(get(cfg, "finetune.epochs", 2)),
        batch_size=args.batch_size or int(get(cfg, "finetune.batch_size", 1)),
        grad_accum=args.grad_accum or int(get(cfg, "finetune.grad_accum", 8)),
        learning_rate=args.lr or float(get(cfg, "finetune.learning_rate", 2e-4)),
        lora_r=args.lora_r or int(get(cfg, "finetune.lora_r", 16)),
        lora_alpha=int(get(cfg, "finetune.lora_alpha", 32)),
        lora_dropout=float(get(cfg, "finetune.lora_dropout", 0.05)),
        gradient_checkpointing=args.gradient_checkpointing
        or bool(get(cfg, "finetune.gradient_checkpointing", False)),
        logging_steps=int(get(cfg, "finetune.logging_steps", 5)),
        max_examples=args.max_examples if args.max_examples is not None else int(get(cfg, "finetune.max_examples", 0)),
        num_threads=int(get(cfg, "finetune.num_threads", 6)),
    )
    print(f"\nTrained on {metadata['examples']} examples on {metadata['device']}.")
    print("Next: sllm merge && sllm export-gguf --llama-cpp <path> --register")
    return 0


def cmd_merge(cfg: dict, args) -> int:
    from sllm.finetune.merge_lora import merge_lora

    adapter = (
        resolve_path(cfg, args.adapter)
        if args.adapter
        else resolve_path(cfg, get(cfg, "finetune.output_dir"))
    )
    output = (
        resolve_path(cfg, args.output)
        if args.output
        else resolve_path(cfg, get(cfg, "finetune.merged_dir"))
    )
    merge_lora(adapter, output, args.base_model)
    return 0


def cmd_export(cfg: dict, args) -> int:
    from sllm.finetune.export_gguf import export_gguf

    if not args.llama_cpp:
        Console().print(
            "[red]--llama-cpp is required.[/red]\n"
            "Clone and build llama.cpp, then pass the checkout path:\n"
            "  git clone https://github.com/ggml-org/llama.cpp C:\\tools\\llama.cpp\n"
            "  sllm export-gguf --llama-cpp C:\\tools\\llama.cpp --register\n"
            "Prebuilt Windows binaries include llama-quantize; the Python convert\n"
            "script needs the llama.cpp repo + `gguf` package (installed with [train])."
        )
        return 1
    model_dir = (
        resolve_path(cfg, args.model_dir)
        if args.model_dir
        else resolve_path(cfg, get(cfg, "finetune.merged_dir"))
    )
    export_gguf(
        model_dir=model_dir,
        llama_cpp=args.llama_cpp,
        name=args.name,
        quant=args.quant,
        register=args.register,
    )
    return 0


def cmd_eval(cfg: dict, args) -> int:
    from sllm.eval.evaluate import eval_generation, eval_retrieval

    qa_file = args.qa or get(cfg, "eval.qa_file")
    k_values = (
        [int(value) for value in args.k.split(",") if value.strip()]
        if args.k
        else get(cfg, "eval.k_values", [1, 3, 5, 10])
    )
    eval_retrieval(cfg, qa_file, collection=args.collection, k_values=k_values)
    if args.generation:
        eval_generation(
            cfg, qa_file, collection=args.collection, limit=args.limit
        )
    return 0


# ----------------------------------------------------------- from scratch
def cmd_scratch_prepare(cfg: dict, args) -> int:
    from sllm.scratch.data import CODE_EXTENSIONS, prepare_corpus

    paths = args.path or [resolve_path(cfg, "data/corpora")]
    out_dir = resolve_path(cfg, args.out) if args.out else resolve_path(cfg, "data/scratch")
    extensions = (
        [ext.strip() for ext in args.extensions.split(",") if ext.strip()]
        if args.extensions
        else CODE_EXTENSIONS
    )
    meta = prepare_corpus(
        paths=paths,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_field=args.hf_field,
        out_dir=out_dir,
        max_mb=args.max_mb,
        val_fraction=args.val_fraction,
        extensions=extensions,
        max_file_kb=args.max_file_kb,
        seed=args.seed,
    )
    print(f"\nTrain tokens: {meta['train_tokens']:,} | vocab: {meta['vocab_size']}")
    if meta["train_tokens"] < 1_000_000:
        print(
            "WARNING: less than ~1M training characters. This is only a smoke test;\n"
            "         point --path at 10-50 MB of code for a model that learns syntax."
        )
    if meta["train_tokens"] < 10_000_000:
        print(
            "Tip: --profile nano is a good smoke test. Use small/medium once the "
            "corpus is large enough to justify more parameters."
        )
    print("\nNext:")
    print(f"  sllm scratch train --data-dir {out_dir}")
    print(f"  sllm scratch sft --base models/scratch-base.pt")
    print("  sllm scratch chat")
    return 0


def cmd_scratch_prepare_frontend(cfg: dict, args) -> int:
    from sllm.scratch.frontend import prepare_code, prepare_frontend

    out = resolve_path(cfg, args.out)
    if args.scratch_command == "prepare-code":
        meta = prepare_code(
            args.train_dir,
            args.val_dir,
            out,
            args.vocab_size,
            tokenizer_path=resolve_path(cfg, args.tokenizer) if args.tokenizer else None,
        )
    else:
        meta = prepare_frontend(args.train_dir, args.val_dir, out, args.vocab_size)
    print(
        f"Byte BPE: {meta['vocab_size']:,} tokens | "
        f"train: {meta['train_tokens']:,} | val: {meta['val_tokens']:,} | "
        f"duplicates removed: {meta['duplicates_removed']:,}"
    )
    print(f"Corpus: {out}")
    return 0


def cmd_scratch_train(cfg: dict, args) -> int:
    from sllm.scratch.train import train_scratch

    data_dir = (
        resolve_path(cfg, args.data_dir)
        if args.data_dir
        else resolve_path(cfg, "data/scratch")
    )
    if not (data_dir / "meta.json").exists():
        print(
            f"No corpus at {data_dir}. Run:\n"
            f"  sllm scratch prepare --path <code or docs>"
        )
        return 1
    if args.init_from and not args.out:
        raise ValueError("With --init-from, provide a new --out for the domain checkpoint")
    out = (
        resolve_path(cfg, args.out)
        if args.out
        else resolve_path(cfg, "models/scratch-base.pt")
    )
    result = train_scratch(
        data_dir=data_dir,
        out_path=out,
        profile=args.profile,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
        dropout=args.dropout,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        threads=args.threads,
        device=args.device,
        seed=args.seed,
        resume=resolve_path(cfg, args.resume) if args.resume else None,
        init_from=resolve_path(cfg, args.init_from) if args.init_from else None,
        sample_every=args.sample_every,
        sample_prompt=args.sample_prompt,
    )
    print("\nNext:")
    print("  sllm scratch sft --base " + result["model"])
    print("  sllm scratch chat --model " + result["model"])
    return 0


def cmd_scratch_sft(cfg: dict, args) -> int:
    from sllm.scratch.sft import sft_scratch

    base = (
        resolve_path(cfg, args.base)
        if args.base
        else resolve_path(cfg, "models/scratch-base.pt")
    )
    train_file = (
        resolve_path(cfg, args.train_file)
        if args.train_file
        else resolve_path(cfg, "data/datasets/train.jsonl")
    )
    out = (
        resolve_path(cfg, args.out)
        if args.out
        else resolve_path(cfg, "models/scratch-sft.pt")
    )
    if not base.exists():
        print(f"Base checkpoint not found: {base}\nRun sllm scratch train first.")
        return 1
    if not train_file.exists():
        print(
            f"Training file not found: {train_file}\n"
            "Run: sllm build-dataset --seed"
        )
        return 1
    val_file = resolve_path(cfg, args.val_file) if args.val_file else None
    result = sft_scratch(
        base_model=base,
        train_file=train_file,
        val_file=val_file,
        out_path=out,
        epochs=args.epochs,
        max_len=args.max_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_examples=args.max_examples,
        threads=args.threads,
        device=args.device,
        seed=args.seed,
    )
    print("\nChat:")
    print(f"  sllm scratch chat --model {result['model']}")
    return 0


def cmd_scratch_chat(cfg: dict, args) -> int:
    from sllm.scratch.chat import run_chat

    return run_chat(
        args.model,
        cfg,
        collection=args.collection,
        use_rag=not args.no_rag,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )


def cmd_scratch_sample(cfg: dict, args) -> int:
    from sllm.scratch.chat import resolve_model_path
    from sllm.scratch.generate import generate_text
    from sllm.scratch.output import safe_text

    model_path = resolve_model_path(args.model)
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}\nRun sllm scratch train first.")
        return 1
    prompt = " ".join(args.prompt)
    text = generate_text(
        model_path,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    print(safe_text(text))
    return 0


def cmd_doctor(cfg: dict, args) -> int:
    from sllm.doctor import run_doctor

    return run_doctor(cfg)


def _reconfigure_console() -> None:
    """Prefer UTF-8 output; legacy Windows code pages may lack model glyphs."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _reconfigure_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        return int(args.func(cfg, args) or 0)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("SLLM_DEBUG"):
            raise
        Console().print(f"[red]Error:[/red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
