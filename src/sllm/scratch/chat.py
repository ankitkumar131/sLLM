"""Interactive chat with the from-scratch model (optional RAG)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
from rich.console import Console
from rich.markup import escape

from sllm.config import get, project_root
from sllm.scratch.model import generate, load_checkpoint
from sllm.scratch.prompting import build_inference_prompt

DEFAULT_SYSTEM = (
    "You are sLLM, a concise coding assistant. Write short, correct Python and "
    "say when you are unsure."
)


class ScratchChat:
    def __init__(
        self,
        model_path: str | Path,
        collection: str | None = None,
        use_rag: bool = False,
        cfg: dict | None = None,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        max_new_tokens: int = 200,
        seed: int = 1337,
        retrieval_k: int | None = None,
        console: Console | None = None,
    ):
        self.console = console or Console()
        self.cfg = cfg or {}
        self.model_path = Path(model_path)
        self.collection = collection or get(self.cfg, "rag.collection", "default")
        self.use_rag = use_rag
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.retrieval_k = int(
            retrieval_k or get(self.cfg, "rag.retrieve.top_k", 6)
        )
        self.retriever = None
        self.sources: list = []
        self._load(self.model_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}\n"
                "Train one first:\n"
                "  sllm scratch prepare --path <corpus>\n"
                "  sllm scratch train"
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.tokenizer, self.payload = load_checkpoint(path, device=device)
        self.device = device
        self.system = DEFAULT_SYSTEM

    def _ensure_retriever(self):
        if self.retriever is None:
            from sllm.rag.retriever import Retriever

            self.retriever = Retriever(self.cfg)
        return self.retriever

    def _context(self, question: str) -> str:
        self.sources = []
        if not self.use_rag:
            return ""
        retriever = self._ensure_retriever()
        hits = retriever.retrieve(question, collection=self.collection, top_k=self.retrieval_k)
        if not hits:
            return ""
        self.sources = hits
        blocks = []
        budget = 800
        used = 0
        for hit in hits:
            block = f"{hit.path} (lines {hit.start_line}-{hit.end_line}):\n{hit.text}\n"
            if used + len(block) > budget:
                break
            blocks.append(block)
            used += len(block)
        return "\n".join(blocks)

    def _prompt(self, question: str) -> str:
        context = self._context(question)
        user = question
        if context:
            user = (
                "Repository context:\n"
                f"{context}\n"
                f"Question: {question}"
            )
        prompt = build_inference_prompt(self.system, user)
        limit = self.model.config.block_size
        if len(prompt) > limit:
            prompt = prompt[-limit:]
        return prompt

    def stream(self, question: str) -> Iterator[str]:
        prompt = self._prompt(question)
        ids = self.tokenizer.encode(prompt)
        generator_device = self.device
        torch_generator = torch.Generator(device=generator_device)
        torch_generator.manual_seed(self.seed)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        produced = 0
        for token in generate(
            self.model,
            idx,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            eot_id=self.tokenizer.eot_id,
            generator=torch_generator,
        ):
            if token == self.tokenizer.eot_id:
                break
            text = self.tokenizer.decode([token])
            if text:
                produced += 1
                yield text

    def ask(self, question: str) -> str:
        pieces = []
        for piece in self.stream(question):
            self.console.print(piece, end="", markup=False, highlight=False, soft_wrap=True)
            pieces.append(piece)
        self.console.print()
        return "".join(pieces)

    def handle_command(self, line: str) -> bool:
        command, _, argument = line[1:].partition(" ")
        command = command.lower().strip()
        argument = argument.strip()
        if command in {"quit", "exit", "q"}:
            return False
        if command in {"help", "h", "?"}:
            self.console.print(
                "[bold]Commands[/bold]\n"
                "  /rag on|off       toggle retrieval\n"
                "  /temp <float>     sampling temperature\n"
                "  /topk <int>       top-k sampling\n"
                "  /max <int>        max new characters\n"
                "  /sources          sources used for the last answer\n"
                "  /model <path>     load another scratch checkpoint\n"
                "  /stats            collection statistics\n"
                "  /quit"
            )
            return True
        if command == "rag":
            if argument in {"on", "off"}:
                self.use_rag = argument == "on"
                self.console.print(f"[dim]RAG {argument}.[/dim]")
            else:
                self.console.print("[yellow]Usage: /rag on|off[/yellow]")
            return True
        if command == "temp":
            try:
                self.temperature = max(0.0, float(argument))
                self.console.print(f"[dim]temperature = {self.temperature}[/dim]")
            except ValueError:
                self.console.print("[yellow]Usage: /temp 0.8[/yellow]")
            return True
        if command == "topk":
            try:
                self.top_k = max(1, int(argument))
                self.console.print(f"[dim]top_k = {self.top_k}[/dim]")
            except ValueError:
                self.console.print("[yellow]Usage: /topk 40[/yellow]")
            return True
        if command == "max":
            try:
                self.max_new_tokens = max(1, int(argument))
                self.console.print(f"[dim]max_new_tokens = {self.max_new_tokens}[/dim]")
            except ValueError:
                self.console.print("[yellow]Usage: /max 200[/yellow]")
            return True
        if command == "sources":
            if not self.sources:
                self.console.print("[dim]No sources for the last answer.[/dim]")
            for index, hit in enumerate(self.sources, start=1):
                self.console.print(
                    f"[{index}] {escape(hit.path)} lines {hit.start_line}-"
                    f"{hit.end_line} score={hit.score:.3f}"
                )
            return True
        if command == "model":
            if not argument:
                self.console.print("[yellow]Usage: /model models/scratch-sft.pt[/yellow]")
                return True
            try:
                self._load(Path(argument))
                self.console.print(f"[dim]loaded {argument}[/dim]")
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]{escape(str(exc))}[/red]")
            return True
        if command == "stats":
            try:
                retriever = self._ensure_retriever()
                chunks, files = retriever.store.counts(self.collection)
                self.console.print(
                    f"Collection [bold]{escape(self.collection)}[/bold]: "
                    f"{chunks} chunks from {files} files"
                )
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]{escape(str(exc))}[/red]")
            return True
        self.console.print(f"[yellow]Unknown command: /{escape(command)}[/yellow]")
        return True

    def close(self) -> None:
        if self.retriever is not None:
            self.retriever.close()
            self.retriever = None


def resolve_model_path(path: str | Path | None) -> Path:
    if path:
        return Path(path)
    sft = project_root() / "models" / "scratch-sft.pt"
    if sft.exists():
        return sft
    return project_root() / "models" / "scratch-base.pt"


def run_chat(
    model_path: str | Path | None,
    cfg: dict,
    collection: str | None,
    use_rag: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int,
    retrieval_k: int | None = None,
) -> int:
    console = Console()
    path = resolve_model_path(model_path)
    try:
        session = ScratchChat(
            path,
            collection=collection,
            use_rag=use_rag,
            cfg=cfg,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            retrieval_k=retrieval_k,
            console=console,
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]{escape(str(exc))}[/red]")
        return 1

    stage = session.payload.get("stage", "?")
    console.print(
        "[bold]sLLM own model[/bold] [green](trained from scratch)[/green]  "
        f"checkpoint=[cyan]{path}[/cyan]"
    )
    console.print(
        f"  stage={stage}  params={session.model.num_parameters():,}  "
        f"rag={'on' if use_rag else 'off'}  retrieval_k={session.retrieval_k}"
    )
    console.print(
        "[dim]Your tokenizer, weights, and training loop. "
        "Pretrained baseline: sllm chat --baseline | /help for commands, /quit to exit.[/dim]\n"
    )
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
            if session.sources:
                console.print(
                    "[dim]sources: "
                    + ", ".join(hit.path for hit in session.sources)
                    + "[/dim]"
                )
            try:
                for piece in session.stream(line):
                    console.print(
                        piece, end="", markup=False, highlight=False, soft_wrap=True
                    )
                console.print()
            except KeyboardInterrupt:
                console.print("\n[dim]interrupted[/dim]")
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]{escape(str(exc))}[/red]")
    finally:
        session.close()
    return 0
