"""Ollama chat session with optional RAG context and slash commands."""

from __future__ import annotations

from typing import Iterator

from rich.console import Console
from rich.markup import escape

from sllm.config import get
from sllm.rag.ingest import ingest_path
from sllm.rag.retriever import Retriever
from sllm.rag.store import SearchHit


def make_client(cfg: dict):
    from ollama import Client

    return Client(host=get(cfg, "ollama.host", "http://127.0.0.1:11434"))


def list_models(client) -> list[str]:
    response = client.list()
    models = getattr(response, "models", None)
    if models is None and isinstance(response, dict):
        models = response.get("models", [])
    names: list[str] = []
    for model in models or []:
        name = getattr(model, "model", None) or getattr(model, "name", None)
        if name is None and isinstance(model, dict):
            name = model.get("model") or model.get("name")
        if name:
            names.append(str(name))
    return names


def _normalize_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def ensure_model(client, model: str, console: Console) -> None:
    try:
        models = [_normalize_model(m) for m in list_models(client)]
    except Exception as exc:  # noqa: BLE001 - surface a helpful message instead
        raise RuntimeError(
            "Cannot reach Ollama at the configured host.\n"
            "  Start it with:  ollama serve\n"
            "  Or install it:  winget install Ollama.Ollama\n"
            f"  Underlying error: {exc}"
        ) from exc
    if _normalize_model(model) not in models:
        console.print(
            f"[yellow]Model '{model}' is not downloaded yet.[/yellow] "
            f"Run: [bold]ollama pull {model}[/bold]"
        )


def _extract_content(part) -> str:
    message = getattr(part, "message", None)
    if message is None and isinstance(part, dict):
        message = part.get("message")
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return content or ""


class ChatSession:
    def __init__(
        self,
        cfg: dict,
        collection: str | None = None,
        use_rag: bool = True,
        model: str | None = None,
        top_k: int | None = None,
        console: Console | None = None,
    ):
        self.cfg = cfg
        self.console = console or Console()
        self.client = make_client(cfg)
        self.model = model or get(cfg, "ollama.model", "qwen2.5-coder:1.5b")
        self.collection = collection or get(cfg, "rag.collection", "default")
        self.use_rag = use_rag
        self.retriever: Retriever | None = None
        self.history: list[dict] = []
        self.last_hits: list[SearchHit] = []
        self._top_k = int(top_k or get(cfg, "rag.retrieve.top_k", 6))
        ensure_model(self.client, self.model, self.console)
        if self.use_rag:
            self._ensure_retriever()

    # ------------------------------------------------------------------ setup
    def _ensure_retriever(self) -> Retriever:
        if self.retriever is None:
            with self.console.status("[dim]Loading embedding model...[/dim]"):
                self.retriever = Retriever(self.cfg)
        return self.retriever

    def _store_counts(self) -> tuple[int, int]:
        retriever = self._ensure_retriever()
        return retriever.store.counts(self.collection)

    # ------------------------------------------------------------------- chat
    def _ollama_options(self) -> dict:
        configured = get(self.cfg, "ollama.options", {}) or {}
        return {key: value for key, value in configured.items() if value is not None}

    def _trim_history(self) -> None:
        limit = int(get(self.cfg, "ollama.history_max_chars", 6000))
        total = sum(len(m["content"]) for m in self.history)
        while total > limit and len(self.history) >= 2:
            removed = self.history.pop(0)
            total -= len(removed["content"])

    def stream_answer(self, question: str) -> Iterator[str]:
        hits: list[SearchHit] = []
        if self.use_rag:
            retriever = self._ensure_retriever()
            chunks, files = retriever.store.counts(self.collection)
            if chunks == 0:
                self.console.print(
                    f"[yellow]Collection '{self.collection}' is empty. "
                    f"Index something with: sllm ingest --path . --collection "
                    f"{self.collection}[/yellow]"
                )
            else:
                with self.console.status("[dim]Searching index...[/dim]"):
                    hits = retriever.retrieve(
                        question, collection=self.collection, top_k=self._top_k
                    )
                if hits:
                    sources = ", ".join(
                        f"{hit.path} ({hit.score:.2f})" for hit in hits
                    )
                    self.console.print(f"[dim]context: {escape(sources)}[/dim]")
        self.last_hits = hits

        retriever_messages = (
            self._ensure_retriever().build_messages(question, hits, self.history)
            if self.use_rag
            else [
                {"role": "system", "content": get(self.cfg, "rag.system_prompt")},
                *self.history,
                {"role": "user", "content": question},
            ]
        )

        collected: list[str] = []
        stream = self.client.chat(
            model=self.model,
            messages=retriever_messages,
            stream=True,
            options=self._ollama_options(),
        )
        for part in stream:
            content = _extract_content(part)
            if content:
                collected.append(content)
                yield content

        answer = "".join(collected)
        if answer:
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            self._trim_history()

    def ask(self, question: str) -> str:
        chunks: list[str] = []
        for token in self.stream_answer(question):
            self.console.print(token, end="", markup=False, highlight=False)
            chunks.append(token)
        self.console.print()
        return "".join(chunks)

    # -------------------------------------------------------------- commands
    def handle_command(self, line: str) -> bool:
        """Handle a slash command. Returns False when the session should end."""
        command, _, argument = line[1:].partition(" ")
        command = command.lower().strip()
        argument = argument.strip()

        if command in {"quit", "exit", "q"}:
            return False
        if command in {"help", "h", "?"}:
            self.console.print(
                "[bold]Commands[/bold]\n"
                "  /index <path> [collection]  index a folder or file\n"
                "  /stats                      show index statistics\n"
                "  /rag on|off                 toggle retrieval for this session\n"
                "  /k <n>                      number of retrieved chunks\n"
                "  /model <name>               switch the Ollama model\n"
                "  /sources                    show sources used for the last answer\n"
                "  /clear                      clear conversation history\n"
                "  /quit                       exit"
            )
            return True
        if command == "clear":
            self.history.clear()
            self.console.print("[dim]History cleared.[/dim]")
            return True
        if command == "stats":
            try:
                chunks, files = self._store_counts()
                self.console.print(
                    f"Collection [bold]{escape(self.collection)}[/bold]: "
                    f"{chunks} chunks from {files} files"
                )
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]{escape(str(exc))}[/red]")
            return True
        if command == "rag":
            if argument in {"on", "off"}:
                self.use_rag = argument == "on"
                if self.use_rag:
                    self._ensure_retriever()
                self.console.print(f"[dim]RAG {argument}.[/dim]")
            else:
                self.console.print("[yellow]Usage: /rag on|off[/yellow]")
            return True
        if command == "k":
            try:
                self._top_k = max(1, min(20, int(argument)))
                self.console.print(f"[dim]top_k = {self._top_k}[/dim]")
            except ValueError:
                self.console.print("[yellow]Usage: /k <number>[/yellow]")
            return True
        if command == "model":
            if argument:
                self.model = argument
                ensure_model(self.client, self.model, self.console)
                self.console.print(f"[dim]model = {escape(self.model)}[/dim]")
            else:
                self.console.print("[yellow]Usage: /model <name>[/yellow]")
            return True
        if command == "sources":
            if not self.last_hits:
                self.console.print("[dim]No sources for the last answer.[/dim]")
            for index, hit in enumerate(self.last_hits, start=1):
                self.console.print(
                    f"[{index}] {escape(hit.path)} lines {hit.start_line}-"
                    f"{hit.end_line} score={hit.score:.3f}"
                )
            return True
        if command == "index":
            parts = argument.split()
            if not parts:
                self.console.print("[yellow]Usage: /index <path> [collection][/yellow]")
                return True
            path = parts[0]
            collection = parts[1] if len(parts) > 1 else self.collection
            try:
                stats = ingest_path(self.cfg, path, collection=collection)
                self.collection = collection
                if self.retriever is not None:
                    self.retriever.close()
                    self.retriever = None
                self.console.print(f"[green]{stats.summary()}[/green]")
            except Exception as exc:  # noqa: BLE001
                self.console.print(f"[red]{escape(str(exc))}[/red]")
            return True

        self.console.print(f"[yellow]Unknown command: /{escape(command)}[/yellow]")
        return True

    def close(self) -> None:
        if self.retriever is not None:
            self.retriever.close()
            self.retriever = None
