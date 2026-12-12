"""Language-aware text chunking for code and documentation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

EXT_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cxx": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "bash",
    ".ps1": "powershell",
    ".sql": "sql",
    ".md": "markdown",
    ".markdown": "markdown",
    ".mdx": "markdown",
    ".rst": "markdown",
    ".html": "html",
    ".css": "css",
    ".scss": "css",
    ".toml": "config",
    ".yaml": "config",
    ".yml": "config",
    ".json": "config",
    ".ini": "config",
    ".cfg": "config",
    ".txt": "text",
}

# Lines that start a logical block when they appear at column 0.
_BLOCK_START = re.compile(
    r"^(?:"
    r"async\s+def\s|def\s|class\s|"
    r"function\s|export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let|interface|type)\b|"
    r"public\s+|private\s+|protected\s+|internal\s+|"
    r"pub\s+(?:async\s+)?fn\s|fn\s|impl\s|struct\s|enum\s|trait\s|"
    r"func\s|package\s|"
    r"type\s+\w+\s*=|const\s+\w+\s*=|let\s+\w+\s*=|module\.exports\b"
    r")"
)

_MD_HEADING = re.compile(r"^#{1,4}\s")


@dataclass
class Chunk:
    path: str
    language: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str


def language_for(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    return EXT_LANG.get(suffix, "text")


def is_supported(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in EXT_LANG


def _block_ranges(lines: list[str], language: str) -> list[tuple[int, int]]:
    starts: list[int] = []
    if language == "markdown":
        starts = [i for i, line in enumerate(lines) if _MD_HEADING.match(line)]
    else:
        starts = [
            i
            for i, line in enumerate(lines)
            if line and not line[0].isspace() and _BLOCK_START.match(line)
        ]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    starts = sorted(set(starts))
    ends = starts[1:] + [len(lines)]
    return list(zip(starts, ends))


def _hard_split(
    lines: list[str], start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Split a large block at blank lines when possible."""
    out: list[tuple[int, int]] = []
    block_start = start
    chars = 0
    for i in range(start, end):
        chars += len(lines[i]) + 1
        if chars < max_chars or i == block_start:
            continue
        cut = i + 1
        # Prefer cutting on a blank line within the last 40 lines.
        for j in range(i, max(block_start, i - 40), -1):
            if not lines[j].strip():
                cut = j + 1
                break
        if cut <= block_start:
            cut = i + 1
        out.append((block_start, cut))
        block_start = cut
        chars = sum(len(lines[k]) + 1 for k in range(block_start, i + 1))
    if block_start < end:
        out.append((block_start, end))
    return out


def _windows(
    lines: list[str], language: str, max_chars: int
) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end = 0
    cur_chars = 0

    for block_start, block_end in _block_ranges(lines, language):
        size = sum(len(lines[i]) + 1 for i in range(block_start, block_end))
        if size > max_chars:
            if cur_start is not None:
                windows.append((cur_start, cur_end))
                cur_start, cur_chars = None, 0
            windows.extend(_hard_split(lines, block_start, block_end, max_chars))
            continue
        if cur_start is None:
            cur_start, cur_end, cur_chars = block_start, block_end, size
        elif cur_chars + size > max_chars:
            windows.append((cur_start, cur_end))
            cur_start, cur_end, cur_chars = block_start, block_end, size
        else:
            cur_end = block_end
            cur_chars += size

    if cur_start is not None:
        windows.append((cur_start, cur_end))
    return windows


def chunk_text(
    text: str,
    path: str,
    max_chars: int = 1400,
    overlap_lines: int = 8,
) -> list[Chunk]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return []

    language = language_for(path)
    windows = _windows(lines, language, max_chars)
    chunks: list[Chunk] = []
    for start, end in windows:
        display_start = start
        if chunks and overlap_lines > 0:
            display_start = max(0, start - overlap_lines)
        body = "\n".join(lines[display_start:end]).strip("\n")
        if not body.strip():
            continue
        chunks.append(
            Chunk(
                path=path,
                language=language,
                start_line=display_start + 1,
                end_line=end,
                text=body,
            )
        )
    return chunks
