"""Turn documents into passages small enough to search and to show as a source."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
HEADING = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass(frozen=True)
class Passage:
    id: str  # unique, for example "returns.md#2"
    source: str  # file name or article title
    text: str
    parent: str = ""  # the paragraph or section it was cut from
    heading: str = ""

    @property
    def indexed(self) -> str:
        """What the retrievers see: the heading gives a short passage its context."""
        return f"{self.heading}. {self.text}" if self.heading else self.text


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def chunk(text: str, max_words: int = 120, overlap: int = 1) -> list[str]:
    """Pack whole sentences into chunks of at most `max_words` words.

    Consecutive chunks share `overlap` sentences, so a fact that needs the sentence before it
    is not cut off from it. `max_words=0` keeps the text in one piece.
    """
    parts = sentences(text)
    if max_words <= 0 or sum(len(s.split()) for s in parts) <= max_words:
        return [text.strip()] if text.strip() else []
    chunks: list[str] = []
    start = 0
    while start < len(parts):
        end, words = start, 0
        while end < len(parts) and (end == start or words + len(parts[end].split()) <= max_words):
            words += len(parts[end].split())
            end += 1
        chunks.append(" ".join(parts[start:end]))
        if end >= len(parts):
            break
        start = max(end - overlap, start + 1)
    return chunks


def sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown at headings. Returns (heading path, body) for every section with text."""
    out: list[tuple[str, str]] = []
    path: list[str] = []
    body: list[str] = []

    def flush() -> None:
        text = " ".join(line.strip() for line in body if line.strip())
        if text:
            out.append((" > ".join(path), text))
        body.clear()

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            level = len(line) - len(line.lstrip("#"))
            del path[level - 1 :]
            path.append(match.group(1).strip())
        else:
            body.append(line)
    flush()
    return out


def passages_from_file(path: Path, name: str, max_words: int = 120) -> list[Passage]:
    out: list[Passage] = []
    for number, (heading, body) in enumerate(sections(path.read_text(encoding="utf-8"))):
        for piece in chunk(body, max_words):
            out.append(Passage(f"{name}#{len(out)}", name, piece, f"{name}#s{number}", heading))
    return out


def load_folder(folder: Path, max_words: int = 120) -> list[Passage]:
    """Read every .md and .txt file under a folder, in a stable order."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".md", ".txt"})
    out: list[Passage] = []
    for path in files:
        out.extend(passages_from_file(path, path.relative_to(folder).as_posix(), max_words))
    return out
