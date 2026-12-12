"""An index over a folder that can be refreshed: only files whose content changed are redone."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import retrieve
from .chunk import Passage, passages_from_file

SUFFIXES = {".md", ".txt"}


@dataclass(frozen=True)
class Entry:
    digest: str
    passages: tuple[Passage, ...]
    matrix: np.ndarray | None  # one embedding row per passage, when an embedder is set


@dataclass(frozen=True)
class Snapshot:
    passages: tuple[Passage, ...]
    retriever: retrieve.Retriever | None


class LiveIndex:
    def __init__(
        self, folder: Path, embedder: retrieve.Embedder | None = None, max_words: int = 120
    ) -> None:
        self.folder = folder
        self.embedder = embedder
        self.max_words = max_words
        self.entries: dict[str, Entry] = {}
        self.snapshot = Snapshot((), None)
        self.lock = threading.Lock()  # one refresh at a time; searches never wait for it

    def refresh(self) -> dict[str, list[str]]:
        """Bring the index in line with the folder. Returns which files were touched."""
        with self.lock:
            paths = sorted(
                p for p in self.folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
            )
            report: dict[str, list[str]] = {"added": [], "changed": [], "removed": [], "kept": []}
            entries: dict[str, Entry] = {}
            for path in paths:
                name = path.relative_to(self.folder).as_posix()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                old = self.entries.get(name)
                if old and old.digest == digest:
                    entries[name] = old
                    report["kept"].append(name)
                    continue
                passages = tuple(passages_from_file(path, name, self.max_words))
                matrix = None
                if self.embedder and passages:
                    matrix = self.embedder.encode([p.indexed for p in passages])
                entries[name] = Entry(digest, passages, matrix)
                report["changed" if old else "added"].append(name)
            report["removed"] = sorted(set(self.entries) - set(entries))
            self.entries = entries
            self.snapshot = self.build(entries)
            return report

    def build(self, entries: dict[str, Entry]) -> Snapshot:
        passages = tuple(p for e in entries.values() for p in e.passages)
        if not passages:
            return Snapshot((), None)
        texts = [p.indexed for p in passages]
        # BM25 statistics depend on the whole collection, so it is rebuilt. That costs
        # milliseconds. The embeddings are the slow part, and those are reused per file.
        retriever: retrieve.Retriever = retrieve.BM25(texts)
        if self.embedder:
            matrix = np.vstack([e.matrix for e in entries.values() if e.matrix is not None])
            dense = retrieve.Embedding(texts, self.embedder, matrix)
            retriever = retrieve.Hybrid([retriever, dense])
        return Snapshot(passages, retriever)

    def search(self, query: str, k: int) -> list[Passage]:
        snapshot = self.snapshot  # a refresh swaps the whole snapshot, never edits it
        if snapshot.retriever is None:
            return []
        return [snapshot.passages[i] for i in snapshot.retriever.search(query, k)]
