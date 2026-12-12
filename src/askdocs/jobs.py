"""A small job queue in SQLite: jobs survive a restart, retry with backoff, then give up."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,          -- idempotency key, for example the webhook delivery id
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',  -- queued, running, done, failed
    attempts INTEGER NOT NULL DEFAULT 0,
    run_after REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    created REAL NOT NULL,
    updated REAL NOT NULL
)
"""


@dataclass(frozen=True)
class Job:
    id: int
    key: str
    payload: dict
    status: str
    attempts: int
    run_after: float
    last_error: str | None


class Queue:
    def __init__(
        self,
        path: Path | str,
        max_attempts: int = 4,
        backoff: float = 2.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.clock = clock
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(SCHEMA)
        # A job that was running when the process died was not finished. Queue it again.
        self.db.execute(
            "UPDATE jobs SET status = 'queued', updated = ? WHERE status = 'running'",
            (self.clock(),),
        )

    def enqueue(self, key: str, payload: dict) -> bool:
        """Add a job. Returns False, and adds nothing, when this key was seen before."""
        now = self.clock()
        with self.lock:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO jobs (key, payload, created, updated) VALUES (?, ?, ?, ?)",
                (key, json.dumps(payload), now, now),
            )
        return cursor.rowcount == 1

    def claim(self) -> Job | None:
        """Take the oldest job that is due and mark it running."""
        now = self.clock()
        with self.lock:
            row = self.db.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated = ? "
                "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND run_after <= ? "
                "ORDER BY id LIMIT 1) RETURNING *",
                (now, now),
            ).fetchone()
        return self.job(row) if row else None

    def finish(self, job: Job) -> None:
        with self.lock:
            self.db.execute(
                "UPDATE jobs SET status = 'done', last_error = NULL, updated = ? WHERE id = ?",
                (self.clock(), job.id),
            )

    def fail(self, job: Job, error: str) -> str:
        """Queue the job again after a growing wait, or mark it failed after the last try."""
        now = self.clock()
        gave_up = job.attempts >= self.max_attempts
        status = "failed" if gave_up else "queued"
        wait = 0.0 if gave_up else self.backoff * 2 ** (job.attempts - 1)
        with self.lock:
            self.db.execute(
                "UPDATE jobs SET status = ?, run_after = ?, last_error = ?, updated = ? "
                "WHERE id = ?",
                (status, now + wait, error[:500], now, job.id),
            )
        return status

    def get(self, key: str) -> Job | None:
        row = self.db.execute("SELECT * FROM jobs WHERE key = ?", (key,)).fetchone()
        return self.job(row) if row else None

    def counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        return {row["status"]: row["n"] for row in rows}

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def job(row: sqlite3.Row) -> Job:
        return Job(row["id"], row["key"], json.loads(row["payload"]), row["status"],
                   row["attempts"], row["run_after"], row["last_error"])  # fmt: skip


def run_one(queue: Queue, handler: Callable[[dict], None]) -> Job | None:
    """Claim one due job and run it. Returns the job, or None when nothing was due."""
    job = queue.claim()
    if job is None:
        return None
    try:
        handler(job.payload)
    except Exception as error:  # noqa: BLE001 - any failure of the handler means "try again"
        queue.fail(job, f"{type(error).__name__}: {error}")
    else:
        queue.finish(job)
    return job


class Worker(threading.Thread):
    """Runs due jobs one at a time until stopped."""

    def __init__(self, queue: Queue, handler: Callable[[dict], None], poll: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.queue = queue
        self.handler = handler
        self.poll = poll
        self.stopping = threading.Event()

    def run(self) -> None:
        while not self.stopping.is_set():
            if run_one(self.queue, self.handler) is None:
                self.stopping.wait(self.poll)

    def stop(self) -> None:
        self.stopping.set()
        self.join(timeout=5)
