"""Model backends, and a small cache so runs can be replayed without a key."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

CACHE_DIR = Path("results/cache")

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float


class Backend(Protocol):
    def complete(self, system: str, user: str, model: str) -> Completion: ...


class ClaudeCLI:
    """Calls Claude through the Claude Code CLI in print mode: no tools, no user settings."""

    def complete(self, system: str, user: str, model: str) -> Completion:
        started = time.time()
        command = [
            "claude", "-p", "--model", model, "--output-format", "json", "--tools", "",
            "--system-prompt", system, "--strict-mcp-config", "--setting-sources", "",
        ]  # fmt: skip
        proc = subprocess.run(
            command,
            input=user,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            cwd=tempfile.gettempdir(),
            # Every prompt here is different, so writing a prompt cache only adds cost.
            env={**os.environ, "DISABLE_PROMPT_CACHING": "1"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[:500]}")
        events = json.loads(proc.stdout)
        result = events[-1] if isinstance(events, list) else events
        if result.get("is_error"):
            raise RuntimeError(f"claude error: {str(result.get('result'))[:500]}")
        usage = result.get("usage", {})
        return Completion(
            text=result["result"],
            model=model,
            input_tokens=usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cost_usd=result.get("total_cost_usd"),
            seconds=time.time() - started,
        )


class AnthropicAPI:
    """Calls the Messages API directly. Needs ANTHROPIC_API_KEY and the `api` extra."""

    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()

    def complete(self, system: str, user: str, model: str) -> Completion:
        started = time.time()
        message = self.client.messages.create(
            model=model, max_tokens=1024, system=system,
            messages=[{"role": "user", "content": user}],
        )  # fmt: skip
        text = "".join(block.text for block in message.content if block.type == "text")
        return Completion(text, model, message.usage.input_tokens, message.usage.output_tokens,
                          None, time.time() - started)  # fmt: skip


class Replay:
    """Fails on a cache miss. Used when rebuilding results from the committed cache."""

    def complete(self, system: str, user: str, model: str) -> Completion:
        raise RuntimeError("not in cache, and no live backend was asked for (use --live)")


def default_backend() -> Backend:
    return AnthropicAPI() if os.environ.get("ANTHROPIC_API_KEY") else ClaudeCLI()


class Cached:
    def __init__(self, backend: Backend, directory: Path = CACHE_DIR) -> None:
        self.backend = backend
        self.directory = directory

    def path(self, system: str, user: str, model: str) -> Path:
        key = hashlib.sha256(json.dumps([model, system, user]).encode()).hexdigest()[:32]
        return self.directory / model / f"{key}.json"

    def complete(self, system: str, user: str, model: str) -> Completion:
        path = self.path(system, user, model)
        if path.exists():
            return Completion(**json.loads(path.read_text()))
        completion = self.backend.complete(system, user, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(completion), indent=1))
        return completion


def spent(directory: Path = CACHE_DIR) -> float:
    """Total cost of every reply in the cache, as the CLI reported it."""
    total = 0.0
    for path in directory.glob("*/*.json"):
        total += json.loads(path.read_text()).get("cost_usd") or 0.0
    return total
