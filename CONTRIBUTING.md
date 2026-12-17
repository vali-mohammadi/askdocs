# Contributing

Issues and pull requests are welcome.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the change.
- A change to retrieval, chunking or the answer prompt needs a test, and a note in `docs/evaluation.md` if it changes how the numbers are produced.

## Run the checks

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest      # no API key, no network
uv run askdocs demo
```

## Changing a result

The numbers in the README come from `results/test/`. Model replies are cached in `results/cache/`, so `uv run askdocs eval` rebuilds the tables without a key. If a change affects the numbers, rebuild the tables, commit them, and update the README from them. New model calls need `ANTHROPIC_API_KEY` or the Claude Code CLI, and cost money.
