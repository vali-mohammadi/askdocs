# The webhook, step by step

`askdocs serve` answers questions over a folder of documents. When that folder is a git
repository on GitHub, the answers go stale every time someone pushes. The webhook fixes that:
GitHub calls `POST /webhooks/github` on every push, and the service re-indexes the files that
changed.

This page explains each check in the handler and why it is there. The code is in
`src/askdocs/serve.py` (the endpoint), `src/askdocs/jobs.py` (the queue) and
`src/askdocs/live.py` (the index). The tests are in `tests/test_serve.py` and
`tests/test_jobs.py`.

## What happens to one request

```mermaid
flowchart TD
    A[POST /webhooks/github] --> B{signature valid?}
    B -- no --> C[401]
    B -- yes --> D{event is push?}
    D -- no --> E[200, ignored]
    D -- yes --> F{delivery id seen before?}
    F -- yes --> G[200, duplicate]
    F -- no --> H[insert job row, answer 202]
    H --> I[worker: git pull, re-index changed files]
    I -- fails --> J[wait, retry, give up after 4 tries]
```

## 1. Verify the signature, over the raw bytes

Anyone on the internet can send a POST to a public URL. The endpoint must know that a request
really comes from GitHub before it does any work.

When you create the webhook you give GitHub a secret. GitHub computes HMAC-SHA256 of the request
body with that secret and sends it in the `X-Hub-Signature-256` header, as `sha256=<hex>`. The
service does the same computation and compares. Only someone who has the secret can produce a
matching value.

Two details matter:

- The HMAC is computed over the exact bytes that arrived. The handler reads `request.body()`
  first and parses JSON only after the check. If you parse and re-serialise, the spacing or key
  order can change, the bytes differ and valid requests fail. A test sends the same JSON with
  different spacing and expects 401.
- The comparison uses `hmac.compare_digest`. A normal `==` stops at the first different
  character, so the response time leaks how many leading characters were right, and an attacker
  can guess a signature one character at a time. `compare_digest` takes the same time wherever
  the difference is.

A missing header, an empty header, a `sha1=` header and a wrong signature all get 401 and
nothing is queued. The service refuses to start when no secret is set, so there is no mode where
the check is silently off.

The `ping` event that GitHub sends when you create the webhook goes through the same check.

## 2. Use the delivery id as an idempotency key

GitHub gives every delivery a unique id in `X-GitHub-Delivery`. The same delivery can arrive
more than once: a person can press "Redeliver" in the GitHub settings, or a retry tool can send
it again after a timeout.

The job table has a UNIQUE constraint on the key, and the handler inserts with
`INSERT OR IGNORE`. The database decides whether the delivery is new, in one statement, so two
copies that arrive at the same moment cannot both get in. The first gets 202. The second gets
200 with `"duplicate": true` and nothing else happens.

This also limits replay. GitHub does not sign a timestamp, so a captured request stays valid
for as long as the secret does. With the delivery id stored, sending the captured request again
does nothing.

## 3. Answer fast, work later

GitHub waits 10 seconds for a response and marks the delivery as failed after that. A re-index
can take longer (a `git pull`, then embedding new text). So the handler only verifies, writes
one row and answers 202 Accepted, which means "I have it, I have not done it yet". A worker
thread does the work.

## 4. Keep the queue in SQLite

An in-memory queue loses its jobs when the process restarts. The request was already answered
with 202, so GitHub will not send it again, and the index stays stale until the next push.

The queue is one SQLite table: key, payload, status (`queued`, `running`, `done`, `failed`),
attempts, `run_after` and the last error. A job is on disk before the 202 goes out.

On start, every row still marked `running` goes back to `queued`. A job that was running when
the process died did not finish, so it runs again. This means a job can run twice. That is
safe here because the job is idempotent: "make the index match the folder" gives the same
result however often it runs.

## 5. Retry with backoff, then give up

A re-index can fail for reasons that pass: the network drops during `git pull`, the disk is
busy. The worker catches the error, records it and queues the job again with a wait that
doubles each time (2, 4, 8 seconds). After 4 tries the job is marked `failed` and left alone,
with the error text in the row. Retrying forever would hide a real problem and keep the worker
busy. `GET /healthz` shows the job counts by status, so a failed job is visible.

## 6. Redo only what changed

The index remembers a SHA-256 of each file. A refresh hashes every file, and re-chunks and
re-embeds only the ones whose hash changed or that are new. Files that were deleted are
dropped. It compares content, and does not trust the file list in the webhook payload, so it
is also right after a missed delivery or a manual edit.

The BM25 part is rebuilt from all passages each time, because its word statistics depend on
the whole collection. That takes milliseconds. The embeddings are the slow part, and those are
reused.

Searches never wait for a refresh. The refresh builds a new snapshot and swaps it in when it
is complete, so a question asked during a refresh is answered from the old index.

## Try it locally

```bash
uv sync --extra serve
export ASKDOCS_WEBHOOK_SECRET="$(openssl rand -hex 32)"   # the same value goes into GitHub
uv run askdocs serve --docs path/to/docs-repo --pull
```

In the GitHub repository: Settings, Webhooks, Add webhook. Payload URL
`https://<your host>/webhooks/github`, content type `application/json`, the secret from above,
"Just the push event". For local testing GitHub needs a public URL that forwards to port 8000.

## What this does not do

- One process, one worker. Two server processes would each need their own index refresh. The
  queue itself is safe for that (claiming a job is one atomic UPDATE), but the index lives in
  memory.
- The index is rebuilt from the folder when the service starts. It is not stored on disk.
- No rate limit on `/ask`, and no login. Put it behind something that has both before it faces
  the internet.
- I tested this with the Starlette test client and signed requests I built myself. I did not
  register it with a live GitHub repository.
