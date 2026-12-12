"""HTTP service: POST /ask, and a GitHub webhook that keeps the index fresh."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import subprocess
from collections.abc import Callable

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import answer, jobs, llm
from .live import LiveIndex

MAX_BODY = 25 * 1024 * 1024  # GitHub caps webhook payloads at 25 MB


def signature(secret: bytes, body: bytes) -> str:
    return "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()


def verify_signature(secret: bytes, body: bytes, header: str | None) -> bool:
    """Check GitHub's X-Hub-Signature-256 over the raw body, in constant time."""
    if not secret or not header:
        return False
    return hmac.compare_digest(signature(secret, body).encode(), header.encode())


def git_pull(folder: str) -> None:
    subprocess.run(["git", "-C", folder, "pull", "--ff-only", "--quiet"], check=True, timeout=120)


def create_app(
    index: LiveIndex,
    queue: jobs.Queue,
    backend: llm.Backend,
    secret: bytes,
    model: str = llm.HAIKU,
    k: int = 5,
    sync: Callable[[], None] | None = None,
    start_worker: bool = True,
) -> Starlette:
    if not secret:
        raise ValueError("a webhook secret is required")

    def reindex(payload: dict) -> None:
        """The job: bring the documents up to date, then redo the files that changed."""
        if sync:
            sync()
        index.refresh()

    async def ask(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            question = body["question"].strip()
            if not question:
                raise ValueError("empty question")
        except Exception:  # noqa: BLE001 - anything wrong with the body is the caller's error
            return JSONResponse({"error": 'send JSON like {"question": "..."}'}, status_code=400)
        shown = index.search(question, k)
        reply = await run_in_threadpool(answer.ask, question, shown, backend, model)
        out: dict = {"status": reply.status}
        if reply.answered:
            out["answer"] = reply.text
            if reply.passage:
                out["source"] = reply.passage.source
                out["passage"] = reply.passage.text
        return JSONResponse(out)

    async def github(request: Request) -> JSONResponse:
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            return JSONResponse({"error": "payload too large"}, status_code=413)
        body = await request.body()  # the exact bytes GitHub signed, before any parsing
        if not verify_signature(secret, body, request.headers.get("x-hub-signature-256")):
            return JSONResponse({"error": "bad or missing signature"}, status_code=401)
        event = request.headers.get("x-github-event", "")
        if event == "ping":
            return JSONResponse({"ok": True, "event": "ping"})
        if event != "push":
            return JSONResponse({"ok": True, "ignored": event})
        delivery = request.headers.get("x-github-delivery")
        if not delivery:
            return JSONResponse({"error": "missing X-GitHub-Delivery"}, status_code=400)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return JSONResponse({"error": "body is not JSON"}, status_code=400)
        job = {"ref": payload.get("ref"), "after": payload.get("after")}
        if not queue.enqueue(delivery, job):
            return JSONResponse({"ok": True, "duplicate": True, "delivery": delivery})
        return JSONResponse({"ok": True, "queued": True, "delivery": delivery}, status_code=202)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"passages": len(index.snapshot.passages), "jobs": queue.counts()})

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        worker = jobs.Worker(queue, reindex) if start_worker else None
        if worker:
            worker.start()
        yield
        if worker:
            worker.stop()

    app = Starlette(
        routes=[
            Route("/ask", ask, methods=["POST"]),
            Route("/webhooks/github", github, methods=["POST"]),
            Route("/healthz", health, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
    app.state.reindex = reindex
    return app
