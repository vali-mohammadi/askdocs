import json

import numpy as np
import pytest
from starlette.testclient import TestClient

from askdocs import jobs, llm, retrieve, serve
from askdocs.live import LiveIndex

SECRET = b"test-secret-not-a-real-one"
PUSH = json.dumps({"ref": "refs/heads/main", "after": "abc123"}).encode()


class CountingEmbedder:
    """Counts what it is asked to embed, so a test can see what was redone."""

    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        rows = []
        for text in texts:
            row = np.zeros(64)
            for token in retrieve.tokenize(text):
                row[hash(token) % 64] += 1.0
            rows.append(row / (np.linalg.norm(row) or 1.0))
        return np.array(rows)


class Quoting:
    """A stand-in model: answers with the first passage when it shares a word with the
    question, and refuses otherwise."""

    def complete(self, system, user, model):
        question = user.rsplit("Question: ", 1)[-1]
        first = user.split("[1] ", 1)[1].split("\n\n")[0] if "[1] " in user else ""
        words = set(retrieve.tokenize(question)) - {"what", "is", "the", "how", "do", "i"}
        if words & set(retrieve.tokenize(first)):
            body = {"status": "answered", "answer": first.split(") ", 1)[1], "passage": 1}
        else:
            body = {"status": "not_in_documents"}
        return llm.Completion(json.dumps(body), model, 1, 1, 0.0, 0.0)


@pytest.fixture
def setup(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "shipping.md").write_text("# Shipping\n\nShipping takes 3 days.")
    (docs / "returns.md").write_text("# Returns\n\nReturns are accepted within 30 days.")
    embedder = CountingEmbedder()
    index = LiveIndex(docs, embedder)
    index.refresh()
    queue = jobs.Queue(tmp_path / "jobs.sqlite")
    app = serve.create_app(index, queue, Quoting(), SECRET, start_worker=False)
    return docs, embedder, index, queue, app, TestClient(app)


def post(client, body=PUSH, secret=SECRET, delivery="d-1", event="push", sign=None):
    headers = {"X-GitHub-Event": event, "Content-Type": "application/json"}
    if delivery:
        headers["X-GitHub-Delivery"] = delivery
    if secret is not None:
        headers["X-Hub-Signature-256"] = serve.signature(secret, body) if sign is None else sign
    return client.post("/webhooks/github", content=body, headers=headers)


def test_signature_matches_the_example_in_the_github_docs():
    # https://docs.github.com/en/webhooks/using-webhooks/validating-webhook-deliveries
    expected = "sha256=757107ea0eb2509fc211221cce984b8a37570b6d7586c22c46f4379c8b043e17"
    assert serve.signature(b"It's a Secret to Everybody", b"Hello, World!") == expected
    assert serve.verify_signature(b"It's a Secret to Everybody", b"Hello, World!", expected)


def test_a_valid_push_is_accepted_and_queued(setup):
    *_, queue, _, client = setup
    response = post(client)
    assert response.status_code == 202
    assert response.json() == {"ok": True, "queued": True, "delivery": "d-1"}
    assert queue.get("d-1").payload == {"ref": "refs/heads/main", "after": "abc123"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"secret": None},  # no signature header
        {"secret": b"another-secret"},  # signed with the wrong secret
        {"sign": "sha256=" + "0" * 64},
        {"sign": "sha1=abc"},
        {"sign": ""},
    ],
)
def test_bad_or_missing_signatures_get_401_and_queue_nothing(setup, kwargs):
    *_, queue, _, client = setup
    assert post(client, **kwargs).status_code == 401
    assert queue.counts() == {}


def test_a_body_changed_after_signing_is_rejected(setup):
    *_, queue, _, client = setup
    good = serve.signature(SECRET, PUSH)
    tampered = PUSH.replace(b"main", b"evil")
    assert post(client, body=tampered, sign=good).status_code == 401
    # The same JSON with different spacing is different bytes, so it fails too.
    respaced = json.dumps(json.loads(PUSH), indent=2).encode()
    assert post(client, body=respaced, sign=good).status_code == 401
    assert queue.counts() == {}


def test_a_redelivery_does_nothing(setup):
    *_, queue, _, client = setup
    assert post(client, delivery="d-7").status_code == 202
    again = post(client, delivery="d-7")
    assert again.status_code == 200 and again.json()["duplicate"] is True
    assert queue.counts() == {"queued": 1}
    assert post(client, delivery="d-8").status_code == 202
    assert queue.counts() == {"queued": 2}


def test_other_events_are_acknowledged_but_not_queued(setup):
    *_, queue, _, client = setup
    assert post(client, event="ping").json() == {"ok": True, "event": "ping"}
    assert post(client, event="issues").json() == {"ok": True, "ignored": "issues"}
    assert post(client, delivery=None).status_code == 400
    body = b"not json"
    assert post(client, body=body).status_code == 400
    assert queue.counts() == {}
    assert post(client, event="ping", secret=None).status_code == 401  # ping is checked too


def test_a_changed_file_shows_up_in_answers_after_the_job_runs(setup):
    docs, embedder, index, queue, app, client = setup
    before = client.post("/ask", json={"question": "How long does shipping take?"}).json()
    assert before["answer"] == "Shipping takes 3 days." and before["source"] == "shipping.md"
    assert client.post("/ask", json={"question": "What is the warranty?"}).json() == {
        "status": "not_in_documents"
    }

    embedded = len(embedder.texts)
    (docs / "shipping.md").write_text("# Shipping\n\nShipping takes 5 days.")
    (docs / "warranty.md").write_text("# Warranty\n\nThe warranty is 2 years.")
    assert post(client).status_code == 202
    # Accepted, but the job has not run yet: the old answer is still served.
    stale = client.post("/ask", json={"question": "How long does shipping take?"}).json()
    assert stale["answer"] == "Shipping takes 3 days."

    assert jobs.run_one(queue, app.state.reindex).key == "d-1"
    after = client.post("/ask", json={"question": "How long does shipping take?"}).json()
    assert after["answer"] == "Shipping takes 5 days."
    new = client.post("/ask", json={"question": "What is the warranty?"}).json()
    assert new["answer"] == "The warranty is 2 years." and new["source"] == "warranty.md"

    # Only the changed and the new file were embedded again (plus the questions).
    redone = [t for t in embedder.texts[embedded:] if "?" not in t]
    assert redone == ["Shipping. Shipping takes 5 days.", "Warranty. The warranty is 2 years."]
    assert queue.get("d-1").status == "done"


def test_refresh_reports_added_changed_removed(setup):
    docs, _, index, *_ = setup
    (docs / "returns.md").unlink()
    (docs / "shipping.md").write_text("# Shipping\n\nFree.")
    (docs / "new.txt").write_text("New file.")
    assert index.refresh() == {
        "added": ["new.txt"],
        "changed": ["shipping.md"],
        "removed": ["returns.md"],
        "kept": [],
    }
    assert index.refresh()["kept"] == ["new.txt", "shipping.md"]
    assert [p.source for p in index.search("returns accepted", 5)] != ["returns.md"]


def test_a_failing_sync_is_retried_then_marked_failed(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Text.")
    index = LiveIndex(docs)
    index.refresh()
    now = [0.0]
    queue = jobs.Queue(tmp_path / "jobs.sqlite", max_attempts=2, clock=lambda: now[0])

    def sync():
        raise RuntimeError("git pull failed")

    app = serve.create_app(index, queue, Quoting(), SECRET, sync=sync, start_worker=False)
    assert post(TestClient(app)).status_code == 202
    jobs.run_one(queue, app.state.reindex)
    assert queue.get("d-1").status == "queued"
    now[0] += 3600
    jobs.run_one(queue, app.state.reindex)
    job = queue.get("d-1")
    assert job.status == "failed" and "git pull failed" in job.last_error


def test_ask_rejects_a_bad_body_and_health_reports(setup):
    *_, client = setup
    assert client.post("/ask", json={"q": "x"}).status_code == 400
    assert client.post("/ask", content=b"nope").status_code == 400
    assert client.post("/ask", json={"question": "  "}).status_code == 400
    assert client.get("/healthz").json() == {"passages": 2, "jobs": {}}


def test_the_app_refuses_to_start_without_a_secret(setup):
    _, _, index, queue, *_ = setup
    with pytest.raises(ValueError, match="secret"):
        serve.create_app(index, queue, Quoting(), b"")
