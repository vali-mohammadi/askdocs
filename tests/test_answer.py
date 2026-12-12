import json

import pytest

from askdocs import answer, llm
from askdocs.chunk import Passage

PASSAGES = [
    Passage("a#0", "a.md", "Shipping takes two days."),
    Passage("b#0", "b.md", "Returns are accepted within 30 days."),
]


class Fake:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def complete(self, system, user, model):
        self.calls.append((system, user, model))
        return llm.Completion(self.text, model, 10, 5, 0.001, 0.1)


def test_prompt_numbers_passages_from_one():
    text = answer.prompt("How long?", PASSAGES)
    assert "[1] (a.md) Shipping takes two days." in text
    assert "[2] (b.md) Returns" in text
    assert text.endswith("Question: How long?")
    assert answer.prompt("How long?", []) == "Question: How long?"


def test_answer_with_citation():
    backend = Fake('```json\n{"status": "answered", "answer": "30 days", "passage": 2}\n```')
    reply = answer.ask("How long can I return?", PASSAGES, backend, "m")
    assert reply.answered and reply.text == "30 days" and reply.passage == PASSAGES[1]
    assert backend.calls[0][0] == answer.GROUNDED


def test_refusal():
    reply = answer.ask("Price?", PASSAGES, Fake('{"status": "not_in_documents"}'), "m")
    assert reply.status == "not_in_documents" and not reply.answered and reply.passage is None


@pytest.mark.parametrize(
    "text",
    ["I think it is 30 days.", '{"status": "answered"}', '{"status": "answered", "answer": ""}',
     "{broken", '{"status": "maybe", "answer": "x"}'],
)  # fmt: skip
def test_unreadable_replies_are_marked_invalid(text):
    assert answer.ask("q", PASSAGES, Fake(text), "m").status == "invalid"


@pytest.mark.parametrize("number", [0, 3, "2", None, True, 1.5])
def test_a_citation_outside_the_list_is_dropped(number):
    text = json.dumps({"status": "answered", "answer": "x", "passage": number})
    reply = answer.ask("q", PASSAGES, Fake(text), "m")
    assert reply.answered and reply.passage is None


def test_modes_pick_their_prompt():
    backend = Fake('{"status": "answered", "answer": "x"}')
    answer.ask("q", [], backend, "m", "closed-book")
    answer.ask("q", PASSAGES, backend, "m", "must-answer")
    assert [c[0] for c in backend.calls] == [answer.CLOSED_BOOK, answer.MUST_ANSWER]
    assert "not_in_documents" not in answer.MUST_ANSWER


def test_cache_replays_without_calling_again(tmp_path):
    backend = Fake('{"status": "not_in_documents"}')
    cached = llm.Cached(backend, tmp_path)
    first = cached.complete("s", "u", "m")
    second = cached.complete("s", "u", "m")
    assert first == second and len(backend.calls) == 1
    assert llm.Cached(llm.Replay(), tmp_path).complete("s", "u", "m") == first
    with pytest.raises(RuntimeError, match="not in cache"):
        llm.Cached(llm.Replay(), tmp_path).complete("s", "other", "m")
    assert llm.spent(tmp_path) == pytest.approx(0.001)
