import json

import pytest

from askdocs import evaluate, llm, retrieve
from askdocs.chunk import Passage
from askdocs.data import Question

PASSAGES = [
    Passage("A/0#0", "A", "The tower was finished in 1889.", "A/0"),
    Passage("A/1#0", "A", "It is 330 metres tall. Work began in 1887.", "A/1"),
    Passage("B/0#0", "B", "Another tower was finished in 1889 too.", "B/0"),
]
YES = Question("q1", "When was the tower finished?", "A", "A/0", ("1889", "in 1889"))
NO = Question("q2", "Who painted the tower?", "A", "A/0", ())
RANKINGS = {q.id: {"bm25": ["B/0#0", "A/0#0", "A/1#0"]} for q in (YES, NO)}


class Scripted:
    """Replies by question, whatever the passages are."""

    def __init__(self, replies):
        self.replies = replies

    def complete(self, system, user, model):
        question = user.rsplit("Question: ", 1)[1]
        return llm.Completion(json.dumps(self.replies[question]), model, 1, 1, 0.002, 0.0)


def run(replies, k=3, retriever="bm25", mode="grounded"):
    system = evaluate.System("s", "m", mode, retriever, k)
    rows = evaluate.run_system(system, [YES, NO], PASSAGES, RANKINGS, Scripted(replies))
    return rows, evaluate.summarize(rows)


def test_relevant_needs_the_right_paragraph_and_the_answer():
    assert evaluate.relevant(PASSAGES[0], YES)
    assert not evaluate.relevant(PASSAGES[2], YES)  # has "1889" but is another paragraph
    assert evaluate.first_relevant([2, 1, 0], PASSAGES, YES) == 3
    assert evaluate.first_relevant([2, 1], PASSAGES, YES) is None


def test_a_right_answer_with_the_right_source_and_a_correct_refusal():
    rows, summary = run({
        YES.text: {"status": "answered", "answer": "1889", "passage": 2},
        NO.text: {"status": "not_in_documents"},
    })  # fmt: skip
    assert rows[0]["em"] == 1.0 and rows[0]["citation_ok"] == 1.0 and rows[0]["gold_rank"] == 2
    assert rows[1]["correct_refusal"] == 1.0
    assert summary["overall"]["mean"] == 1.0
    assert summary["citation_correct"]["mean"] == 1.0
    assert summary["wrong_answer"]["mean"] == 0.0
    assert summary["cost_per_100"] == pytest.approx(0.2)


def test_a_wrong_source_a_false_refusal_and_a_made_up_answer():
    rows, summary = run({
        YES.text: {"status": "answered", "answer": "in 1889", "passage": 1},
        NO.text: {"status": "answered", "answer": "Monet", "passage": 1},
    })  # fmt: skip
    assert rows[0]["em"] == 1.0
    assert rows[0]["citation_ok"] == 1.0  # another paragraph, but it holds the answer string
    assert rows[1]["correct_refusal"] == 0.0 and summary["wrong_answer"]["mean"] == 1.0

    rows, summary = run({
        YES.text: {"status": "not_in_documents"},
        NO.text: {"status": "not_in_documents"},
    })  # fmt: skip
    assert rows[0]["f1"] == 0.0 and rows[0]["citation_ok"] == ""
    assert summary["false_refusal"]["mean"] == 1.0 and summary["citation_correct"] is None
    assert summary["overall"]["mean"] == 0.5


def test_citation_is_wrong_when_the_cited_passage_lacks_the_answer():
    rows, _ = run({
        YES.text: {"status": "answered", "answer": "1889", "passage": 3},
        NO.text: {"status": "not_in_documents"},
    }, k=2)  # fmt: skip
    assert rows[0]["cited"] == "" and rows[0]["citation_ok"] == 0.0  # 3 is outside the top 2
    rows, _ = run({
        YES.text: {"status": "answered", "answer": "1889", "passage": 3},
        NO.text: {"status": "not_in_documents"},
    })  # fmt: skip
    assert rows[0]["cited"] == "A/1#0" and rows[0]["citation_ok"] == 0.0


def test_closed_book_shows_no_passages_and_has_no_citation_score():
    rows, summary = run({
        YES.text: {"status": "answered", "answer": "1889"},
        NO.text: {"status": "answered", "answer": "nobody"},
    }, retriever=None, mode="closed-book")  # fmt: skip
    assert rows[0]["shown"] == "" and rows[0]["citation_ok"] == ""
    assert summary["citation_correct"] is None and summary["em"]["mean"] == 1.0


def test_retrieval_scores_and_tables():
    texts = [p.indexed for p in PASSAGES]
    retrievers = retrieve.build(texts, ["bm25"])
    scores, rankings = evaluate.evaluate_retrieval(PASSAGES, retrievers, [YES, NO])
    assert scores["bm25"]["questions"] == 1  # only the answerable one
    assert scores["bm25"]["recall@10"]["mean"] == 1.0
    assert len(rankings["bm25"]) == 1
    assert "| bm25 |" in evaluate.retrieval_table(scores)
    _, summary = run({
        YES.text: {"status": "answered", "answer": "1889", "passage": 2},
        NO.text: {"status": "not_in_documents"},
    })  # fmt: skip
    table = evaluate.answer_table({"s": summary})
    assert "| s | 100.0 (100.0 to 100.0) |" in table and "$0.20" in table


def test_test_systems_cover_the_baselines():
    names = [s.name for s in evaluate.systems_for({"retriever": "hybrid", "top_k": 5}, "test")]
    assert "haiku, no documents" in names and "haiku, hybrid, must answer" in names
    assert len(names) == len(set(names)) == 8


def test_paired_comparison_and_its_table():
    good, _ = run({
        YES.text: {"status": "answered", "answer": "1889", "passage": 2},
        NO.text: {"status": "not_in_documents"},
    })  # fmt: skip
    bad, _ = run({
        YES.text: {"status": "answered", "answer": "1887", "passage": 3},
        NO.text: {"status": "answered", "answer": "Monet", "passage": 1},
    })  # fmt: skip
    rows = [{**r, "system": "good"} for r in good] + [{**r, "system": "bad"} for r in bad]
    result = evaluate.compare(rows, "good", "bad")
    assert result["overall"]["mean"] == 1.0
    assert result["f1"]["mean"] == 1.0 and result["correct_refusal"]["mean"] == 1.0
    assert "| good | bad | +100.0 (+100.0 to +100.0) |" in evaluate.differences_table([result])
    pairs = evaluate.comparisons({"retriever": "hybrid"}, "test")
    names = {s.name for s in evaluate.systems_for({"retriever": "hybrid", "top_k": 5}, "test")}
    assert all(set(pair) <= names for pair in pairs)
    assert evaluate.comparisons({}, "dev") == []
