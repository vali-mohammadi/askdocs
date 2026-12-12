import json

from askdocs import data

RAW = {
    "version": "v2.0",
    "data": [
        {
            "title": f"Article_{n}",
            "paragraphs": [
                {
                    "context": f"Paragraph {p} of article {n}. It mentions the year 19{n:02d}.",
                    "qas": [
                        {
                            "id": f"q{n}-{p}-yes",
                            "question": "Which year?",
                            "is_impossible": False,
                            "answers": [{"text": f"19{n:02d}", "answer_start": 0}] * 3,
                        },
                        {
                            "id": f"q{n}-{p}-no",
                            "question": "Which city?",
                            "is_impossible": True,
                            "answers": [],
                            "plausible_answers": [{"text": "x", "answer_start": 0}],
                        },
                    ],
                }
                for p in range(2)
            ],
        }
        for n in range(35)
    ],
}


def load(tmp_path):
    path = tmp_path / "squad.json"
    path.write_text(json.dumps(RAW))
    return data.load(path)


def test_load_builds_one_corpus_and_dedupes_answers(tmp_path):
    paragraphs, questions = load(tmp_path)
    assert len(paragraphs) == 70 and len(questions) == 140
    assert questions[0].answers == ("1900",) and questions[0].answerable
    assert questions[1].answers == () and not questions[1].answerable
    assert questions[0].paragraph == paragraphs[0].id == "Article_0/0"


def test_split_is_by_article_and_ignores_order(tmp_path):
    _, questions = load(tmp_path)
    test, dev = data.split(questions, "test"), data.split(questions, "dev")
    assert len({q.article for q in test}) == data.TEST_ARTICLES
    assert not {q.article for q in test} & {q.article for q in dev}
    assert len(test) + len(dev) == len(questions)
    assert data.split(questions[::-1], "test") == [q for q in questions[::-1] if q in set(test)]


def test_sample_is_balanced_and_stable(tmp_path):
    _, questions = load(tmp_path)
    chosen = data.sample(questions, 10)
    assert sum(q.answerable for q in chosen) == 10 and len(chosen) == 20
    assert data.sample(questions[::-1], 10) == chosen


def test_corpus_passages_point_back_to_their_paragraph(tmp_path):
    paragraphs, _ = load(tmp_path)
    whole = data.corpus(paragraphs)
    assert len(whole) == 70
    assert whole[0].parent == "Article_0/0" and whole[0].source == "Article 0"
    assert whole[0].indexed.startswith("Article 0. Paragraph 0")
    assert data.corpus(paragraphs, with_title=False)[0].indexed.startswith("Paragraph 0")
    small = data.corpus(paragraphs, max_words=6)
    assert len(small) == 140 and {p.parent for p in small[:2]} == {"Article_0/0"}
