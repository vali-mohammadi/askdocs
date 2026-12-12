"""SQuAD 2.0 dev set: download, one corpus from all paragraphs, and a split by article."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .chunk import Passage, chunk

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
RAW = Path("data/raw/dev-v2.0.json")
TEST_ARTICLES = 17  # of 35; the rest are for development


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    article: str
    paragraph: str  # id of the paragraph the question was written for
    answers: tuple[str, ...]  # empty when the paragraph does not answer it

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


@dataclass(frozen=True)
class Paragraph:
    id: str
    article: str
    text: str


def fetch(path: Path = RAW) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:  # noqa: S310
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{path} is not the file this project was evaluated on ({digest})")
    return path


def title(article: str) -> str:
    return article.replace("_", " ")


def load(path: Path = RAW) -> tuple[list[Paragraph], list[Question]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    paragraphs: list[Paragraph] = []
    questions: list[Question] = []
    for article in raw["data"]:
        for number, paragraph in enumerate(article["paragraphs"]):
            pid = f"{article['title']}/{number}"
            paragraphs.append(Paragraph(pid, article["title"], paragraph["context"]))
            for qa in paragraph["qas"]:
                answers = () if qa["is_impossible"] else tuple(
                    dict.fromkeys(a["text"] for a in qa["answers"])
                )  # fmt: skip
                questions.append(Question(qa["id"], qa["question"], article["title"], pid, answers))
    return paragraphs, questions


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_articles(articles: list[str]) -> set[str]:
    """The articles with the lowest hash of their title. Does not depend on file order."""
    return set(sorted(set(articles), key=digest)[:TEST_ARTICLES])


def split(questions: list[Question], name: str) -> list[Question]:
    held_out = test_articles([q.article for q in questions])
    return [q for q in questions if (q.article in held_out) == (name == "test")]


def sample(questions: list[Question], per_class: int) -> list[Question]:
    """`per_class` answerable and `per_class` unanswerable questions, lowest id hash first."""
    ordered = sorted(questions, key=lambda q: digest(q.id))
    yes = [q for q in ordered if q.answerable][:per_class]
    no = [q for q in ordered if not q.answerable][:per_class]
    return yes + no


def corpus(
    paragraphs: list[Paragraph], max_words: int = 0, with_title: bool = True
) -> list[Passage]:
    """One searchable corpus from every paragraph of every article, dev and test alike."""
    out: list[Passage] = []
    for p in paragraphs:
        heading = title(p.article) if with_title else ""
        for number, piece in enumerate(chunk(p.text, max_words)):
            out.append(Passage(f"{p.id}#{number}", title(p.article), piece, p.id, heading))
    return out
