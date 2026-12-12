"""Ask the model for an answer with its source passage, or for "not in the documents"."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .chunk import Passage
from .llm import Backend, Completion

FORMAT = """Reply with JSON only, in one of these two shapes:
{"status": "answered", "answer": "<the answer>", "passage": <number of the passage you used>}
{"status": "not_in_documents"}"""

GROUNDED = f"""You answer questions from a set of numbered passages taken from a document \
collection.

Rules:
- Use only what the passages say. Do not use anything else you know.
- If the passages do not answer the question, say so. A passage on the same topic is not \
enough: it has to state the answer.
- Before you answer, compare the question with the passage detail by detail: every name, \
number, date and qualifier in the question must match what the passage says. Some questions \
are written with one detail changed, or ask about something the passage never states. If a \
detail does not match, the question is not answered.
- Keep the answer short: the exact words from the passage that answer the question, usually a \
name, a number or a short phrase. No full sentence, no explanation.
- Give the number of the one passage the answer comes from.

{FORMAT}"""

MUST_ANSWER = """You answer questions from a set of numbered passages taken from a document \
collection.

Rules:
- Use the passages. Always give an answer: if you are not sure, give the most likely answer \
from the passages.
- Keep the answer short: the exact words from the passage that answer the question, usually a \
name, a number or a short phrase. No full sentence, no explanation.
- Give the number of the one passage the answer comes from.

Reply with JSON only, in this shape:
{"status": "answered", "answer": "<the answer>", "passage": <number of the passage you used>}"""

CLOSED_BOOK = """You answer questions from what you know. You get no documents.

Rules:
- Keep the answer short: usually a name, a number or a short phrase. No full sentence, no \
explanation.
- If you do not know the answer, or the question has no correct answer because it assumes \
something false, say so.

Reply with JSON only, in one of these two shapes:
{"status": "answered", "answer": "<the answer>"}
{"status": "not_in_documents"}"""

MODES = {"grounded": GROUNDED, "must-answer": MUST_ANSWER, "closed-book": CLOSED_BOOK}


@dataclass
class Answer:
    status: str  # "answered", "not_in_documents" or "invalid"
    text: str
    passage: Passage | None
    completion: Completion

    @property
    def answered(self) -> bool:
        return self.status == "answered"


def prompt(question: str, passages: Sequence[Passage]) -> str:
    if not passages:
        return f"Question: {question}"
    blocks = [f"[{i}] ({p.source}) {p.text}" for i, p in enumerate(passages, start=1)]
    return "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def parse(text: str) -> dict | None:
    """Take the outermost JSON object from a reply, with or without a code fence around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def ask(
    question: str,
    passages: Sequence[Passage],
    backend: Backend,
    model: str,
    mode: str = "grounded",
) -> Answer:
    completion = backend.complete(MODES[mode], prompt(question, passages), model)
    reply = parse(completion.text)
    if reply is None:
        return Answer("invalid", "", None, completion)
    if reply.get("status") == "not_in_documents":
        return Answer("not_in_documents", "", None, completion)
    text = reply.get("answer")
    if reply.get("status") != "answered" or not isinstance(text, str) or not text.strip():
        return Answer("invalid", "", None, completion)
    number = reply.get("passage")
    cited = None
    if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= len(passages):
        cited = passages[number - 1]
    return Answer("answered", text.strip(), cited, completion)
