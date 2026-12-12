"""Score the retrievers and the full question-answering pipeline on a split."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import answer, data, llm, metrics, retrieve
from .chunk import Passage
from .data import Question

RESULTS = Path("results")
TUNED_PATH = RESULTS / "tuned.json"
EMBED_CACHE = Path("data/cache")
RETRIEVERS = ("bm25", "embedding", "hybrid", "hybrid+rerank")
FAST = RETRIEVERS[:3]  # cheap enough to score on every question
DEPTH = 10  # passages kept per question; recall and MRR are measured within this
PER_CLASS = {"dev": 50, "test": 150}  # answerable and unanswerable questions for the model runs

CHUNKS = (0, 60, 100)  # words per passage; 0 keeps each paragraph whole
K1 = (0.6, 0.9, 1.2, 1.5, 2.0)
B = (0.4, 0.6, 0.75, 0.9)
TOP_K = (3, 5, 10)

DEFAULTS = {"max_words": 0, "with_title": True, "k1": 1.2, "b": 0.75, "rerank_depth": 20}


@dataclass(frozen=True)
class System:
    name: str
    model: str
    mode: str  # a key of answer.MODES
    retriever: str | None
    k: int = 0


def load_tuned() -> dict:
    return json.loads(TUNED_PATH.read_text()) if TUNED_PATH.exists() else dict(DEFAULTS)


def cached_matrix(texts: Sequence[str], embedder: retrieve.Embedder) -> np.ndarray:
    key = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
    path = EMBED_CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    matrix = embedder.encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix


def index(
    paragraphs: list[data.Paragraph],
    settings: dict,
    names: Sequence[str],
    embedder: retrieve.Embedder | None,
    scorer: retrieve.Scorer | None = None,
) -> tuple[list[Passage], dict[str, retrieve.Retriever]]:
    passages = data.corpus(paragraphs, settings["max_words"], settings["with_title"])
    texts = [p.indexed for p in passages]
    needs_matrix = embedder is not None and set(names) - {"bm25"}
    matrix = cached_matrix(texts, embedder) if needs_matrix else None
    retrievers = retrieve.build(
        texts, names, embedder, scorer, settings["k1"], settings["b"],
        settings["rerank_depth"], matrix,
    )  # fmt: skip
    return passages, retrievers


def relevant(passage: Passage, question: Question) -> bool:
    """The passage comes from the paragraph the question was written for and holds the answer."""
    return passage.parent == question.paragraph and metrics.contains(passage.text, question.answers)


def first_relevant(ranking: Sequence[int], passages: list[Passage], q: Question) -> int | None:
    return next((r for r, i in enumerate(ranking, start=1) if relevant(passages[i], q)), None)


def rank_all(
    retriever: retrieve.Retriever, questions: list[Question], depth: int = DEPTH
) -> list[list[int]]:
    retrieve.warm(retriever, [q.text for q in questions])
    return [retriever.search(q.text, depth) for q in questions]


def retrieval_scores(ranks: Sequence[int | None]) -> dict:
    out = {}
    for name, values in {
        "recall@1": [metrics.recall_at(r, 1) for r in ranks],
        "recall@5": [metrics.recall_at(r, 5) for r in ranks],
        "recall@10": [metrics.recall_at(r, 10) for r in ranks],
        "mrr@10": [metrics.reciprocal_rank(r, 10) for r in ranks],
    }.items():
        low, high = metrics.bootstrap(values)
        out[name] = {"mean": round(metrics.mean(values), 4), "ci": [round(low, 4), round(high, 4)]}
    return out


def evaluate_retrieval(
    passages: list[Passage],
    retrievers: dict[str, retrieve.Retriever],
    questions: list[Question],
) -> tuple[dict, dict[str, list[list[int]]]]:
    """Recall and MRR on the answerable questions. Returns the scores and the raw rankings."""
    answerable = [q for q in questions if q.answerable]
    scores, rankings = {}, {}
    for name, retriever in retrievers.items():
        rankings[name] = rank_all(retriever, answerable)
        ranks = [
            first_relevant(r, passages, q) for r, q in zip(rankings[name], answerable, strict=True)
        ]
        scores[name] = retrieval_scores(ranks)
        scores[name]["questions"] = len(answerable)
    return scores, rankings


def tune_retrieval(paragraphs: list[data.Paragraph], dev: list[Question],
                   embedder: retrieve.Embedder) -> dict:  # fmt: skip
    """Pick passage size, title prefix and BM25 settings on the dev split only."""
    answerable = [q for q in dev if q.answerable]
    tuned = dict(DEFAULTS)
    tried = []

    def score(settings: dict, name: str, metric: str) -> float:
        passages, retrievers = index(paragraphs, settings, [name], embedder)
        ranks = [
            first_relevant(r, passages, q)
            for r, q in zip(rank_all(retrievers[name], answerable), answerable, strict=True)
        ]
        return retrieval_scores(ranks)[metric]["mean"]

    for max_words, with_title in itertools.product(CHUNKS, (True, False)):
        settings = {**DEFAULTS, "max_words": max_words, "with_title": with_title}
        tried.append({"max_words": max_words, "with_title": with_title,
                      "hybrid_recall@5": score(settings, "hybrid", "recall@5")})  # fmt: skip
    best = max(tried, key=lambda t: t["hybrid_recall@5"])
    tuned.update(max_words=best["max_words"], with_title=best["with_title"])

    grid = []
    for k1, b in itertools.product(K1, B):
        grid.append({"k1": k1, "b": b, "bm25_mrr@10": score({**tuned, "k1": k1, "b": b}, "bm25",
                                                             "mrr@10")})  # fmt: skip
    best_bm25 = max(grid, key=lambda t: t["bm25_mrr@10"])
    tuned.update(k1=best_bm25["k1"], b=best_bm25["b"])
    tuned["search"] = {"passages": tried, "bm25": grid, "dev_questions": len(answerable)}
    return tuned


def judge(q: Question, reply: answer.Answer, shown: Sequence[Passage]) -> dict:
    """Score one reply against the gold answers."""
    row = {
        "id": q.id,
        "article": q.article,
        "answerable": q.answerable,
        "question": q.text,
        "gold": " | ".join(q.answers),
        "status": reply.status,
        "answer": reply.text,
        "cited": reply.passage.id if reply.passage else "",
        "shown": " ".join(p.id for p in shown),
        "gold_rank": "",
        "em": "",
        "f1": "",
        "citation_ok": "",
        "correct_refusal": "",
        "score": 0.0,
        "cost_usd": reply.completion.cost_usd or 0.0,
    }
    if q.answerable:
        rank = next((r for r, p in enumerate(shown, start=1) if relevant(p, q)), None)
        row["gold_rank"] = rank or ""
        row["em"] = metrics.exact(reply.text, q.answers) if reply.answered else 0.0
        row["f1"] = metrics.f1(reply.text, q.answers) if reply.answered else 0.0
        if reply.answered and shown:
            cited = reply.passage
            row["citation_ok"] = float(
                cited is not None and metrics.contains(cited.text, q.answers)
            )
        row["score"] = row["f1"]
    else:
        row["correct_refusal"] = float(reply.status == "not_in_documents")
        row["score"] = row["correct_refusal"]
    return row


def run_system(
    system: System,
    questions: list[Question],
    passages: list[Passage],
    rankings: dict[str, dict[str, list[str]]],
    backend: llm.Backend,
    workers: int = 8,
) -> list[dict]:
    by_id = {p.id: p for p in passages}

    def one(q: Question) -> dict:
        shown: list[Passage] = []
        if system.retriever:
            shown = [by_id[i] for i in rankings[q.id][system.retriever][: system.k]]
        reply = answer.ask(q.text, shown, backend, system.model, system.mode)
        return {"system": system.name, **judge(q, reply, shown)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, questions))


def interval(values: Sequence[float]) -> dict:
    low, high = metrics.bootstrap(values)
    return {"mean": round(metrics.mean(values), 4), "ci": [round(low, 4), round(high, 4)]}


def summarize(rows: list[dict]) -> dict:
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    cited = [r["citation_ok"] for r in yes if r["citation_ok"] != ""]
    return {
        "questions": len(rows),
        "answerable": len(yes),
        "unanswerable": len(no),
        "overall": interval([r["score"] for r in rows]),
        "em": interval([r["em"] for r in yes]),
        "f1": interval([r["f1"] for r in yes]),
        "false_refusal": interval([float(r["status"] == "not_in_documents") for r in yes]),
        "correct_refusal": interval([r["correct_refusal"] for r in no]),
        "wrong_answer": interval([float(r["status"] == "answered") for r in no]),
        "citation_correct": interval(cited) if cited else None,
        "cited_answers": len(cited),
        "invalid_replies": sum(r["status"] == "invalid" for r in rows),
        "cost_per_100": round(100 * metrics.mean([r["cost_usd"] for r in rows]), 4),
    }


def compare(rows: list[dict], a: str, b: str) -> dict:
    """Paired differences a - b over the same questions, with bootstrap intervals."""
    by_system: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_system.setdefault(row["system"], {})[row["id"]] = row
    ids = [i for i in by_system[a] if i in by_system[b]]

    def diff(key: str, keep) -> dict:
        chosen = [i for i in ids if keep(by_system[a][i])]
        mean, low, high = metrics.paired_difference(
            [float(by_system[a][i][key]) for i in chosen],
            [float(by_system[b][i][key]) for i in chosen],
        )
        return {"mean": round(mean, 4), "ci": [round(low, 4), round(high, 4)]}

    return {
        "a": a,
        "b": b,
        "overall": diff("score", lambda r: True),
        "f1": diff("f1", lambda r: r["answerable"]),
        "correct_refusal": diff("correct_refusal", lambda r: not r["answerable"]),
    }


def comparisons(tuned: dict, split: str) -> list[tuple[str, str]]:
    if split != "test":
        return []
    best = tuned.get("retriever", "hybrid")
    return [
        (f"haiku, {best}", "haiku, no documents"),
        (f"sonnet, {best}", "sonnet, no documents"),
        (f"sonnet, {best}", f"haiku, {best}"),
        (f"haiku, {best}", f"haiku, {best}, must answer"),
        (f"haiku, {best}", "haiku, bm25"),
    ]


def differences_table(differences: list[dict]) -> str:
    lines = [
        "| A | B | Overall, A - B | F1, A - B | Correct refusal, A - B |",
        "|---|---|---|---|---|",
    ]

    def cell(d: dict) -> str:
        return f"{100 * d['mean']:+.1f} ({100 * d['ci'][0]:+.1f} to {100 * d['ci'][1]:+.1f})"

    for d in differences:
        lines.append(
            f"| {d['a']} | {d['b']} | {cell(d['overall'])} | {cell(d['f1'])} | "
            f"{cell(d['correct_refusal'])} |"
        )
    return "\n".join(lines)


def systems_for(tuned: dict, split: str) -> list[System]:
    best, k = tuned.get("retriever", "hybrid"), tuned.get("top_k", 5)
    if split == "dev":
        # The choice on dev: four retrievers with 5 passages, then 3 and 10 passages on hybrid.
        out = [System(f"haiku, {name}, top 5", llm.HAIKU, "grounded", name, 5)
               for name in RETRIEVERS]  # fmt: skip
        out += [System(f"haiku, hybrid, top {n}", llm.HAIKU, "grounded", "hybrid", n)
                for n in TOP_K if n != 5]  # fmt: skip
        return out
    out = [
        System("haiku, no documents", llm.HAIKU, "closed-book", None),
        System("sonnet, no documents", llm.SONNET, "closed-book", None),
    ]
    out += [System(f"haiku, {name}", llm.HAIKU, "grounded", name, k) for name in RETRIEVERS]
    out += [
        System(f"sonnet, {best}", llm.SONNET, "grounded", best, k),
        # Haiku only: the same run with Sonnet did not fit in the budget for model calls.
        System(f"haiku, {best}, must answer", llm.HAIKU, "must-answer", best, k),
    ]
    return out


def percent(cell: dict | None, with_ci: bool = False) -> str:
    if cell is None:
        return "n/a"
    text = f"{100 * cell['mean']:.1f}"
    if with_ci:
        text += f" ({100 * cell['ci'][0]:.1f} to {100 * cell['ci'][1]:.1f})"
    return text


def retrieval_table(scores: dict) -> str:
    lines = ["| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |", "|---|---|---|---|---|"]
    for name, s in scores.items():
        lines.append(
            f"| {name} | {percent(s['recall@1'])} | {percent(s['recall@5'], True)} | "
            f"{percent(s['recall@10'])} | {s['mrr@10']['mean']:.3f} |"
        )
    return "\n".join(lines)


def answer_table(summary: dict) -> str:
    lines = [
        "| System | Overall | Exact match | F1 | Correct refusal | Wrong answer | "
        "Citation correct | Cost per 100 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {percent(s['overall'], True)} | {percent(s['em'])} | "
            f"{percent(s['f1'], True)} | {percent(s['correct_refusal'], True)} | "
            f"{percent(s['wrong_answer'])} | {percent(s['citation_correct'])} | "
            f"${s['cost_per_100']:.2f} |"
        )
    return "\n".join(lines)


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_rankings(
    questions: list[Question],
    passages: list[Passage],
    retrievers: dict[str, retrieve.Retriever],
    path: Path,
) -> dict[str, dict[str, list[str]]]:
    """Store the top passages for the questions the models will see, so the model runs replay
    from the cache on a machine without the embedding models."""
    out: dict[str, dict[str, list[str]]] = {q.id: {} for q in questions}
    for name, retriever in retrievers.items():
        for q, ranking in zip(questions, rank_all(retriever, questions), strict=True):
            out[q.id][name] = [passages[i].id for i in ranking]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=0))
    return out


def sample_scores(
    questions: list[Question], passages: list[Passage], rankings: dict[str, dict[str, list[str]]]
) -> dict:
    """Retrieval scores on the sampled questions, from the stored rankings."""
    by_id = {p.id: p for p in passages}
    answerable = [q for q in questions if q.answerable]
    out = {}
    for name in next(iter(rankings.values())):
        ranks = []
        for q in answerable:
            shown = [by_id[i] for i in rankings[q.id][name]]
            ranks.append(next((r for r, p in enumerate(shown, 1) if relevant(p, q)), None))
        out[name] = {**retrieval_scores(ranks), "questions": len(answerable)}
    return out


def run_answers(split: str, backend: llm.Backend, tuned: dict,
                systems: list[System] | None = None) -> tuple[dict, list[dict]]:  # fmt: skip
    paragraphs, questions = data.load()
    chosen = data.sample(data.split(questions, split), PER_CLASS[split])
    passages = data.corpus(paragraphs, tuned["max_words"], tuned["with_title"])
    rankings = json.loads((RESULTS / split / "rankings.json").read_text())
    summary, rows = {}, []
    for system in systems or systems_for(tuned, split):
        mine = run_system(system, chosen, passages, rankings, backend)
        summary[system.name] = {**asdict(system), **summarize(mine)}
        rows.extend(mine)
        print(
            f"{system.name}: overall {percent(summary[system.name]['overall'], True)}", flush=True
        )
    return summary, rows
