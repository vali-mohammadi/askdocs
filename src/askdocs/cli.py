"""Command line: fetch, tune, retrieval, eval, demo, ask, serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

from . import answer, chunk, data, evaluate, llm, retrieve

HANDBOOK = Path(__file__).parent / "handbook"
DEMO_QUESTIONS = (
    "How long does the battery last on the highest brightness?",
    "Can I return a lamp after 40 days?",
    "How much does the Lumen lamp cost?",
    "How do I reset the lamp to factory settings?",
    "Does the lamp work with Apple HomeKit?",
)


def models() -> tuple[retrieve.Embedder, retrieve.Scorer]:
    try:
        return retrieve.SentenceTransformerEmbedder(), retrieve.CrossEncoderScorer()
    except ImportError:
        sys.exit("This command needs the local models. Install them with: uv sync --extra embed")


def backend(live: bool) -> llm.Backend:
    return llm.Cached(llm.default_backend() if live else llm.Replay())


def cmd_fetch(args: argparse.Namespace) -> None:
    path = data.fetch()
    paragraphs, questions = data.load(path)
    held_out = data.test_articles([q.article for q in questions])
    print(f"{path}: {len(paragraphs)} paragraphs, {len(questions)} questions, "
          f"{len(held_out)} test articles")  # fmt: skip


def cmd_tune(args: argparse.Namespace) -> None:
    """Pick the retrieval settings on dev, then the retriever and the number of passages."""
    paragraphs, questions = data.load(data.fetch())
    dev = data.split(questions, "dev")
    rankings = evaluate.RESULTS / "dev" / "rankings.json"
    if args.retrieval or not evaluate.TUNED_PATH.exists() or not rankings.exists():
        embedder, scorer = models()
        if args.retrieval or not evaluate.TUNED_PATH.exists():
            tuned = evaluate.tune_retrieval(paragraphs, dev, embedder)
            evaluate.TUNED_PATH.parent.mkdir(parents=True, exist_ok=True)
            evaluate.TUNED_PATH.write_text(json.dumps(tuned, indent=1))
        retrieval(paragraphs, dev, "dev", evaluate.load_tuned(), embedder, scorer)
    tuned = evaluate.load_tuned()
    summary, rows = evaluate.run_answers("dev", backend(args.live), tuned)
    best = max(summary.values(), key=lambda s: s["overall"]["mean"])
    tuned.update(retriever=best["retriever"], top_k=best["k"])
    evaluate.TUNED_PATH.write_text(json.dumps(tuned, indent=1))
    write("dev", summary, rows)
    print(f"picked {best['retriever']} with top {best['k']}")


def retrieval(paragraphs, questions, split, tuned, embedder, scorer) -> None:
    """Score the three fast retrievers on every answerable question. The reranker is slow on a
    laptop, so it is scored on the sample that the models answer."""
    passages, retrievers = evaluate.index(paragraphs, tuned, evaluate.RETRIEVERS, embedder, scorer)
    fast = {name: retrievers[name] for name in evaluate.FAST}
    full, _ = evaluate.evaluate_retrieval(passages, fast, questions)
    out = evaluate.RESULTS / split
    chosen = data.sample(questions, evaluate.PER_CLASS[split])
    rankings = evaluate.save_rankings(chosen, passages, retrievers, out / "rankings.json")
    scores = {"all": full, "sample": evaluate.sample_scores(chosen, passages, rankings)}
    (out / "retrieval.json").write_text(json.dumps(scores, indent=1))
    print(retrieval_text(scores))


def retrieval_text(scores: dict) -> str:
    return (
        f"Retrieval, all {next(iter(scores['all'].values()))['questions']} answerable questions"
        f"\n\n{evaluate.retrieval_table(scores['all'])}\n\n"
        f"Retrieval, the {next(iter(scores['sample'].values()))['questions']} answerable "
        f"questions in the sample\n\n{evaluate.retrieval_table(scores['sample'])}"
    )


def cmd_retrieval(args: argparse.Namespace) -> None:
    paragraphs, questions = data.load(data.fetch())
    embedder, scorer = models()
    retrieval(paragraphs, data.split(questions, args.split), args.split, evaluate.load_tuned(),
              embedder, scorer)  # fmt: skip


def write(split: str, summary: dict, rows: list[dict]) -> None:
    out = evaluate.RESULTS / split
    scores = json.loads((out / "retrieval.json").read_text())
    names = {row["system"] for row in rows}
    pairs = [p for p in evaluate.comparisons(evaluate.load_tuned(), split) if set(p) <= names]
    differences = [evaluate.compare(rows, a, b) for a, b in pairs]
    (out / "summary.json").write_text(
        json.dumps({"retrieval": scores, "answers": summary, "differences": differences}, indent=1)
    )
    evaluate.write_rows(rows, out / "per_question.csv")
    table = (
        f"{retrieval_text(scores)}\n\n"
        f"Answers, {next(iter(summary.values()))['questions']} questions\n\n"
        f"{evaluate.answer_table(summary)}\n"
    )
    if differences:
        table += (
            "\nPaired differences in points, over the same questions\n\n"
            f"{evaluate.differences_table(differences)}\n"
        )
    (out / "table.md").write_text(table)
    print(table)


def cmd_eval(args: argparse.Namespace) -> None:
    data.fetch()
    summary, rows = evaluate.run_answers(args.split, backend(args.live), evaluate.load_tuned())
    write(args.split, summary, rows)


def show(question: str, reply: answer.Answer) -> None:
    print(f"\nQ: {question}")
    if reply.answered:
        print(f"A: {reply.text}")
        if reply.passage:
            print(f"   Source: {reply.passage.source}")
            quote = textwrap.fill(reply.passage.text, 88, initial_indent="   Passage: ",
                                  subsequent_indent="            ")  # fmt: skip
            print(quote)
    elif reply.status == "not_in_documents":
        print("A: The documents do not answer this.")
    else:
        print(f"A: (the model reply could not be read) {reply.completion.text[:200]}")


def ask_folder(folder: Path, questions: list[str], name: str, model: str, k: int,
               back: llm.Backend) -> None:  # fmt: skip
    passages = chunk.load_folder(folder)
    if not passages:
        sys.exit(f"No .md or .txt files with text under {folder}")
    embedder = scorer = None
    if name != "bm25":
        embedder, scorer = models()
    retriever = retrieve.build([p.indexed for p in passages], [name], embedder, scorer)[name]
    files = len({p.source for p in passages})
    print(f"Indexed {len(passages)} passages from {files} files in {folder} ({name}, {model}).")
    for question in questions:
        shown = [passages[i] for i in retriever.search(question, k)]
        show(question, answer.ask(question, shown, back, model))


def cmd_demo(args: argparse.Namespace) -> None:
    print("A handbook of a made-up lamp company, and five questions. The handbook answers three.")
    try:
        ask_folder(HANDBOOK, list(DEMO_QUESTIONS), "bm25", llm.HAIKU, 4, backend(args.live))
    except RuntimeError as error:
        sys.exit(f"{error}\nRun the demo from the repository root, where results/cache lives.")


def cmd_ask(args: argparse.Namespace) -> None:
    model = {"haiku": llm.HAIKU, "sonnet": llm.SONNET}[args.model]
    ask_folder(Path(args.docs), [args.question], args.retriever, model, args.k,
               llm.Cached(llm.default_backend()))  # fmt: skip


def cmd_serve(args: argparse.Namespace) -> None:
    secret = os.environ.get("ASKDOCS_WEBHOOK_SECRET", "").encode()
    if not secret:
        sys.exit("Set ASKDOCS_WEBHOOK_SECRET to the secret you gave GitHub for the webhook.")
    try:
        import uvicorn

        from . import jobs, serve
        from .live import LiveIndex
    except ImportError:
        sys.exit("The service needs its extra: uv sync --extra serve")
    embedder = models()[0] if args.retriever == "hybrid" else None
    index = LiveIndex(Path(args.docs), embedder)
    report = index.refresh()
    print(f"Indexed {len(index.snapshot.passages)} passages from {len(report['added'])} files.")
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    sync = (lambda: serve.git_pull(args.docs)) if args.pull else None
    model = {"haiku": llm.HAIKU, "sonnet": llm.SONNET}[args.model]
    app = serve.create_app(index, jobs.Queue(args.db), llm.default_backend(), secret, model,
                           args.k, sync)  # fmt: skip
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="askdocs", description=__doc__)
    sub = parser.add_subparsers(required=True)

    sub.add_parser("fetch", help="download SQuAD 2.0 dev (4 MB)").set_defaults(run=cmd_fetch)

    p = sub.add_parser("tune", help="choose settings on the dev split")
    p.add_argument("--retrieval", action="store_true", help="redo the retrieval grid search")
    p.add_argument("--live", action="store_true", help="call the model on a cache miss")
    p.set_defaults(run=cmd_tune)

    p = sub.add_parser("retrieval", help="score the retrievers (needs the embed extra)")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.set_defaults(run=cmd_retrieval)

    p = sub.add_parser("eval", help="score the answers, replaying model replies from the cache")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--live", action="store_true", help="call the model on a cache miss")
    p.set_defaults(run=cmd_eval)

    p = sub.add_parser("demo", help="five questions over a small made-up handbook, no key needed")
    p.add_argument("--live", action="store_true", help="call the model on a cache miss")
    p.set_defaults(run=cmd_demo)

    p = sub.add_parser("ask", help="ask one question over your own folder of .md and .txt files")
    p.add_argument("question")
    p.add_argument("--docs", required=True)
    p.add_argument("--retriever", choices=evaluate.RETRIEVERS, default="bm25")
    p.add_argument("--model", choices=["haiku", "sonnet"], default="haiku")
    p.add_argument("-k", type=int, default=5, help="passages given to the model")
    p.set_defaults(run=cmd_ask)

    p = sub.add_parser("serve", help="HTTP service with /ask and a GitHub webhook")
    p.add_argument("--docs", required=True, help="folder of documents, usually a git checkout")
    p.add_argument("--pull", action="store_true", help="run git pull in --docs before re-indexing")
    p.add_argument("--db", default="data/jobs.sqlite", help="where the job queue is stored")
    p.add_argument("--retriever", choices=["bm25", "hybrid"], default="bm25")
    p.add_argument("--model", choices=["haiku", "sonnet"], default="haiku")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=cmd_serve)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
