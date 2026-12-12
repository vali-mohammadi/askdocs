# askdocs

[![CI](https://github.com/vali-mohammadi/askdocs/actions/workflows/ci.yml/badge.svg)](https://github.com/vali-mohammadi/askdocs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A support assistant that answers from your documents, shows where the answer came from, and admits it when the answer is not there. You point it at a folder of text files and ask a question. You get a short answer with the file and the passage it came from, or "the documents do not answer this".

The hard part of such an assistant is the second case. A model that always answers looks good in a demo and makes things up in production. This repo measures both sides on public data: how often the answer is right, and how often the system answers when it should have refused.

```text
Q: Can I return a lamp after 40 days?
A: After 30 days we do not accept returns
   Source: 04-returns.md

Q: How much does the Lumen lamp cost?
A: The documents do not answer this.
```

That is part of what `askdocs demo` prints, over a made-up handbook.

## Quick start

```bash
git clone https://github.com/vali-mohammadi/askdocs && cd askdocs
uv sync
uv run askdocs demo             # five questions over a made-up handbook, no key needed
uv run askdocs fetch            # SQuAD 2.0 dev set, 4 MB
uv run askdocs eval             # rebuilds the answer table from the cached replies
```

`uv sync --extra embed` adds sentence-transformers and the two small local models, which `askdocs retrieval` and the non-BM25 retrievers need. To ask your own documents:

```bash
uv run askdocs ask --docs path/to/folder "How long is the warranty?"
```

That calls the model. It uses `ANTHROPIC_API_KEY` if set, and the Claude Code CLI if not. The service needs `uv sync --extra serve` and the webhook secret in `ASKDOCS_WEBHOOK_SECRET`. Tests run with `uv run pytest`.

## Results

The test set is 300 questions from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/): 150 that a paragraph answers, and 150 that were written to look answerable but are not. The system does not get the right paragraph. It searches 1,204 paragraphs from 35 Wikipedia articles and gives the top 5 to the model. I ran this on 12 December 2026.

| System | Answer F1 | Correct refusal | Wrong answer | Overall | Source correct | Cost per 100 questions |
|---|---|---|---|---|---|---|
| haiku, no documents | 20.3 | 41.3 | 58.7 | 30.8 (26.3 to 35.7) | n/a | $0.03 |
| sonnet, no documents | 26.9 | 44.0 | 55.3 | 35.5 (30.9 to 40.4) | n/a | $0.39 |
| haiku, bm25 | 76.4 | 84.7 | 15.3 | 80.5 (76.0 to 84.6) | 96.9 | $0.04 |
| haiku, embedding | 76.2 | 86.7 | 13.3 | 81.5 (77.5 to 85.4) | 96.1 | $0.04 |
| haiku, hybrid | 75.9 | 85.3 | 14.7 | 80.6 (76.1 to 84.7) | 96.1 | $0.04 |
| haiku, hybrid+rerank | 79.2 | 84.7 | 15.3 | 82.0 (77.8 to 85.8) | 96.2 | $0.04 |
| sonnet, hybrid+rerank | 85.7 | 76.7 | 23.3 | 81.2 (77.2 to 85.0) | 96.6 | $0.61 |
| haiku, hybrid+rerank, must answer | 87.2 | 0.0 | 99.3 | 43.6 (38.6 to 48.8) | 95.3 | $0.03 |

Answer F1 is token overlap with the human answer, on the 150 answerable questions. Correct refusal and wrong answer are on the 150 unanswerable ones. Overall is the mean over all 300, the way SQuAD 2.0 scores it, with a 95% bootstrap interval. Source correct is how often the passage the model cited contains the human answer.

What I take from it:

- Documents matter most. With the same model, overall goes from 30.8 to 82.0 (+51 points, interval 45 to 57).
- The option to refuse costs some right answers and removes most wrong ones. When Haiku must answer, F1 is 87.2. With the option to refuse it is 79.2, because it refuses 18 of the 150 questions it could have answered. In return, wrong answers on the unanswerable questions fall from 99% to 15%.
- Sonnet is not better overall here (81.2 against 82.0, difference -0.8, interval -4.6 to 3.1) at 17 times the cost. The two fail in opposite ways. Sonnet refuses only 2 answerable questions but answers 35 of the unanswerable ones. Haiku refuses 18 and answers 23.
- The retriever made little difference to the final score. All four are within each other's intervals.

Retrieval alone, without a model. A hit means the paragraph the question was written for is in the top k:

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 80.7 | 93.6 | 95.4 | 0.863 |
| embedding | 68.5 | 90.3 | 94.0 | 0.778 |
| hybrid | 79.4 | 95.0 | 97.2 | 0.864 |
| hybrid+rerank (150 questions) | 93.3 | 97.3 | 98.0 | 0.953 |

The first three rows are on all 2,604 answerable test questions. The reranker is slow on a laptop, so I scored it on the 150 answerable questions of the sample, where plain hybrid has recall@1 of 78.0. It puts the right paragraph first much more often. With five passages going to the model that barely shows in the answers (+1.4 overall against BM25, interval -1.4 to 4.1).

## Where it goes wrong

Every wrong case of `haiku, hybrid+rerank` was read one by one. The notes are in [docs/errors.md](docs/errors.md).

- 23 answers to questions marked unanswerable. In 7 the question changes one detail and the model missed it: a negation, a swapped name, a "Six Years War" that does not exist. In 5 the model cited a different paragraph than the one the question was written for, and in 4 of those that paragraph does answer the question. In the other 11 the question's own paragraph seems to support the answer, for example "What did the UK ban on Sundays due to the embargo?" answered with "flying, driving and boating". So about a third of the wrong answers are clear errors, and the rest are arguments with the labels.
- 18 refusals of answerable questions. In 17 the right paragraph was among the five passages. The prompt tells the model to check every detail of the question, and it is too literal: it refused "How many people died in the outbreak of 1471?", where the passage gives a share of the population and not a count.
- 3 answers that take the wrong fact from the right paragraph, and 3 that are right but several times longer than the human answer.

## How it works

```mermaid
flowchart LR
    A[folder of .md and .txt] --> B[passages]
    B --> C[BM25]
    B --> D[embeddings]
    C --> E[rank fusion]
    D --> E
    E --> F[reranker, optional]
    F --> G[top 5 passages]
    Q[question] --> C & D
    G --> H[Claude]
    H --> I["answer + passage number, or not_in_documents"]
```

- Passages: markdown is split at headings, then into chunks of whole sentences. For SQuAD each paragraph stays whole, because that scored best on the dev split.
- Four retrievers behind one `search(query, k)`: my own BM25, `all-MiniLM-L6-v2` embeddings in a numpy matrix, the two fused by reciprocal rank, and that list reordered by a small cross-encoder.
- The model must reply with JSON: an answer and the number of the passage it used, or `not_in_documents`. A reply that does not parse counts as wrong. 3 of the 2,400 test replies did not parse.
- Every model reply is cached on disk, so the evaluation replays without a key.

`askdocs serve` runs the same thing as an HTTP service, with a GitHub webhook that re-indexes only the files that changed when the documents repository gets a push: signature check, idempotent deliveries, a SQLite job queue with retries. [docs/webhooks.md](docs/webhooks.md) explains each step.

## Limits

- The "unanswerable" labels are noisy for this use. A SQuAD question is unanswerable from its own paragraph, and I search 1,204 of them. Of the 23 wrong answers, 4 were answered correctly from another paragraph and 11 more look answerable. So the true wrong-answer rate is lower than 15%, and I cannot say by how much without relabelling.
- Retrieval is easy on this data. The question writers were looking at the paragraph, so questions share words with it. That is why BM25 alone does so well. On real support questions I would expect the gap between the retrievers to be larger.
- 300 questions give intervals of about 4 points each way. The differences between the retrievers, and between Haiku and Sonnet overall, are inside that.
- One reader judged the error cases, and "source correct" only checks that the cited passage contains the answer string.
- I changed the prompt once on the dev split to make it stricter. That cut wrong answers and raised refusals of answerable questions. The numbers for both prompts are in [docs/evaluation.md](docs/evaluation.md).
- I did not run "must answer" with Sonnet. All model calls for the project cost 4.06 dollars, and that run would have taken it past the cap I had set.
- English Wikipedia paragraphs are not a product handbook. The bundled handbook is made up and only there for the demo.
- I ran the models through the Claude Code CLI. The cost column is what the CLI reported, and the CLI adds its own tokens to every call. I tested the webhook with signed requests I built myself and did not register it with a live GitHub repository.

## Credits

Data: Rajpurkar, Jia and Liang, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (2018), CC BY-SA 4.0, built on Wikipedia text. BM25 is from Robertson and Zaragoza (2009), reciprocal rank fusion from Cormack, Clarke and Büttcher (2009). The embedding model is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and the reranker is [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), both Apache 2.0.

MIT licence for the code. The files under `results/` quote SQuAD text and stay under CC BY-SA 4.0.
