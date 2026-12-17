<h1 align="center">askdocs</h1>

<p align="center">
  <b>Answers questions from your own documents, shows the passage it used,<br>
  and says "the documents do not answer this" when they do not.</b><br>
  <sub>On 150 unanswerable questions, a model forced to answer was wrong 99% of the time. Allowed to refuse, 15%.</sub>
</p>

<p align="center">
  <a href="https://github.com/vali-mohammadi/askdocs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/vali-mohammadi/askdocs/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="Claude Haiku and Sonnet" src="https://img.shields.io/badge/models-Claude%20Haiku%20%7C%20Sonnet-D97757">
  <img alt="Evaluated on SQuAD 2.0" src="https://img.shields.io/badge/eval-SQuAD%202.0-5B7CFA">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

https://github.com/user-attachments/assets/9e867d90-ad34-4db3-ad37-7e7592a61f8f

## Try it with your coding agent

Clone the repo, open it in Claude Code or any coding agent, and paste:

```text
Walk me through this repo in 10 minutes. Show real output, not summaries.
1. Run `uv sync` and `uv run askdocs demo` (no API key). Show which questions get an answer
   with its source and which get "The documents do not answer this."
2. Read src/askdocs/answer.py: how does the reply format let the model refuse?
3. Run `uv run askdocs fetch` then `uv run askdocs eval`. Put the row "haiku, hybrid+rerank,
   must answer" next to "haiku, hybrid+rerank" and explain the gap in wrong answers.
4. Open docs/errors.md and name two wrong answers that are real errors and one that is arguable.
Don't commit, push, or touch files outside this folder.
```

<details>
<summary>A prompt for product managers</summary>

```text
Explain this repository to me like a product manager, no code, under 300 words: what a support
assistant gains and loses when it is allowed to say "I don't know", what the evaluation shows and
what it cannot show, and what you would still worry about before putting it in front of customers.
End with three questions to ask a team that wants to build something like this.
```
</details>

## Results

300 questions from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/): 150 that a paragraph answers, and 150 written to look answerable but are not. The system is not given the right paragraph. It searches 1,204 paragraphs from 35 Wikipedia articles and passes the top 5 to the model. Run on 12 December 2026.

| System | Overall | Answer F1 | Correct refusal | Wrong answer |
|---|:-:|:-:|:-:|:-:|
| haiku, no documents | 30.8 | 20.3 | 41.3 | 58.7 |
| haiku, hybrid+rerank | 82.0 | 79.2 | 84.7 | 15.3 |
| sonnet, hybrid+rerank | 81.2 | 85.7 | 76.7 | 23.3 |
| haiku, hybrid+rerank, must answer | 43.6 | 87.2 | 0.0 | 99.3 |

Answer F1 is token overlap with the human answer, on the 150 answerable questions. Correct refusal and wrong answer are on the 150 unanswerable ones. Overall is the mean over all 300, the way SQuAD 2.0 scores it.

- **Documents matter most.** With the same model, overall goes from 30.8 to 82.0 (+51 points, 95% interval 45 to 57).
- **The option to refuse trades some right answers for far fewer wrong ones.** Haiku's F1 drops from 87.2 to 79.2 because it refuses 18 answerable questions. Wrong answers on unanswerable questions fall from 99% to 15%.
- **Sonnet is not better overall** (81.2 against 82.0, difference -0.8, interval -4.6 to 3.1) at 17 times the cost. Sonnet refuses 2 answerable questions but answers 35 unanswerable ones. Haiku refuses 18 and answers 23.
- **The retriever hardly matters here.** All four land within each other's intervals.

<details>
<summary>All eight systems, with intervals and cost</summary>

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

Source correct is how often the passage the model cited contains the human answer. Intervals are 95% bootstrap over questions.

Retrieval alone, without a model. A hit means the paragraph the question was written for is in the top k:

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 80.7 | 93.6 | 95.4 | 0.863 |
| embedding | 68.5 | 90.3 | 94.0 | 0.778 |
| hybrid | 79.4 | 95.0 | 97.2 | 0.864 |
| hybrid+rerank (150 questions) | 93.3 | 97.3 | 98.0 | 0.953 |

The first three rows are on all 2,604 answerable test questions. The reranker is slow on a laptop, so I scored it on the 150 answerable questions of the sample, where plain hybrid has recall@1 of 78.0. With five passages going to the model, that barely shows in the answers (+1.4 overall against BM25, interval -1.4 to 4.1).
</details>

<details>
<summary>Where it goes wrong</summary>

Every wrong case of `haiku, hybrid+rerank` was read one by one. The notes are in [docs/errors.md](docs/errors.md).

- **23 answers to questions marked unanswerable.** In 7 the question changes one detail and the model missed it: a negation, a swapped name, a "Six Years War" that does not exist. In 5 the model cited a different paragraph than the one the question was written for, and in 4 of those that paragraph does answer the question. In the other 11 the question's own paragraph seems to support the answer, for example "What did the UK ban on Sundays due to the embargo?" answered with "flying, driving and boating". So about a third are clear errors, and the rest are arguments with the labels.
- **18 refusals of answerable questions.** In 17 the right paragraph was among the five passages. The prompt tells the model to check every detail of the question, and it is too literal: it refused "How many people died in the outbreak of 1471?", where the passage gives a share of the population and not a count.
- **3 answers that take the wrong fact from the right paragraph,** and 3 that are right but several times longer than the human answer.
</details>

## What happened

From `askdocs demo`: five questions over a made-up lamp company handbook. The handbook answers three.

| Question | Answer | |
|---|---|---|
| Can I return a lamp after 40 days? | After 30 days we do not accept returns | Answered, with `04-returns.md` and the passage it came from. |
| How much does the Lumen lamp cost? | The documents do not answer this. | Refused. The handbook has no price. |
| How do I reset the lamp to factory settings? | turn it off, then hold the power button for 10 seconds until the ring blinks white three times | Answered, with `02-setup-and-reset.md` and the passage. |
| Does the lamp work with Apple HomeKit? | The documents do not answer this. | Refused. |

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

- **Passages.** Markdown is split at headings, then into chunks of whole sentences. For SQuAD each paragraph stays whole, because that scored best on the dev split.
- **Four retrievers behind one `search(query, k)`.** My own BM25, `all-MiniLM-L6-v2` embeddings in a numpy matrix, the two fused by reciprocal rank, and that list reordered by a small cross-encoder.
- **Strict reply format.** The model must reply with JSON: an answer and the number of the passage it used, or `not_in_documents`. A reply that does not parse counts as wrong. 3 of the 2,400 test replies did not parse.
- **Replayable.** Every model reply is cached on disk, so the evaluation reruns without a key.
- **A service too.** `askdocs serve` runs the same thing over HTTP, with a GitHub webhook that re-indexes only the files that changed when the documents repository gets a push: signature check, idempotent deliveries, a SQLite job queue with retries. [docs/webhooks.md](docs/webhooks.md) explains each step.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. The demo and the evaluation replay need no API key:

```bash
git clone https://github.com/vali-mohammadi/askdocs && cd askdocs
uv sync
uv run askdocs demo             # five questions over a made-up handbook
uv run askdocs fetch            # SQuAD 2.0 dev set, 4 MB
uv run askdocs eval             # rebuilds the answer table from the cached replies
uv run pytest                   # tests
```

`uv sync --extra embed` adds sentence-transformers and the two small local models, which `askdocs retrieval` and the non-BM25 retrievers need. To ask your own documents:

```bash
uv run askdocs ask --docs path/to/folder "How long is the warranty?"
```

That calls the model. It uses `ANTHROPIC_API_KEY` if set, and the Claude Code CLI if not. The service needs `uv sync --extra serve` and the webhook secret in `ASKDOCS_WEBHOOK_SECRET`.

## Known gaps

- **The "unanswerable" labels are noisy for this use.** A SQuAD question is unanswerable from its own paragraph, and I search 1,204 of them. Of the 23 wrong answers, 4 were answered correctly from another paragraph and 11 more look answerable. So the true wrong-answer rate is lower than 15%, and I cannot say by how much without relabelling.
- **Retrieval is easy on this data.** The question writers were looking at the paragraph, so questions share words with it. That is why BM25 alone does so well. On real support questions I would expect the gap between the retrievers to be larger.
- 300 questions give intervals of about 4 points each way. The differences between the retrievers, and between Haiku and Sonnet overall, are inside that.
- One reader judged the error cases, and "source correct" only checks that the cited passage contains the answer string.
- I changed the prompt once on the dev split to make it stricter. That cut wrong answers and raised refusals of answerable questions. The numbers for both prompts are in [docs/evaluation.md](docs/evaluation.md).
- I did not run "must answer" with Sonnet. All model calls for the project cost 4.06 dollars, and that run would have taken it past the cap I had set.
- English Wikipedia paragraphs are not a product handbook. The bundled handbook is made up and only there for the demo.
- I ran the models through the Claude Code CLI. The cost column is what the CLI reported, and the CLI adds its own tokens to every call. I tested the webhook with signed requests I built myself and did not register it with a live GitHub repository.

Want to try it on your own documents? [Open an issue](https://github.com/vali-mohammadi/askdocs/issues/new/choose).

<details>
<summary>Repo layout</summary>

| Folder | Contents |
|---|---|
| [`src/askdocs/`](src/askdocs/) | Chunking, retrievers, answer prompt, evaluation, demo handbook, webhook service and job queue |
| [`tests/`](tests/) | Unit tests for each module, the demo and the service |
| [`docs/`](docs/) | [Evaluation setup](docs/evaluation.md), [error reading](docs/errors.md), [webhook](docs/webhooks.md) |
| [`results/`](results/) | Result tables, per-question rows and the cached model replies |
</details>

## Follow Agent Deployed

Agent Deployed simulates one piece of a real company, then solves its problem with AI agents.

<p>
  <a href="https://www.youtube.com/@AgentDeployed"><img alt="YouTube" src="https://img.shields.io/badge/YouTube-Agent%20Deployed-FF0000?logo=youtube&logoColor=white"></a>
  <a href="https://www.instagram.com/agentdeployed/"><img alt="Instagram" src="https://img.shields.io/badge/Instagram-Agent%20Deployed-E4405F?logo=instagram&logoColor=white"></a>
  <a href="https://www.linkedin.com/in/vali-mohammadi/"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Vali%20Mohammadi-0A66C2?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0yMC40NDcgMjAuNDUyaC0zLjU1NHYtNS41NjljMC0xLjMyOC0uMDI3LTMuMDM3LTEuODUyLTMuMDM3LTEuODUzIDAtMi4xMzYgMS40NDUtMi4xMzYgMi45Mzl2NS42NjdIOS4zNTFWOWgzLjQxNHYxLjU2MWguMDQ2Yy40NzctLjkgMS42MzctMS44NSAzLjM3LTEuODUgMy42MDEgMCA0LjI2NyAyLjM3IDQuMjY3IDUuNDU1djYuMjg2ek01LjMzNyA3LjQzM2MtMS4xNDQgMC0yLjA2My0uOTI2LTIuMDYzLTIuMDY1IDAtMS4xMzguOTItMi4wNjMgMi4wNjMtMi4wNjMgMS4xNCAwIDIuMDY0LjkyNSAyLjA2NCAyLjA2MyAwIDEuMTM5LS45MjUgMi4wNjUtMi4wNjQgMi4wNjV6bTEuNzgyIDEzLjAxOUgzLjU1NVY5aDMuNTY0djExLjQ1MnpNMjIuMjI1IDBIMS43NzFDLjc5MiAwIDAgLjc3NCAwIDEuNzI5djIwLjU0MkMwIDIzLjIyNy43OTIgMjQgMS43NzEgMjRoMjAuNDUxQzIzLjIgMjQgMjQgMjMuMjI3IDI0IDIyLjI3MVYxLjcyOUMyNCAuNzc0IDIzLjIgMCAyMi4yMjIgMGguMDAzeiIvPjwvc3ZnPg%3D%3D"></a>
</p>

## Licence

MIT for the code. See [LICENSE](LICENSE). To cite this work, use [CITATION.cff](CITATION.cff).

The files under `results/` quote SQuAD text and stay under CC BY-SA 4.0.

Data: Rajpurkar, Jia and Liang, [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (2018), CC BY-SA 4.0, built on Wikipedia text. BM25 is from Robertson and Zaragoza (2009), reciprocal rank fusion from Cormack, Clarke and Büttcher (2009). The embedding model is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and the reranker is [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), both Apache 2.0.
