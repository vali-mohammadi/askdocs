# How the evaluation is set up

## Data

SQuAD 2.0 dev set, version 2.0, from the official site (CC BY-SA 4.0). `askdocs fetch` downloads it and checks its SHA-256. It has 35 Wikipedia articles, 1,204 paragraphs and 11,873 questions. 5,945 of the questions are marked as not answerable from their paragraph. Crowd workers wrote those to look like real questions about the paragraph.

I picked it because the questions are written by people, it has unanswerable questions by design, and the licence allows reuse. I did not find a public set of support questions over a product handbook with both properties.

## One corpus

All 1,204 paragraphs go into one index, from development and test articles alike. A question is never shown its own paragraph directly. The retriever has to find it among the others.

## Split

By article, so no article has questions on both sides. The 17 articles with the lowest SHA-256 of their title are the test split (5,414 questions, 2,604 answerable). The other 18 are for development (6,459 questions, 3,324 answerable). The split is in `data.test_articles` and does not depend on file order.

For the model runs I took a sample from each split: the answerable and the unanswerable questions with the lowest SHA-256 of their id. 50 + 50 on dev, 150 + 150 on test.

## What was chosen on the dev split

Retrieval settings, by grid search on all 3,324 answerable dev questions (`results/tuned.json` has every value tried):

| Setting | Tried | Chosen |
|---|---|---|
| Passage size | whole paragraph, 100 words, 60 words | whole paragraph |
| Article title in front of the passage | yes, no | no |
| BM25 k1 | 0.6, 0.9, 1.2, 1.5, 2.0 | 0.6 |
| BM25 b | 0.4, 0.6, 0.75, 0.9 | 0.9 |

Passage size mattered (hybrid recall@5 of 93.4 whole, 91.7 at 100 words, 90.8 at 60 words, each with its better title setting). The title and the BM25 settings moved the score by less than a point. k1 landed on the edge of the grid, and I did not extend it. The reranker looks at the top 20 hybrid results. I did not tune that number. Reciprocal rank fusion uses c = 60, the value from the paper, also not tuned.

The prompt. I wrote one, ran it on the 100 dev questions with Haiku and the hybrid retriever, read the errors, and made it stricter once: it now tells the model to compare every name, number, date and qualifier in the question with the passage.

| Prompt | Overall | Answer F1 | Correct refusal |
|---|---|---|---|
| first | 79.0 | 78.0 | 80.0 |
| stricter (used) | 81.8 | 73.5 | 90.0 |

On 100 questions that difference is inside the noise. I kept the stricter one because a wrong answer costs more than a refusal in a support setting. The 18 refusals of answerable test questions are the price.

Retriever and number of passages, with the final prompt, Haiku, 100 dev questions (`results/dev/table.md`):

| System | Overall |
|---|---|
| bm25, top 5 | 83.2 |
| embedding, top 5 | 80.8 |
| hybrid, top 5 | 81.8 |
| hybrid+rerank, top 5 | 83.2 |
| hybrid, top 3 | 81.9 |
| hybrid, top 10 | 81.2 |

All six are within each other's intervals. The code takes the highest, which was hybrid+rerank by a fraction of a point over BM25. An honest reading is that the dev split could not separate them.

## Test

Each system saw each test question once. The run was stopped and restarted one time to remove a system that did not fit in the budget (Sonnet with "must answer"). The systems that had already finished were replayed from the cache, not called again.

## Metrics

- Retrieval: a passage is a hit when it comes from the paragraph the question was written for and contains one of the human answers. Recall@k and MRR@10 on answerable questions only.
- Exact match and token F1: the SQuAD normalisation (lower case, no punctuation, no articles), best over the human answers. A refusal of an answerable question scores 0.
- Correct refusal: share of unanswerable questions where the reply was `not_in_documents`. Wrong answer: share where the reply was an answer. A reply that does not parse is neither.
- Overall: mean over all questions of F1 (answerable) or correct refusal (unanswerable). This is how SQuAD 2.0 computes its F1.
- Source correct: among answered answerable questions, the cited passage contains one of the human answers.
- Intervals: percentile bootstrap over questions, 2,000 resamples. Differences are paired over the same questions.

## Cost

`results/cost.json`. All model calls for the project, dev runs included, came to 4.06 US dollars as the Claude Code CLI reported it: 1.04 for 2,999 Haiku calls and 3.02 for 600 Sonnet calls. The CLI adds roughly 850 tokens of its own to each call, and the models spend some hidden reasoning tokens, so the direct API with a tight setup should cost less. I turned prompt caching off for these calls, because every prompt is different and writing the cache only added cost.
