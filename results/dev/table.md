Retrieval, all 3324 answerable questions

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 78.0 | 91.2 (90.2 to 92.2) | 93.8 | 0.838 |
| embedding | 63.1 | 86.7 (85.6 to 87.9) | 92.1 | 0.733 |
| hybrid | 74.5 | 93.5 (92.7 to 94.3) | 95.9 | 0.827 |

Retrieval, the 50 answerable questions in the sample

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 74.0 | 92.0 (84.0 to 98.0) | 98.0 | 0.834 |
| embedding | 64.0 | 90.0 (80.0 to 98.0) | 94.0 | 0.735 |
| hybrid | 82.0 | 94.0 (86.0 to 100.0) | 96.0 | 0.877 |
| hybrid+rerank | 88.0 | 96.0 (90.0 to 100.0) | 100.0 | 0.922 |

Answers, 100 questions

| System | Overall | Exact match | F1 | Correct refusal | Wrong answer | Citation correct | Cost per 100 |
|---|---|---|---|---|---|---|---|
| haiku, bm25, top 5 | 83.2 (76.4 to 89.9) | 60.0 | 74.4 (63.0 to 84.5) | 92.0 (84.0 to 98.0) | 6.0 | 97.6 | $0.04 |
| haiku, embedding, top 5 | 80.8 (73.0 to 87.8) | 60.0 | 71.7 (60.2 to 82.7) | 90.0 (82.0 to 98.0) | 8.0 | 92.7 | $0.03 |
| haiku, hybrid, top 5 | 81.8 (74.5 to 88.4) | 62.0 | 73.5 (62.2 to 84.1) | 90.0 (82.0 to 98.0) | 10.0 | 95.2 | $0.03 |
| haiku, hybrid+rerank, top 5 | 83.2 (76.2 to 89.6) | 62.0 | 74.5 (63.8 to 84.9) | 92.0 (84.0 to 98.0) | 8.0 | 93.0 | $0.04 |
| haiku, hybrid, top 3 | 81.9 (74.3 to 88.7) | 64.0 | 75.7 (64.6 to 86.0) | 88.0 (78.0 to 96.0) | 12.0 | 95.2 | $0.03 |
| haiku, hybrid, top 10 | 81.2 (73.5 to 87.8) | 58.0 | 74.3 (63.5 to 84.2) | 88.0 (78.0 to 96.0) | 12.0 | 93.0 | $0.05 |
