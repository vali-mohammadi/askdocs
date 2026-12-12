Retrieval, all 2604 answerable questions

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 80.7 | 93.6 (92.7 to 94.5) | 95.4 | 0.863 |
| embedding | 68.5 | 90.3 (89.1 to 91.5) | 94.0 | 0.778 |
| hybrid | 79.4 | 95.0 (94.1 to 95.9) | 97.2 | 0.864 |

Retrieval, the 150 answerable questions in the sample

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| bm25 | 78.0 | 94.0 (90.0 to 97.3) | 94.7 | 0.851 |
| embedding | 67.3 | 90.7 (86.0 to 95.3) | 93.3 | 0.762 |
| hybrid | 78.0 | 93.3 (89.3 to 96.7) | 97.3 | 0.852 |
| hybrid+rerank | 93.3 | 97.3 (94.7 to 99.3) | 98.0 | 0.953 |

Answers, 300 questions

| System | Overall | Exact match | F1 | Correct refusal | Wrong answer | Citation correct | Cost per 100 |
|---|---|---|---|---|---|---|---|
| haiku, no documents | 30.8 (26.3 to 35.7) | 8.7 | 20.3 (15.8 to 25.5) | 41.3 (33.3 to 49.3) | 58.7 | n/a | $0.03 |
| sonnet, no documents | 35.5 (30.9 to 40.4) | 11.3 | 26.9 (21.8 to 32.4) | 44.0 (36.0 to 51.3) | 55.3 | n/a | $0.39 |
| haiku, bm25 | 80.5 (76.0 to 84.6) | 64.0 | 76.4 (70.5 to 82.2) | 84.7 (78.7 to 90.0) | 15.3 | 96.9 | $0.04 |
| haiku, embedding | 81.5 (77.5 to 85.4) | 62.7 | 76.2 (70.0 to 82.4) | 86.7 (81.3 to 92.0) | 13.3 | 96.1 | $0.04 |
| haiku, hybrid | 80.6 (76.1 to 84.7) | 62.0 | 75.9 (69.8 to 81.6) | 85.3 (79.3 to 90.7) | 14.7 | 96.1 | $0.04 |
| haiku, hybrid+rerank | 82.0 (77.8 to 85.8) | 65.3 | 79.2 (73.4 to 85.1) | 84.7 (78.7 to 90.0) | 15.3 | 96.2 | $0.04 |
| sonnet, hybrid+rerank | 81.2 (77.2 to 85.0) | 67.3 | 85.7 (81.7 to 89.5) | 76.7 (69.3 to 83.3) | 23.3 | 96.6 | $0.61 |
| haiku, hybrid+rerank, must answer | 43.6 (38.6 to 48.8) | 75.3 | 87.2 (83.0 to 91.3) | 0.0 (0.0 to 0.0) | 99.3 | 95.3 | $0.03 |

Paired differences in points, over the same questions

| A | B | Overall, A - B | F1, A - B | Correct refusal, A - B |
|---|---|---|---|---|
| haiku, hybrid+rerank | haiku, no documents | +51.1 (+45.2 to +56.9) | +58.9 (+52.3 to +65.9) | +43.3 (+34.0 to +53.3) |
| sonnet, hybrid+rerank | sonnet, no documents | +45.7 (+39.6 to +51.3) | +58.8 (+53.0 to +64.4) | +32.7 (+22.7 to +42.7) |
| sonnet, hybrid+rerank | haiku, hybrid+rerank | -0.8 (-4.6 to +3.1) | +6.5 (+1.0 to +12.1) | -8.0 (-13.3 to -2.7) |
| haiku, hybrid+rerank | haiku, hybrid+rerank, must answer | +38.4 (+31.6 to +45.0) | -8.0 (-14.2 to -1.8) | +84.7 (+78.7 to +90.0) |
| haiku, hybrid+rerank | haiku, bm25 | +1.4 (-1.4 to +4.1) | +2.9 (-1.2 to +7.0) | +0.0 (-3.3 to +4.0) |
