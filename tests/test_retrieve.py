import math

import numpy as np
import pytest

from askdocs import retrieve

DOCS = [
    "the cat sat on the mat",
    "dogs chase the cat",
    "shipping takes three days",
    "returns are accepted within thirty days",
]


class WordEmbedder:
    """One dimension per known word, so similar wording means similar vectors."""

    words = ("cat", "dog", "shipping", "returns", "days", "parcel", "refund")
    synonyms = {"dogs": "dog", "parcel": "shipping", "refund": "returns"}

    def encode(self, texts):
        rows = []
        for text in texts:
            tokens = [self.synonyms.get(t, t) for t in retrieve.tokenize(text)]
            row = np.array([float(tokens.count(w)) for w in self.words]) + 1e-6
            rows.append(row / np.linalg.norm(row))
        return np.array(rows)


def test_bm25_matches_the_formula_by_hand():
    bm25 = retrieve.BM25(DOCS, k1=1.2, b=0.75)
    lengths = [6, 4, 4, 6]
    idf = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5))  # "cat" is in two of four documents
    expected = [
        idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * n / 5.0)) if i < 2 else 0.0
        for i, n in enumerate(lengths)
    ]
    assert bm25.scores("cat") == pytest.approx(expected)
    assert bm25.search("cat", 2) == [1, 0]  # the shorter document wins


def test_bm25_ignores_unknown_words_and_case():
    bm25 = retrieve.BM25(DOCS)
    assert bm25.search("SHIPPING zebra", 1) == [2]
    assert not bm25.scores("zebra").any()


def test_ties_go_to_the_lower_index():
    assert retrieve.top(np.array([0.5, 1.0, 1.0, 0.1]), 3) == [1, 2, 0]


def test_embedding_finds_a_passage_that_shares_no_word():
    embedding = retrieve.Embedding(DOCS, WordEmbedder())
    assert embedding.search("where is my parcel", 1) == [2]
    assert retrieve.BM25(DOCS).scores("where is my parcel").max() == 0


def test_rrf_by_hand():
    fused = retrieve.rrf([[0, 1, 2], [2, 0, 3]], k=4, c=60)
    assert fused == [0, 2, 1, 3]
    # 0: 1/61 + 1/62, 2: 1/63 + 1/61, 1: 1/62, 3: 1/63
    assert 1 / 61 + 1 / 62 > 1 / 63 + 1 / 61 > 1 / 62 > 1 / 63


def test_hybrid_uses_both_signals():
    built = retrieve.build(DOCS, ["bm25", "embedding", "hybrid"], WordEmbedder())
    query = "refund for the cat"
    hybrid = built["hybrid"].search(query, 3)
    # the best lexical hit and the best embedding hit both make the fused top 3
    assert built["bm25"].search(query, 1)[0] in hybrid
    assert built["embedding"].search(query, 1)[0] in hybrid


def test_rerank_reorders_only_the_head():
    class Base:
        def search(self, query, k):
            return [0, 1, 2, 3][:k]

    class PreferLong:
        def score(self, query, texts):
            return [len(t) for t in texts]

    rerank = retrieve.Rerank(Base(), DOCS, PreferLong(), depth=2)
    assert rerank.search("anything", 4) == [0, 1, 2, 3]
    rerank = retrieve.Rerank(Base(), DOCS, PreferLong(), depth=3)
    assert rerank.search("anything", 4) == [2, 0, 1, 3]


def test_build_says_what_is_missing():
    with pytest.raises(RuntimeError, match="embed"):
        retrieve.build(DOCS, ["hybrid"])
    assert list(retrieve.build(DOCS, ["bm25"])) == ["bm25"]
