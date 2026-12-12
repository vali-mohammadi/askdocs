import pytest

from askdocs import metrics


def test_normalize_follows_squad():
    assert metrics.normalize("The  Eiffel-Tower, in Paris!") == "eiffeltower in paris"


def test_exact_and_f1_take_the_best_gold():
    golds = ["10th and 11th centuries", "in the 10th and 11th centuries"]
    assert metrics.exact("the 10th and 11th centuries", golds) == 1.0
    assert metrics.exact("11th century", golds) == 0.0
    # prediction "11th centuries": 2 shared tokens, precision 1, recall 2/4
    assert metrics.f1("11th centuries", golds) == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert metrics.f1("France", golds) == 0.0
    assert metrics.f1("", golds) == 0.0


def test_contains_matches_whole_words_only():
    assert metrics.contains("It was built in 1889, in Paris.", ["1889"])
    assert not metrics.contains("It was built in 18890.", ["1889"])
    assert not metrics.contains("anything", ["the"])  # a gold that normalises to nothing


def test_retrieval_metrics():
    assert metrics.recall_at(3, 5) == 1.0
    assert metrics.recall_at(6, 5) == 0.0
    assert metrics.recall_at(None, 10) == 0.0
    assert metrics.reciprocal_rank(4) == 0.25
    assert metrics.reciprocal_rank(11) == 0.0
    assert metrics.reciprocal_rank(None) == 0.0


def test_bootstrap_brackets_the_mean_and_is_repeatable():
    values = [1.0] * 70 + [0.0] * 30
    low, high = metrics.bootstrap(values)
    assert 0.55 < low < 0.7 < high < 0.85
    assert metrics.bootstrap(values) == (low, high)
    assert metrics.bootstrap([1.0] * 10) == (1.0, 1.0)


def test_paired_difference():
    diff, low, high = metrics.paired_difference([1, 1, 1, 0] * 25, [0, 1, 0, 0] * 25)
    assert diff == 0.5
    assert 0.35 < low < 0.5 < high < 0.65
