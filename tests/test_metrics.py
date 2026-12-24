import pytest

from rag_evalkit import metrics


def row(i, correct=True, answerable=True, answered=True, **more):
    return {"id": f"q{i}", "answerable": answerable, "answered": answered, "correct": correct, **more}


def test_answers_and_refusals_are_counted_apart():
    rows = [
        row(1),
        row(2, correct=False),
        row(3, correct=False, answered=False),
        row(4, answerable=False, answered=False, correct=None),
        row(5, answerable=False, correct=None),
    ]
    s = metrics.score(rows)
    assert (s["correct"], s["wrong"], s["not_answered"], s["invented"]) == (1, 1, 1, 1)
    assert s["accuracy"] == pytest.approx(1 / 3)
    assert s["refusal_accuracy"] == 0.5


def test_search_metrics():
    rows = [
        row(1, retrieved=["a", "b", "c"], relevant=["b", "z"]),
        row(2, retrieved=["a"], relevant=["x"]),
    ]
    s = metrics.score(rows)
    assert (s["hit_rate"], s["recall"], s["mrr"]) == (0.5, 0.25, 0.25)


def test_evidence_that_was_judged_by_the_project_itself():
    s = metrics.score(
        [row(1, evidence=[True, False], citations=[True]), row(2, evidence=[False], citations=[])]
    )
    assert (s["hit_rate"], s["recall"], s["mrr"], s["citation_accuracy"]) == (0.5, 0.25, None, 1)


def test_a_metric_without_data_is_none_not_zero():
    s = metrics.score([row(1)])
    assert (
        s["hit_rate"]
        is s["mrr"]
        is s["citation_accuracy"]
        is s["usd"]
        is s["ms_p50"]
        is s["refusal_accuracy"]
        is None
    )


def test_percentile_interpolates():
    assert metrics.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert metrics.percentile([5], 0.95) == 5


def test_sign_flip_is_the_exact_binomial_for_single_questions():
    assert metrics.sign_flip([-1] * 6) == 2 / 64
    assert metrics.sign_flip([1, -1, 0]) == 1


def test_a_worse_run_is_called_worse_only_beyond_chance():
    base = [row(i) for i in range(20)]
    five_lost = [row(i, correct=i >= 5) for i in range(20)]
    six_lost = [row(i, correct=i >= 6) for i in range(20)]
    assert metrics.compare(base, five_lost)["verdict"] == "no clear change"
    assert metrics.compare(base, six_lost)["verdict"] == "worse"
    assert metrics.compare(six_lost, base)["verdict"] == "better"


def test_repeats_of_one_question_count_once():
    base = [row(i, group="same question") for i in range(6)]
    new = [row(i, correct=False, group="same question") for i in range(6)]
    assert metrics.compare(base, new)["p"] == 1


def test_kappa():
    assert metrics.kappa([True, True, False, False], [True, True, False, False]) == 1
    assert metrics.kappa([True, False, True, False], [True, True, False, False]) == 0
    assert metrics.kappa([True, True], [True, True]) is None
