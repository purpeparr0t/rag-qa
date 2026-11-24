import pytest

from ragqa.metrics import contains, exact_match, f1, normalize_answer, score


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("an apple, a pear") == "apple pear"


def test_em_ignores_case_articles_punct():
    assert exact_match("the Manama.", "Manama") == 1.0
    assert exact_match("Manama city", "Manama") == 0.0


def test_f1_partial():
    # pred 2 tokens, gold 1 token, 1 shared -> P=.5 R=1 F1=2/3
    assert f1("Manama city", "Manama") == pytest.approx(2 / 3)
    assert f1("Riffa", "Manama") == 0.0


def test_best_over_multiple_golds():
    s = score("Denver Broncos", ["Broncos", "Denver Broncos", "the Broncos"])
    assert s["em"] == 1.0 and s["f1"] == 1.0


def test_contains_word_boundary():
    assert contains("It was in 1990 exactly", "1990") == 1.0
    assert contains("19901", "1990") == 0.0
