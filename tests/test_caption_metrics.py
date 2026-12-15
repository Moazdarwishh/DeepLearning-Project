import pytest

pytest.importorskip("nltk")

from src.evaluation.metrics import bleu_scores, rouge_l


def test_perfect_caption_scores_one():
    refs = [["a small red bird with black wings"]]
    scores = bleu_scores(refs, ["a small red bird with black wings"])
    assert all(v == pytest.approx(1.0) for v in scores.values())
    assert rouge_l(refs, ["a small red bird with black wings"]) == pytest.approx(1.0)


def test_unrelated_caption_scores_low():
    refs = [["a small red bird with black wings"]]
    assert bleu_scores(refs, ["the cat sat on a mat today"])["bleu4"] < 0.1
    assert rouge_l(refs, ["green tree"]) == 0.0


def test_rouge_l_uses_the_best_reference():
    refs = [["a blue bird", "a red bird with a long tail"]]
    assert rouge_l(refs, ["a red bird with a long tail"]) == pytest.approx(1.0)


def test_rouge_l_known_value():
    assert rouge_l([["a b c d"]], ["a c"]) == pytest.approx(2 * (1.0 * 0.5) / 1.5)
