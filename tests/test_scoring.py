import pytest

from odia_asr.scoring import bootstrap_ci, cer, score_clip, wer


def test_identical_after_normalisation_has_no_errors():
    s = score_clip("ଆଜି ବର୍ଷା ହେବ, ଛତା ନିଅ ।", "ଆଜି ବର୍ଷା ହେବ ଛତା ନିଅ")
    assert s.word_errors == 0
    assert s.char_errors == 0
    assert s.ref_words == 5


def test_one_substitution():
    s = score_clip("କ ଖ ଗ", "କ ଘ ଗ")
    assert (s.word_sub, s.word_del, s.word_ins) == (1, 0, 0)
    assert s.char_errors == 1


def test_empty_hypothesis_is_all_deletions():
    s = score_clip("କ ଖ ଗ", "")
    assert (s.word_sub, s.word_del, s.word_ins) == (0, 3, 0)
    assert s.char_errors == s.ref_chars == 5


def test_insertion():
    s = score_clip("କ ଖ", "କ ଖ ଗ")
    assert (s.word_sub, s.word_del, s.word_ins) == (0, 0, 1)


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        score_clip(" । ", "କ")


def test_corpus_rates_sum_counts_over_clips():
    scores = [score_clip("କ ଖ ଗ ଘ", "କ ଖ ଗ ଘ"), score_clip("କ ଖ", "କ")]
    assert wer(scores) == pytest.approx(1 / 6)
    # 7 + 3 reference code points (spaces included); "କ ଖ" -> "କ" deletes a space and a letter
    assert cer(scores) == pytest.approx(2 / 10)


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate():
    scores = [score_clip("କ ଖ ଗ", "କ ଖ ଗ")] * 5 + [score_clip("କ ଖ ଗ", "କ ଘ ଗ")] * 5
    a = bootstrap_ci(scores, wer, n_resamples=200, seed=1)
    assert a == bootstrap_ci(scores, wer, n_resamples=200, seed=1)
    assert a[0] <= wer(scores) <= a[1]
