import pytest

from odia_asr.scoring import bootstrap_ci, bootstrap_ci_by_group, cer, score_clip, wer, wer_basic


def test_whisper_basic_normalizer_splits_words_at_vowel_signs_and_drops_bracketed_text():
    # BasicTextNormalizer turns combining marks into spaces: "ସେ କହିଲା" becomes "ସ କହ ଲ", three "words", and a missing
    # vowel sign is no longer an error. Our normaliser keeps the marks: one substitution in two words.
    s = score_clip("ସେ କହିଲା ।", "ସ କହିଲା")
    assert (s.ref_words, s.word_errors) == (2, 1)
    assert (s.basic_ref_words, s.basic_word_errors) == (3, 0)
    assert wer_basic([s]) == 0.0
    # It also removes text between <...> or [...], so a <|notimestamps|> left in a hypothesis costs nothing there.
    s = score_clip("କ ଖ", "<|notimestamps|>କ ଖ")
    assert (s.word_errors, s.basic_word_errors) == (1, 0)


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


def test_speaker_bootstrap_resamples_whole_speakers():
    scores = [score_clip("କ ଖ ଗ", "କ ଖ ଗ")] * 5 + [score_clip("କ ଖ ଗ", "କ ଘ ଗ")] * 5
    # every clip its own speaker: the same draws as the clip bootstrap
    assert bootstrap_ci_by_group(scores, [""] * 10, wer, 200, seed=1) == bootstrap_ci(scores, wer, 200, seed=1)
    # one speaker: every resample holds all clips, so the interval is the estimate itself
    lo, hi = bootstrap_ci_by_group(scores, ["a"] * 10, wer, 200, seed=1)
    assert lo == hi == pytest.approx(wer(scores))
    # two speakers, one right and one wrong: resamples hold 0, 1 or 2 copies of the wrong one
    lo, hi = bootstrap_ci_by_group(scores, ["a"] * 5 + ["b"] * 5, wer, 200, seed=1)
    assert (lo, hi) == (pytest.approx(0.0), pytest.approx(1 / 3))
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(scores, ["a"], wer)
