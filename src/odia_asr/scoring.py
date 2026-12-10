"""Word and character error rates over normalised text, with per-clip counts for later analysis.

WER = (substitutions + deletions + insertions) / reference words, summed over all clips.
CER is the same over Unicode code points of the normalised text, spaces included.

wer_basic is a second WER, after transformers' Whisper BasicTextNormalizer instead of ours: the normaliser that the
Whisper fine-tuning scripts apply with --do_normalize_eval, and so the one behind published Odia numbers such as
auro/whisper-cli-small-or's. It turns Odia vowel signs and other combining marks into spaces, which splits words into
pieces, so it is only for comparing with numbers measured that way.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from rapidfuzz.distance import Levenshtein

from .normalize import normalize


@dataclass(frozen=True)
class ClipScore:
    ref: str  # normalised reference
    hyp: str  # normalised hypothesis
    ref_words: int
    word_sub: int
    word_del: int
    word_ins: int
    ref_chars: int
    char_errors: int
    basic_ref_words: int = 0  # reference words after Whisper's BasicTextNormalizer
    basic_word_errors: int = 0  # word edits after Whisper's BasicTextNormalizer

    @property
    def word_errors(self) -> int:
        return self.word_sub + self.word_del + self.word_ins


@lru_cache(maxsize=1)
def whisper_basic_normalizer():
    """transformers' Whisper BasicTextNormalizer with its defaults, as the Whisper fine-tuning scripts create it."""
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # no "PyTorch was not found" notice: it is not needed
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    return BasicTextNormalizer()


def score_clip(reference: str, hypothesis: str) -> ClipScore:
    """Normalise both texts and count word and character edits, and word edits after BasicTextNormalizer."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        raise ValueError(f"reference is empty after normalisation: {reference!r}")
    ref_words, hyp_words = ref.split(), hyp.split()
    counts = {"replace": 0, "delete": 0, "insert": 0}
    for tag, _src, _dest in Levenshtein.editops(ref_words, hyp_words):
        counts[tag] += 1
    basic = whisper_basic_normalizer()
    basic_ref, basic_hyp = basic(reference).split(), basic(hypothesis).split()
    return ClipScore(
        ref=ref,
        hyp=hyp,
        ref_words=len(ref_words),
        word_sub=counts["replace"],
        word_del=counts["delete"],
        word_ins=counts["insert"],
        ref_chars=len(ref),
        char_errors=Levenshtein.distance(ref, hyp),
        basic_ref_words=len(basic_ref),
        basic_word_errors=Levenshtein.distance(basic_ref, basic_hyp),
    )


def wer(scores: Iterable[ClipScore]) -> float:
    scores = list(scores)
    return sum(s.word_errors for s in scores) / sum(s.ref_words for s in scores)


def cer(scores: Iterable[ClipScore]) -> float:
    scores = list(scores)
    return sum(s.char_errors for s in scores) / sum(s.ref_chars for s in scores)


def wer_basic(scores: Iterable[ClipScore]) -> float:
    """WER after Whisper's BasicTextNormalizer: only for comparing with published numbers measured that way."""
    scores = list(scores)
    return sum(s.basic_word_errors for s in scores) / sum(s.basic_ref_words for s in scores)


def bootstrap_ci(
    scores: Sequence[ClipScore], metric=wer, n_resamples: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap over clips. Clips of one speaker are not independent, so treat this as a
    first look; the analysis step should also resample by speaker."""
    rng = random.Random(seed)
    k = len(scores)
    values = sorted(metric([scores[rng.randrange(k)] for _ in range(k)]) for _ in range(n_resamples))
    lo = values[int((1 - level) / 2 * n_resamples)]
    hi = values[min(n_resamples - 1, int((1 + level) / 2 * n_resamples))]
    return lo, hi


def bootstrap_ci_by_group(
    scores: Sequence[ClipScore], groups: Sequence[str], metric=wer, n_resamples: int = 1000, seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap over groups (speakers): each resample draws as many groups as there are, with
    replacement, and pools all clips of each group drawn. A clip whose group is "" is a group of its own."""
    if len(scores) != len(groups):
        raise ValueError("one group per clip")
    clusters: dict[str, list[ClipScore]] = {}
    for i, (s, g) in enumerate(zip(scores, groups)):
        clusters.setdefault(g if g else f"\0clip {i}", []).append(s)
    members = list(clusters.values())
    rng = random.Random(seed)
    k = len(members)
    values = sorted(
        metric([s for _ in range(k) for s in members[rng.randrange(k)]]) for _ in range(n_resamples)
    )
    lo = values[int((1 - level) / 2 * n_resamples)]
    hi = values[min(n_resamples - 1, int((1 + level) / 2 * n_resamples))]
    return lo, hi
