"""Word and character error rates over normalised text, with per-clip counts for later analysis.

WER = (substitutions + deletions + insertions) / reference words, summed over all clips.
CER is the same over Unicode code points of the normalised text, spaces included.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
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

    @property
    def word_errors(self) -> int:
        return self.word_sub + self.word_del + self.word_ins


def score_clip(reference: str, hypothesis: str) -> ClipScore:
    """Normalise both texts and count word and character edits."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        raise ValueError(f"reference is empty after normalisation: {reference!r}")
    ref_words, hyp_words = ref.split(), hyp.split()
    counts = {"replace": 0, "delete": 0, "insert": 0}
    for tag, _src, _dest in Levenshtein.editops(ref_words, hyp_words):
        counts[tag] += 1
    return ClipScore(
        ref=ref,
        hyp=hyp,
        ref_words=len(ref_words),
        word_sub=counts["replace"],
        word_del=counts["delete"],
        word_ins=counts["insert"],
        ref_chars=len(ref),
        char_errors=Levenshtein.distance(ref, hyp),
    )


def wer(scores: Iterable[ClipScore]) -> float:
    scores = list(scores)
    return sum(s.word_errors for s in scores) / sum(s.ref_words for s in scores)


def cer(scores: Iterable[ClipScore]) -> float:
    scores = list(scores)
    return sum(s.char_errors for s in scores) / sum(s.ref_chars for s in scores)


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
