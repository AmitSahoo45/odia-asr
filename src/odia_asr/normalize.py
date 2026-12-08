"""Text normalisation applied to every reference and hypothesis before WER and CER.

All models are scored with this one function. The rules are written down in docs/normalization.md:
change both together.
"""

from __future__ import annotations

import unicodedata

# Odia digits U+0B66..U+0B6F become ASCII 0..9, so the two ways of writing a number compare equal.
_ODIA_DIGITS = {0x0B66 + i: str(i) for i in range(10)}


def normalize(text: str) -> str:
    """Return `text` normalised for scoring.

    1. Drop invisible format characters (Unicode category Cf): zero-width joiner and non-joiner,
       zero-width space, byte-order mark, soft hyphen, direction marks.
    2. Unicode NFC. This also turns the precomposed letters U+0B5C and U+0B5D into the letter plus
       nukta, the form Common Voice uses.
    3. Odia digits become ASCII digits. Numbers written as words are left alone.
    4. Case-fold. Only Latin letters change, which matters for Odia-English mixed text.
    5. Punctuation (P*), symbols (S*), separators (Z*) and control characters (Cc) become spaces:
       the danda and double danda, a pipe used as a danda, quotes, apostrophes, hyphens and dashes.
       Odia vowel signs, virama, nukta, candrabindu, anusvara and visarga are combining marks (M*)
       and are kept.
    6. Runs of spaces become one space; leading and trailing spaces go.
    """
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ODIA_DIGITS).casefold()
    text = unicodedata.normalize("NFC", text)  # case-folding can undo NFC for a few Latin letters
    text = "".join(" " if _is_separator(ch) else ch for ch in text)
    return " ".join(text.split())


def _is_separator(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in "PSZ" or category == "Cc"
