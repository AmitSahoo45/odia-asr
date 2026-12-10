# Text normalisation for scoring

Every reference and every hypothesis, for every model and test set, goes through `odia_asr.normalize.normalize` before
WER and CER are computed. Change the code and this page together.

## Rules, in order

1. Drop invisible format characters (Unicode category Cf): zero-width joiner and non-joiner, zero-width space,
   byte-order mark, soft hyphen, direction marks.
2. Unicode NFC. The precomposed nukta letters U+0B5C and U+0B5D become letter + nukta, the form Common Voice uses.
3. Odia digits ୦-୯ become ASCII digits 0-9. Numbers written as words stay words; numbers are not converted between
   digits and words.
4. Case-fold. Only Latin letters change, which matters for Odia-English mixed text.
5. Punctuation (Unicode P*), symbols (S*), separators (Z*) and control characters (Cc) become spaces: the danda `।` and
   double danda `॥`, a `|` used as a danda, quotes, apostrophes, hyphens and dashes. So `ଧୀରେ-ଧୀରେ` scores as two words.
6. Runs of spaces become one space; leading and trailing spaces go.

Odia vowel signs, virama, nukta, candrabindu, anusvara and visarga are combining marks (M*) and are kept. This matters:
Whisper's `BasicTextNormalizer` turns every combining mark into a space, which splits Odia words apart and changes WER.
Do not use it for Odia, and check which normaliser a published number used before comparing with it.
`scripts/score.py` reports a second WER after `BasicTextNormalizer` (transformers' code, with its defaults, as the
Whisper fine-tuning scripts call it with `--do_normalize_eval`), only for comparing with numbers measured that way.

## Metrics

- WER = (substitutions + deletions + insertions) / reference words, summed over all clips of a test set.
- CER = the same over Unicode code points of the normalised text, spaces included.
- A reference that is empty after normalisation is an error, not a skipped clip.
- `scripts/score.py` prints 95% bootstrap intervals that resample speakers (the manifest's `client_id`), each with all
  their clips, because clips of one speaker are not independent. A clip without a speaker ID counts as a speaker of
  its own, so a test set without speaker IDs resamples clips.

## Open: English words in mixed speech

Common Voice Odia has no Latin letters. For a mixed Odia-English test set, follow that test set's own convention for
English words (Latin script or Odia script) and write the rule here once the set is chosen.
