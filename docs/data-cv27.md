# Common Voice 27.0 Odia: what the archive holds

Archive: `1789492565304-cv-corpus-27.0-2026-09-11-or.tar.gz` (833 MB) in the project folder. Extracted on 8 Dec 2026 to
`data/cv-corpus-27.0-2026-09-11/or/`: 24,248 MP3 clips (871 MB), the TSV files and a README.

Where the numbers come from: tables and counts marked (S) are printed by
`bash scripts/cv_stats.sh data/cv-corpus-27.0-2026-09-11/or`; the key ones were also recomputed another way (cut, sort,
uniq) and by an independent review. The rest come from one-off grep and cut commands run on 8 Dec.

## Totals

- 24,248 clips, 37.31 h (S), 166 speakers (S). Text corpus: 6,201 validated sentences (`validated_sentences.tsv`).
- Validated: 4,093 clips, 5.55 h, 118 speakers (S). The dataset README says 6.29 h validated: that figure is clip
  count times the mean length of all clips (5.54 s). Validated clips are shorter (mean 4.9 s), so the measured total
  is 5.55 h.
- Invalidated: 441 clips, 0.69 h (S).
- Other (not reviewed yet): 19,714 clips, 31.08 h, 101 speakers (S). 18,387 of them have no votes at all.
- **22 clips in other.tsv have lost their text** (S): their sentence reads only `?` and `|` (9 sentences, 6 speakers),
  and `validated_sentences.tsv` has the same `?` text, so it cannot be recovered. No other file has such clips.
  `odia_asr.cv.with_odia_text` and `cv_stats.awk` leave them out.
- Compared with version 25.0 (24,238 clips, 37.29 h, 164 speakers), 27.0 adds only 10 clips and 2 speakers. Its official
  train split has the same size as 25.0's (2,151 clips).

## Official splits (S)

| Split | Clips | Hours | Speakers | Sentences | Clip length (min / mean / max s) |
|---|---|---|---|---|---|
| train | 2,151 | 3.01 | **1** | 2,151 | 1.9 / 5.0 / 9.4 |
| dev | 640 | 0.94 | **1** | 640 | 1.9 / 5.3 / 10.2 |
| test | 479 | 0.72 | 58 | 479 | 1.8 / 5.4 / 10.5 |

- No speaker (`client_id`) and no sentence (`sentence_id`) is shared between train, dev and test. Every split clip is in
  `validated.tsv`, and every clip has an audio file and a duration.
- **The official train split is one speaker and dev is one other speaker.** A model trained on train alone learns one
  voice, and early stopping on dev would track one other voice. Test has 58 speakers; the largest has 76 clips.

## Training data available if only the official test split is held out (S)

Keeping test clips, test speakers, recordings of test sentences and clips without text out of training:

| Bucket | Clips | Hours | Speakers |
|---|---|---|---|
| validated (includes train and dev) | 2,988 | 4.22 | 2 |
| other (not reviewed) | 4,939 | 7.44 | 23 |
| together | 7,927 | 11.66 | 23 |

- Two speakers (the train and the dev speaker) hold 6,437 of the 7,927 clips (81%). The next speakers have 628, 235,
  197, 146, 83 and 50 clips.
- The other 58 validated speakers outside test recorded only sentences that are in test, so none of their validated
  clips can be used without leaking test text.
- `scripts/make_train_set.py` also counts a clip as a recording of a test sentence when its text, after normalisation,
  equals the text of a test sentence that has another sentence ID. That leaves out 12 more clips, so its pool has 7,915.
- So Common Voice 27.0 gives at most about 11.7 h for training, 7.4 h of it unreviewed, and 9.1 h of it (78%) from two
  voices. The README's training set adds the SPRING-INX Odia train split (see "Build the training set").

## Text

- Clip text has no Latin letters and no zero-width (non-)joiners in any file (S).
- Odia digits appear only in invalidated.tsv: 223 clips (S), which record all 58 digit sentences of the corpus. Train,
  dev, test, validated and other have no digits.
- The corpus has 193 sentences with zero-width (non-)joiners. They are recorded (719 clips), but the clip TSVs give
  their text with the joiners removed.
- Punctuation in clip text: danda `।`, comma, `?`, `!`, `"`, `'`, `-`, `;`, `:`, `.` (S: 1 train clip, 9 other clips),
  curly quotes, en and em dashes, `|` used as a danda.
- The degree sign `°` (S): in invalidated clips it follows digits in coordinates; elsewhere (1 dev clip, 2 other
  clips) it is a typo for the anusvara in `ଅଧିକା°ଶ` (meant: ଅଧିକାଂଶ). The scorer turns `°` into a space. Training labels
  keep it as transcribed (`scripts/colab_train.py` changes only Unicode NFC and whitespace); of these clips, only the
  dev clip is in the training set.
- Nukta letters appear only as ଡ଼ and ଢ଼, nearly always as letter + nukta (U+0B21 or U+0B22, then U+0B3C); 15 are the
  precomposed U+0B5C or U+0B5D. Unicode NFC turns both forms into letter + nukta.
- Common Voice has no Odia-English mixed speech: a mixed test set has to come from another dataset.

## Clips that published Odia models have seen

Checked 8 Dec by matching clip names (the clip-name lists are in `docs/lists/`, taken from the file listings of
AI4Bharat's open Vistaar archives):

- Vistaar's copy of the Common Voice 11.0 Odia test split holds 203 clips (`cv11-or-test-clips-vistaar.txt`; Mozilla's
  statistics give 220 for that split). 198 of them are in the 27.0 test split; the other 5 are in `validated.tsv` only.
- The Vistaar Common Voice Odia benchmark is 113 of those clips (`vistaar-cv-or-benchmark-clips.txt`): 111 are in the
  27.0 test split, 2 in `validated.tsv` only. IndicWhisper's published 35.2% WER is on these clips with Vistaar's own
  text: punctuation removed and hyphenated words joined.
- auro/whisper-cli-small-or chose its checkpoint on the 11.0 test split, so its score on the 27.0 test split may be
  optimistic. In the README's results (see "Published numbers") its WER is about the same on the 198 listed clips
  (59.3%) as on the other 281 (60.0%), but 17 of the split's 220 clips are not in the list, and some of the 281 may be
  among them. It trained on the 11.0 train and dev splits, which may also have clips in the 27.0 test split; without an
  11.0 copy this cannot be checked.

## Reading the files

- TSV files are tab-separated with a header row and LF line endings (checked by counting CR bytes).
- Sentences can start with a double quote. Split lines on tabs (as `src/odia_asr/cv.py` does) or use
  `quoting=csv.QUOTE_NONE`; default CSV quoting would merge fields. (`validated_sentences.tsv` does CSV-quote 579
  sentences; the clip TSVs do not.)
- `clip_durations.tsv` has `clip` and `duration[ms]`.

## Terms

CC0. The Mozilla Data Collective terms forbid trying to determine the identity of speakers and forbid re-hosting or
re-sharing the dataset. Use the hashed `client_id` only to keep splits apart and to group errors. Never commit or upload
audio, TSV files or transcript dumps to a public place.
