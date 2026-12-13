# Odia speech recognition: error analysis (stage 4)

13 December 2026. Stage 4 of 5 is complete with this report; it is newer than the review handoff's notes on stage 4. Input: `analysis-pack.zip` (5 models, 3 test sets, one row per clip, error counts from the project's scorer). The word error rates recomputed here from those counts match the project's reported scores for all 15 model and test-set pairs.

Models: run C (final; IndicWhisper fine-tuned on conversations plus 30 h of read speech), run B (the same without the read speech), run A (Whisper-small fine-tuned), IndicWhisper (public, as published). WER is the share of words wrong; lower is better.

## 1. Headline

1. **Run C is the best all-round model.** It is far better than IndicWhisper on conversations and on Common Voice, and equal to it on read speech.
2. **The read speech fixed the forgetting.** Against run B, Kathbath improves by 7.5 points, and nothing else changes by a measurable amount.
3. **Phone audio and short clips are where run C still fails.** English words are not the main problem.

![Word error rate by model and test set](wer-by-model.png)

Word error rate of four models on three test sets, with 95% intervals from 10,000 bootstrap resamples (speakers on Common Voice, 58, and Kathbath, 16; clips on SPRING-INX, 2,476, which has no speaker IDs, so its intervals are too narrow). The public Whisper-small model auro (59.7%, 80.1%, 98.0%) is not drawn.

The plotted values are in `wer-by-model.csv`.

## 2. Which gaps are real

Each comparison resamples the same speakers or clips for both models (a paired bootstrap, 10,000 resamples). "Real" means the 95% interval of the difference excludes zero.

| Test set | Comparison | Difference (points) | 95% interval | Verdict | Resampled |
|---|---|---|---|---|---|
| Common Voice | Run C minus Run B | -0.7 | -1.7 to +0.5 | tie | 58 speakers |
| Common Voice | Run C minus IndicWhisper | -10.4 | -12.1 to -8.6 | real | 58 speakers |
| Common Voice | Run B minus IndicWhisper | -9.7 | -11.5 to -8.0 | real | 58 speakers |
| Common Voice | Run A minus IndicWhisper | -3.0 | -5.6 to -0.0 | borderline | 58 speakers |
| Kathbath | Run C minus Run B | -7.5 | -8.3 to -5.9 | real | 16 speakers |
| Kathbath | Run C minus IndicWhisper | -0.6 | -1.0 to +0.0 | tie (borderline) | 16 speakers |
| Kathbath | Run B minus IndicWhisper | 6.9 | +5.4 to +7.7 | real | 16 speakers |
| Kathbath | Run A minus IndicWhisper | 23.4 | +19.6 to +25.7 | real | 16 speakers |
| SPRING-INX | Run C minus Run B | 0.7 | -0.2 to +1.6 | tie | 2476 clips |
| SPRING-INX | Run C minus IndicWhisper | -33.9 | -35.1 to -32.7 | real | 2476 clips |
| SPRING-INX | Run B minus IndicWhisper | -34.6 | -35.7 to -33.4 | real | 2476 clips |
| SPRING-INX | Run A minus IndicWhisper | -29.4 | -30.6 to -28.3 | real | 2476 clips |

All comparisons are in `paired-comparisons.csv`.

- Run C against run B: only the Kathbath gain is real. Common Voice and SPRING-INX are ties.
- Run C against IndicWhisper on Kathbath: 0.6 points lower, with an interval that ends at zero. Call it a tie.
- Run A against IndicWhisper on Common Voice is borderline, so "a little ahead" is the most that can be said.

![Forgetting in run B and its fix in run C](forgetting-and-fix.png)

Test word error rate of run B at its five kept training snapshots, starting from IndicWhisper as published (epoch 0), and of run C's chosen checkpoint (epoch 2.5). Run C's training data adds 30 h of Kathbath read speech to run B's; everything else in the recipe is the same. Bars are 95% intervals.

## 3. Kathbath (read speech)

| Model | All clips pooled | Average over speakers | Best speaker | Worst speaker | Without the largest speaker | Clips with digits | Clips without digits |
|---|---|---|---|---|---|---|---|
| Run C | 24.0 | 22.9 | 17.7 | 32.7 | 22.4 | 36.2 | 20.9 |
| Run B | 31.4 | 29.5 | 24.5 | 37.8 | 29.1 | 43.3 | 28.5 |
| IndicWhisper | 24.6 | 23.3 | 18.0 | 30.9 | 22.8 | 36.4 | 21.6 |

- One of the 16 speakers has 691 of the 1,862 clips and 37% of the words. Averaged over speakers, run C scores 22.9% and IndicWhisper 23.3%: the tie holds either way.
- On the 356 clips whose reference has digits, run C and IndicWhisper score about 36%, against about 21% on the other clips. The references write digits and the models write number words, so part of the Kathbath error is a spelling convention, not a hearing error.

## 4. SPRING-INX (conversations): where the errors are

| Group | Clips | Hours | Run C | Run B | Run A | IndicWhisper |
|---|---|---|---|---|---|---|
| all | 2476 | 4.38 | 40.5 | 39.9 | 45.0 | 74.4 |
| narrowband | 1261 | 2.1 | 44.2 | 42.9 | 48.2 | 77.0 |
| wideband | 1215 | 2.28 | 37.1 | 37.1 | 42.0 | 72.0 |
| Latin words in reference | 1387 | 2.9 | 39.0 | 38.1 | 43.5 | 75.2 |
| Odia only | 1089 | 1.48 | 43.8 | 43.8 | 48.4 | 72.8 |
| narrowband, Odia only | 581 | 0.7 | 49.2 | 49.1 | 54.3 | 78.7 |
| wideband, Odia only | 508 | 0.78 | 38.7 | 38.7 | 42.7 | 67.1 |
| narrowband, Latin | 680 | 1.4 | 41.9 | 39.9 | 45.4 | 76.3 |
| wideband, Latin | 707 | 1.49 | 36.4 | 36.4 | 41.7 | 74.2 |

The rows are in `spring-inx-groups.csv`.

- **Phone audio.** Run C scores 44.2% on narrowband (phone) clips and 37.1% on wideband clips. Among Odia-only clips the gap is 10.4 points (95% interval 6.7 to 14.3); among clips with English words it is 5.5 points (2.9 to 8.3).
- **Short clips.** Run C scores 51.9% on clips up to 3 s, 44.7% on 3–6 s, 39.7% on 6–10 s and 36.1% on longer ones.
- **English words.** Clips with English words in the reference score better (39.0%) than Odia-only clips (43.8%). The Odia-only clips are shorter on average (about 4.9 s against 7.5 s), which explains at least part of that.
- **The one cost of run C.** On phone clips with English words run C is 2.0 points worse than run B (0.3 to 4.1). On all other SPRING-INX clips the two are equal (0.0; −0.9 to 0.9). This is one of several subgroup tests, so treat it as a hint.

![SPRING-INX word error rate by audio type, content and clip length](spring-inx-breakdown.png)

Word error rate on SPRING-INX test clips, grouped by audio band and by whether the reference has English (Latin-script) words (left), and by clip length (right). Runs B and C coincide in three of the four groups on the left. No intervals are drawn.

## 5. Kinds of error

Errors per 100 reference words.

| Test set | Model | Wrong word | Missed word | Extra word | Clips fully correct (%) | Clips with more errors than words (%) |
|---|---|---|---|---|---|---|
| Common Voice | Run C | 18.7 | 3.5 | 3.1 | 31.5 | 0.4 |
| Common Voice | Run B | 19.4 | 3.4 | 3.1 | 31.3 | 0.6 |
| Common Voice | IndicWhisper | 26.5 | 3.6 | 5.4 | 16.9 | 1.0 |
| Kathbath | Run C | 19.0 | 2.2 | 2.8 | 13.4 | 0.2 |
| Kathbath | Run B | 25.1 | 3.1 | 3.2 | 7.4 | 0.3 |
| Kathbath | IndicWhisper | 19.5 | 2.0 | 3.1 | 12.6 | 0.1 |
| SPRING-INX | Run C | 26.0 | 5.9 | 8.6 | 6.1 | 4.0 |
| SPRING-INX | Run B | 25.8 | 6.2 | 7.8 | 6.3 | 3.8 |
| SPRING-INX | IndicWhisper | 54.0 | 14.6 | 5.9 | 0.1 | 7.6 |

- Wrong words dominate everywhere: about two thirds of run C's errors on conversations and more on read speech.
- On conversations run C adds more words (8.6 per 100) than it misses (5.9). IndicWhisper does the opposite (5.9 added, 14.6 missed).
- Runaway outputs are a small problem: 18 SPRING-INX clips with 10 or more added words hold 11% of run C's added words and 3% of its errors.
- No model in this table wrote an empty output.

## 6. Limits

1. SPRING-INX has no speaker IDs, so its intervals resample clips and are too narrow.
2. Kathbath has 16 speakers and one dominates; Common Voice has 58.
3. Phone audio may differ from wideband audio in speakers and topics too, so the phone gap is not proven to be caused by the audio band alone.
4. Subgroup comparisons were not corrected for the number of tests.
5. Not done: a script-insensitive score for English words (it needs a transliteration table), an analysis of Whisper's token limit (the pack has no token counts) and word-level error patterns.
6. The pack holds Common Voice transcripts and must stay private. This report holds only totals.

## 7. What it means

- **For the write-up:** the claims that hold are "far better than the public model on conversations and Common Voice", "equal on read speech" and "30 hours of read speech undo the forgetting at no measurable overall cost".
- **For a further run:** the largest measured gap is phone audio (5 to 10 points), then short clips. Training data that sounds like phone calls would aim at that gap; more English-mixed data would not.
