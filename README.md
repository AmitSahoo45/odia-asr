# Odia speech recognition with Whisper

The goal is to fine-tune OpenAI's Whisper to transcribe spoken Odia, including Odia mixed with English.

This repo holds the code to build Odia test sets from Common Voice, Kathbath and SPRING-INX, and to run Whisper models
on those test sets with a Google Colab GPU. It scores the output with word error rate (WER) and character error rate
(CER).

## What's in the repo

| Path | What it holds |
|---|---|
| `src/odia_asr/` | Common Voice reading, text normalisation, WER and CER scoring |
| `scripts/` | dataset statistics, test sets, Colab inference, scoring |
| `configs/` | models and decoding settings for Colab runs |
| `tests/` | unit tests (the download code runs against a local web server), and a fake Colab CLI for testing the Colab job script |
| `docs/` | notes on the Common Voice data and on text normalisation, and lists of the Common Voice test clips that published Odia models were scored on |
| `data/` | datasets and subsets (not in git) |
| `results/` | predictions and scores, one folder per run (not in git) |

## Requirements

- Linux, or Windows Subsystem for Linux (WSL). Google's Colab CLI does not support Windows.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.11 for this project.
- For GPU runs: the Colab CLI (`google-colab-cli` 0.8.1) and a Colab account with more than 50 compute units. By
  default, the job script will not start a job that could take your balance below 50 units.

## Setup

From the repo root:

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/odia-asr
uv sync
uv run pytest
```

The Colab job script uses the environment in `~/.venvs/odia-asr`, so set the same path whenever you run uv yourself.
On WSL, this also keeps the environment on the Linux disk when the repo is on a Windows drive.

Install the Colab CLI and sign in:

```bash
uv tool install --python 3.12 google-colab-cli==0.8.1 --with keyrings.alt
colab usage
```

The first `colab usage` prints a sign-in link. WSL has no system keyring, so there the CLI asks you to sign in again on
every command. To keep the sign-in, store it in a plain-text file in your home folder:

```bash
mkdir -p ~/.config/python_keyring
printf '[backend]\ndefault-keyring=keyrings.alt.file.PlaintextKeyring\n' > ~/.config/python_keyring/keyringrc.cfg
```

## Get the data

### Common Voice

Download [Common Voice Scripted Speech 27.0 - Odia](https://mozilladatacollective.com/datasets/cmu5vy69c00benq0770uh6trx)
from the Mozilla Data Collective and extract it into `data/`. Then check it:

```bash
bash scripts/cv_stats.sh data/cv-corpus-27.0-2026-09-11/or
```

This prints the number of clips, hours, speakers and sentences. It also prints how many speakers and sentences the
official train, dev and test splits share (none in 27.0). [docs/data-cv27.md](docs/data-cv27.md) explains the numbers.

The official train and dev splits each have only one speaker, so a model trained on the train split alone learns one
voice. There is also no speech that mixes Odia and English: a test set of mixed speech has to come from another
dataset.

### Kathbath and SPRING-INX

The audio of these two test sets never goes through your upload: the Colab machine downloads it from the publisher
during the job. First build each test set on your computer:

```bash
uv run python scripts/make_fetch_subset.py kathbath --name kathbath-odia-test
uv run python scripts/make_fetch_subset.py spring --name spring-inx-odia-test
```

Each command writes two files to `data/subsets/<name>/`. `manifest.csv` holds the reference text for scoring.
`upload.tar` is the file the job uploads to Colab. Here it holds no audio, only the clip names, where to fetch them,
and each file's size and checksum. The Colab machine stops the job if a file it fetches doesn't match. For SPRING-INX
the sizes and checksums are pinned in `scripts/make_fetch_subset.py`; for Kathbath the command reads them from the zip
when you run it. For Common Voice, `scripts/make_subset.py` writes the same two files, with the audio inside
`upload.tar` (see [Run models on Colab](#run-models-on-colab)).

- Kathbath: the Odia test-unknown split from AI4Bharat, so called because its 16 speakers are not in Kathbath's
  training split. It has 1,862 clips (3.1 h) of read news text. The clips come from the `kathbath.zip` of AI4Bharat's
  [Vistaar](https://github.com/AI4Bharat/vistaar) benchmark, and the scripts read only the parts of the zip they need,
  with HTTP range requests.
- SPRING-INX Odia R1, from SPRING Lab, IIT Madras: the test split of the lab's Hugging Face copy, pinned to one
  revision. It has 2,476 clips (4.4 h) of mock conversations and monologues, and more than half of them mix Odia with
  English. The transcripts sit in the same parquet files as the audio, so the command first downloads the two test
  parquet files (487 MB, audio included) into `data/spring-inx-odia-r1/`.

## Run models on Colab

Pick a subset of clips and pack it for upload:

```bash
uv run python scripts/make_subset.py --cv-dir data/cv-corpus-27.0-2026-09-11/or \
    --split test --n 50 --name cv27-test-50
```

The same arguments always pick the same clips. The script writes two files to `data/subsets/cv27-test-50/`:
`manifest.csv` holds the reference text for scoring, and `upload.tar` holds the audio. The baseline results below use
the whole test split: `--n 479 --name cv27-test`.

Then run the models that a config lists:

```bash
bash scripts/colab_infer_job.sh cv27-test-50 configs/zero-shot-cv27-test-50.json T4 odia-eval1 30
```

The arguments, in order:

1. the subset
2. the config
3. the GPU: T4, L4 or A100 (default T4)
4. a name for the Colab machine (default `odia-job`)
5. how many minutes `scripts/colab_infer.py` may run (default 60). Starting the machine, uploading and downloading
   take extra time.

You can leave off the last three, but only from the end: to set the minutes, also give the GPU and the name.

The script starts the machine, uploads `upload.tar` in 16 MiB parts with a checksum and runs `scripts/colab_infer.py`,
which for Kathbath and SPRING-INX first downloads the clips. The job script then downloads the results into
`results/<run>/`, where `<run>` comes from the config's `out_dir`, and stops the machine. It also stops it when a step
fails or you press Ctrl+C. If the script itself gets killed, `colab_infer.py`
ends its run 2 minutes after the time limit, and Colab shuts the idle machine down later. The exit codes are listed at
the top of the script.

Before it starts the machine, the script checks your balance. The balance has to cover 50 units plus the GPU's cost
for the time limit, 30 more minutes and 1 minute per upload part. For the example above (a 30-minute T4 job with one
part), that comes to 51.22 units. To use a floor other than 50, set `ODIA_MIN_BALANCE`.

The config names each model and its decoding settings: see
[configs/zero-shot-cv27-test-50.json](configs/zero-shot-cv27-test-50.json). For a new run, copy that config and give
`out_dir` a new folder name under `/content/odia/out/`. The job script refuses any other `out_dir`, and it will not
overwrite the results of a finished run. Keep `upload_tar` as it is.

Whisper has no Odia language token, so stock Whisper writes Odia speech in the script of another language. None of its
words match the Odia text, and its WER comes out at 100% or more. That is expected. The notes at the top of
[scripts/colab_infer.py](scripts/colab_infer.py) explain which decoding settings to pass to stock Whisper and which to
pass to fine-tuned checkpoints.

## Score

```bash
uv run python scripts/score.py --manifest data/subsets/cv27-test-50/manifest.csv \
    --predictions results/zero-shot-cv27-test-50/predictions.csv \
    --out results/zero-shot-cv27-test-50 \
    --expect-models whisper-small-zero-shot,auro-whisper-cli-small-or
```

This prints the WER and CER of each model, with a 95% bootstrap interval that resamples clips, not speakers. Clips from
the same speaker are not independent, so the real uncertainty can be wider than the interval shows. The script writes
`scores.csv` and `summary.md` to the `--out` folder. It stops with an error if a model has a missing, extra or
duplicate prediction.

Every reference and prediction goes through the same normalisation first: see
[docs/normalization.md](docs/normalization.md). It keeps Odia vowel signs and the other combining marks. Whisper's
`BasicTextNormalizer` turns those marks into spaces and splits Odia words apart, so error rates measured with it are not
comparable with ours. The Whisper fine-tuning scripts apply it when run with `--do_normalize_eval`, and some published
Odia numbers come from those scripts. So `scripts/score.py` also reports a second WER, after `BasicTextNormalizer`, only
for comparing with such numbers. Before you compare with a published number, check which normaliser the authors used
and which clips they scored.

## Baseline results

Three existing models on the three test sets. Every model decodes greedily (one beam), 32 clips at a time, on a Colab
T4 with transformers 5.24.1; each run's `run_info.json` records the Python, torch and transformers versions. The configs
are [configs/baselines-cv27-test.json](configs/baselines-cv27-test.json),
[configs/baselines-kathbath-odia-test.json](configs/baselines-kathbath-odia-test.json) and
[configs/baselines-spring-inx-odia-test.json](configs/baselines-spring-inx-odia-test.json). They pin every model:
Hub revisions for what comes from the Hugging Face Hub, and the zip's size and each file's CRC-32 for IndicWhisper
Odia. To run and score one, here Kathbath:

```bash
bash scripts/colab_infer_job.sh kathbath-odia-test configs/baselines-kathbath-odia-test.json T4 odia-base-kb 120
uv run python scripts/score.py --manifest data/subsets/kathbath-odia-test/manifest.csv \
    --predictions results/baselines-kathbath-odia-test/predictions.csv \
    --out results/baselines-kathbath-odia-test
```

`summary.md` names the models by their labels in the config: `indicwhisper-odia`, `auro-whisper-cli-small-or` and
`whisper-small-zero-shot`.

The models:

- [openai/whisper-small](https://huggingface.co/openai/whisper-small), not fine-tuned. Whisper has no Odia, so it
  detects another language, most often Bengali, Nepali or Hindi, and writes in a non-Odia script, mostly Devanagari.
- [auro/whisper-cli-small-or](https://huggingface.co/auro/whisper-cli-small-or): Whisper-small fine-tuned on the
  Common Voice 11.0 Odia train and dev splits.
- IndicWhisper Odia, from AI4Bharat's Vistaar project: Whisper-medium fine-tuned on about 819 hours of Odia. AI4Bharat
  publishes it as a zip file, not on the Hugging Face Hub, so the Colab machine takes the three files it needs from
  `odia_models.zip`; the tokenizer and feature extractor come from openai/whisper-medium. Its shipped generation config
  sets no language token, and transformers then detects a language and inserts its token. This repo's configs force
  the prompt `<|startoftranscript|><|transcribe|><|notimestamps|>` instead.

| Test set | Model | WER % (95% interval) | CER % (95% interval) | WER % after Whisper's `BasicTextNormalizer` |
|---|---|---|---|---|
| Common Voice 27.0 test | IndicWhisper Odia | 35.6 (33.4-37.8) | 8.0 (7.3-8.8) | 13.2 |
| Common Voice 27.0 test | auro/whisper-cli-small-or | 59.8 (57.2-62.4) | 15.6 (14.6-16.7) | 26.4 |
| Common Voice 27.0 test | openai/whisper-small, not fine-tuned | 174.2 (153.6-199.2) | 186.5 (171.0-203.3) | 184.1 |
| Kathbath test-unknown | IndicWhisper Odia | 24.6 (23.8-25.4) | 6.9 (6.6-7.3) | 10.3 |
| Kathbath test-unknown | auro/whisper-cli-small-or | 80.2 (79.3-81.0) | 27.9 (27.4-28.5) | 43.4 |
| Kathbath test-unknown | openai/whisper-small, not fine-tuned | 186.9 (176.9-196.7) | 179.6 (174.1-184.8) | 190.1 |
| SPRING-INX test | IndicWhisper Odia | 74.5 (73.4-75.5) | 46.9 (45.9-48.0) | 60.7 |
| SPRING-INX test | auro/whisper-cli-small-or | 97.8 (97.2-98.4) | 73.6 (72.3-75.0) | 84.1 |
| SPRING-INX test | openai/whisper-small, not fine-tuned | 216.4 (205.4-227.8) | 192.6 (185.4-199.9) | 217.6 |

WER and CER use this repo's normaliser and are the main numbers. The intervals are the bootstrap intervals described
under [Score](#score): they resample clips, not speakers. The last column is only for comparing with published numbers
that were measured after `BasicTextNormalizer`. The three runs took 114 minutes of T4 time and about 2.4 Colab compute
units.

### Published numbers

The model card of auro/whisper-cli-small-or reports 27.0% WER on the Common Voice 11.0 test split. That number was
measured after `BasicTextNormalizer` (its `run.sh` passes `--do_normalize_eval`), so it is not comparable with our
59.8%. [docs/lists/](docs/lists/) holds the 203 clips of Vistaar's copy of that split (Mozilla counts 220), and 198 of
them are in the 27.0 test split. On those 198 clips we measure 26.2% after `BasicTextNormalizer`, close to the model
card, and 59.3% with our normaliser. The model's checkpoint was picked on the 11.0 test split, yet its WER on the other
281 clips (60.2%) is about the same. Up to 17 of those 281 may be 11.0 test clips missing from the list, and the
model's training clips may be in the 27.0 test split too. Neither can be checked without a copy of Common Voice 11.0.

The Vistaar paper ([arXiv:2305.15386](https://arxiv.org/abs/2305.15386), Table 4) reports 24.7% WER for IndicWhisper
Odia on the same Kathbath clips. We measure 24.6%. The paper also reports 35.2% on its Common Voice benchmark, 113
clips of the 11.0 test split. 111 of them are in the 27.0 test split, and on those we measure 32.7%. Vistaar's
[evaluation script](https://github.com/AI4Bharat/vistaar/blob/master/evaluation.py) prepares the text a little
differently from ours. For example, it deletes hyphens, which joins hyphenated words, while our normaliser splits them.

IndicWhisper Odia's training data includes Kathbath's training split (99 h, other speakers, recorded the same way) and
2 h of Common Voice. So it has seen recordings like those in two of the three test sets, and some of its Common Voice
training clips may be in the 27.0 test split. None of the three models was trained on SPRING-INX.

### Why SPRING-INX is hard

SPRING-INX holds mock conversations and monologues, and in 56% of its test clips the transcribers wrote English words
in Latin script. Those words make up 11% of all reference words. The two fine-tuned models nearly always write them in
Odia script, so each one counts as an error. That explains only part of the gap to the other two test sets: on the
1,089 clips with no Latin-script word, IndicWhisper Odia still has 72.5% WER and 40.7% CER. auro/whisper-cli-small-or
returns no words at all for 644 of the 2,476 clips (26%), so every reference word of those clips counts as a deletion.

## Tests

`uv run pytest` runs the unit tests. `bash tests/fake_colab/run_all.sh` tests the Colab job script against a fake
Colab CLI. It covers 38 cases, such as a refused GPU, a lost connection, a failed download and a stop command that
fails. It takes about 6 minutes and needs no GPU or Colab account.

## Data terms

Common Voice is released under CC0, but its terms forbid re-hosting or re-sharing the data and trying to identify
speakers. So this repo holds no audio, transcripts or speaker data, and `.gitignore` keeps `data/` and `results/` out
of git. Do not upload Common Voice audio, transcripts or speaker IDs anywhere public, including Hugging Face. That
includes `manifest.csv` and `scores.csv`, which hold each clip's reference text and hashed speaker ID. It also
includes `predictions.csv`, which holds each model's transcript of each clip. To share your scores, use `summary.md`:
it holds only error rates and clip counts.

The scripts download Kathbath and SPRING-INX from their publishers, and this repo holds none of their audio or text
either. Check each dataset's license with its publisher before you reuse the data.
[Kathbath's Hugging Face card](https://huggingface.co/datasets/ai4bharat/Kathbath) gives CC0 in its text and CC BY 4.0
in its license tag, and the SPRING-INX copy on Hugging Face states no license. Credit the publisher either way.

## License

The code is MIT-licensed: see [LICENSE](LICENSE). That covers the code in this repo only; each dataset and model keeps
its own license and terms.
