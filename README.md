# Odia speech recognition with Whisper

The goal is to fine-tune OpenAI's Whisper to transcribe spoken Odia, including Odia mixed with English.

This repo holds the code to build Odia test sets from Common Voice, Kathbath and SPRING-INX, to run Whisper models on
them with a Google Colab GPU, and to fine-tune Whisper-small on Common Voice and SPRING-INX. It scores the output with
word error rate (WER) and character error rate (CER).

## What's in the repo

| Path | What it holds |
|---|---|
| `src/odia_asr/` | Common Voice reading, text normalisation, WER and CER scoring |
| `scripts/` | dataset statistics, test sets, the training set, Colab inference and training, scoring |
| `configs/` | models, decoding and training settings for Colab runs |
| `tests/` | unit tests (the download code runs against a local web server), and a fake Colab CLI for testing the two Colab job scripts |
| `docs/` | notes on the Common Voice data and on text normalisation, and lists of the Common Voice test clips that published Odia models were scored on |
| `data/` | datasets and subsets (not in git) |
| `results/` | predictions, scores and trained weights, one folder per run (not in git) |

## Requirements

- Linux, or Windows Subsystem for Linux (WSL). Google's Colab CLI does not support Windows.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.11 for this project.
- For GPU runs: the Colab CLI (`google-colab-cli` 0.8.1) and a Colab account with more than 50 compute units. By
  default, the job scripts will not start a job that could take your balance below 50 units. A training run needs
  more: see [Fine-tune Whisper-small](#fine-tune-whisper-small).

## Setup

From the repo root:

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/odia-asr
uv sync
uv run pytest
```

The Colab job scripts use the environment in `~/.venvs/odia-asr`, so set the same path whenever you run uv yourself.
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
- SPRING-INX Odia R1, from SPRING Lab, IIT Madras: the test split of the Hugging Face copy
  [SPRINGLab/SPRING_INX_Odia_R1](https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Odia_R1), pinned to revision
  `0aee5fd`. The Hugging Face user `speechlab` uploaded the data and the card in that commit, on 16 November 2024.
  The split has 2,476 clips (4.4 h) of mock conversations and monologues, and more than half of them mix Odia with
  English. The transcripts sit in the same parquet files as the audio, so the command first downloads the two test
  parquet files (487 MB, audio included) into `data/spring-inx-odia-r1/`.

## Run models on Colab

Pick a subset of clips and pack it for upload:

```bash
uv run python scripts/make_subset.py --cv-dir data/cv-corpus-27.0-2026-09-11/or \
    --split test --n 50 --name cv27-test-50
```

The same arguments always pick the same clips. The script writes two files to `data/subsets/cv27-test-50/`:
`manifest.csv` holds the reference text for scoring, and `upload.tar` holds the audio. The [results](#results) below
use the whole test split: `--n 479 --name cv27-test`.

Then run the models that a config lists:

```bash
bash scripts/colab_infer_job.sh cv27-test-50 configs/zero-shot-cv27-test-50.json T4 odia-eval1 30
```

The arguments, in order:

1. the subset
2. the config
3. the GPU: T4, L4, G4 or A100 (default T4)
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
part), that comes to 51.42 units. To use a floor other than 50, set `ODIA_MIN_BALANCE`.

The config names each model and its decoding settings: see
[configs/zero-shot-cv27-test-50.json](configs/zero-shot-cv27-test-50.json). For a new run, copy that config and give
`out_dir` a new folder name under `/content/odia/out/`. The job script refuses any other `out_dir`, and it will not
overwrite the results of a finished run. Keep `upload_tar` as it is.

Whisper has no Odia language token, so stock Whisper writes Odia speech in the script of another language. It gets
almost no word right and none in Odia letters (see [How the numbers were made](#how-the-numbers-were-made)), and its
WER comes out at 100% or more. That is expected. The notes at the top of
[scripts/colab_infer.py](scripts/colab_infer.py) explain which decoding settings to pass to stock Whisper and which to
pass to fine-tuned checkpoints.

## Score

```bash
uv run python scripts/score.py --manifest data/subsets/cv27-test-50/manifest.csv \
    --predictions results/zero-shot-cv27-test-50/predictions.csv \
    --out results/zero-shot-cv27-test-50 \
    --expect-models whisper-small-zero-shot,auro-whisper-cli-small-or
```

This prints the WER and CER of each model, each with a 95% bootstrap interval. Clips from one speaker are not
independent, so when the manifest has speaker IDs, the interval resamples speakers, each with all their clips. Common
Voice manifests have them: the 27.0 test split has 58 speakers. Kathbath's file names carry the speaker number, which
`make_fetch_subset.py` puts in the manifest: the test-unknown split has 16 speakers, one of them with 691 of the 1,862
clips. The SPRING-INX copy has no speaker IDs, so its intervals resample clips and are likely too narrow. The script
writes `scores.csv` and `summary.md` to the `--out` folder. It stops with an error if a model has a missing, extra or
duplicate prediction.

`--predictions` takes several files, such as a fine-tuned model's predictions and those of the baselines it was
compared with. `--without-digits` adds a second table, with only the clips whose reference has no digit. Our
normaliser does not convert numbers between digits and words, so a model that writes a number as words gets it wrong
against a reference that has digits. 356 of the 1,862 Kathbath references have a digit.

Every reference and prediction goes through the same normalisation first: see
[docs/normalization.md](docs/normalization.md). It keeps Odia vowel signs and the other combining marks. Whisper's
`BasicTextNormalizer` turns those marks into spaces and splits Odia words apart, so error rates measured with it are not
comparable with ours. The Whisper fine-tuning scripts apply it when run with `--do_normalize_eval`, and some published
Odia numbers come from those scripts. So `scripts/score.py` also reports a second WER, after `BasicTextNormalizer`, only
for comparing with such numbers. Before you compare with a published number, check which normaliser the authors used
and which clips they scored.

## Fine-tune Whisper-small

`scripts/colab_train.py` fine-tunes [openai/whisper-small](https://huggingface.co/openai/whisper-small) on Common
Voice 27.0 Odia and the train split of SPRING-INX Odia R1, on one Colab GPU. When training ends, the same machine
transcribes the three test sets with the new model and then, if time is left, with two of the baselines, IndicWhisper
Odia and auro/whisper-cli-small-or, using the same code.

### Build the training set

The upload for a training run carries the three test sets too, so build them first if you have not, then fetch the
SPRING-INX transcripts:

```bash
uv run python scripts/make_subset.py --cv-dir data/cv-corpus-27.0-2026-09-11/or --split test --n 479 --name cv27-test
uv run python scripts/make_fetch_subset.py kathbath --name kathbath-odia-test
uv run python scripts/make_fetch_subset.py spring --name spring-inx-odia-test
uv run python scripts/spring_texts.py
```

`spring_texts.py` reads only the utterance ID and text columns of the train and validation parquet files, with HTTP
range requests: one 256 KB read for each of their 491 row groups, about 130 MB of the files' 9.5 GB. Most of those
bytes are the start of each row group's audio, which the script never decodes. It reads the test split from the copy
that `make_fetch_subset.py spring` saved. It writes `data/spring-inx-odia-r1/texts.csv`, stops if a split does not
have the number of rows the dataset card gives, and prints how many utterance IDs are in more than one split. Then
pack the training set:

```bash
uv run python scripts/make_train_set.py --cv-dir data/cv-corpus-27.0-2026-09-11/or --name train-a1
```

This writes `manifest.csv` and `upload.tar` to `data/subsets/train-a1/`. The tar holds the Common Voice audio and
transcripts, the list of SPRING-INX parquet files with their sizes and checksums (the Colab machine downloads those
itself), the three test sets, and the two code files the training script imports: `colab_infer.py` and the text
normaliser. It holds no Common Voice speaker IDs. The Kathbath clip names in it carry Kathbath's own speaker number
and gender letter, as all Kathbath file names do.

How the clips are chosen:

- Common Voice: the validated and other clips, minus every clip and speaker of the official test split, every
  recording of a test sentence (the same sentence ID, or the same text after normalisation) and every clip with no
  Odia letter. That leaves 7,915 clips; [docs/data-cv27.md](docs/data-cv27.md) counts 7,927 because it matches
  sentence IDs only. Speakers with fewer than 100 clips form the dev set (284 clips), so no dev speaker is heard in
  training. 150 of those clips go into `upload.tar` and the other 134 are not used. Training gets the remaining 7,631
  clips (11.1 h), and they come from only 6 speakers.
- SPRING-INX: the train split, 43,283 utterances, and 150 clips of the validation split for dev. No test utterance ID
  is in the train or validation split. The IDs share one prefix and differ only in a running number, and each split
  is one block of numbers: test 4 to 5,157, validation 5,161 to 17,462, train 17,462 to 114,890. If the numbers
  follow the order of the recordings, no conversation is split between test and train, but the dataset does not say
  how they were given. Whether test speakers also speak in the train split is unknown: the Hugging Face copy has no
  speaker IDs. SPRING Lab's own archive,
  [SPRING_INX_Odia_R1.tar.gz](https://asr.iitm.ac.in/SPRING_INX/data/SPRING_INX_Odia_R1.tar.gz) (9.55 GB in one gzip
  stream), has Kaldi-style metadata files. The only `utt2spk` file we reached, `dev/utt2spk` at the start of the
  stream, maps each utterance to itself. The train and test metadata sit behind about 9 GB of audio.
- Whisper's decoder has 448 positions. Its input is the 3 prompt tokens followed by the text; the end token is only a
  target, predicted at the last text position. So a label's text can have at most 445 tokens, and Odia costs about
  one token per byte of UTF-8. Longer labels are left out, never cut short: 785 SPRING-INX train utterances (2.9 h)
  and no Common Voice clip. 12 more SPRING-INX train utterances normalise to empty text, and 1 has an ID that is also
  in the validation split. These 13 are left out of training too.
- Test clips are never left out, even when a reference is longer than a model can write in one go. On SPRING-INX, 34
  references are over 445 text tokens (the limit of the new model and IndicWhisper Odia) and 35 are over 444 (the
  not-fine-tuned Whisper-small, whose prompt also has a language token). The prompt of auro/whisper-cli-small-or is
  `<|startoftranscript|>` alone, so it may write 447 tokens, but it spends the first on `<|notimestamps|>`: 33
  references are over its 446. A model that stops at its limit is likely to miss the end of such a reference. These
  counts are on the text as transcribed but put into Unicode NFC, as the training labels are; after our
  normalisation, 6 of the 34 fit in 445 tokens. No Common Voice or Kathbath reference is that long.

In all, training sees 50,116 clips (84.7 h).

### Run the training

Start with a short run on a T4. It trains Whisper-tiny for a few dozen steps and transcribes 3 clips of each test set:

```bash
uv run python scripts/make_train_set.py --cv-dir data/cv-corpus-27.0-2026-09-11/or --name train-trial \
    --cv-train-limit 400 --spring-train-files 1 --spring-valid-files 1
bash -l scripts/colab_train_job.sh train-trial configs/train-trial-t4.json T4 odia-trial 25
```

Then the full run:

```bash
bash -l scripts/colab_train_job.sh train-a1 configs/train-a1.json G4,A100,L4 odia-train
```

The arguments, in order:

1. the training set
2. the config
3. the GPU types to try, in order (T4, L4, G4 or A100), each at most twice
4. a name for the Colab machines
5. optional: a time limit in minutes, which can only shorten the default

The default time limit, counted from the moment Colab assigns the machine, is 6 hours on a G4 or an A100, 10 hours on
an L4 and 30 minutes on a T4. Three things keep a run inside it. The training script plans to finish 15 minutes
before the limit (5 minutes when the limit is 30 minutes or less, as on a T4) and trains for fewer steps if it must.
The job script on your computer stops the machine 90 seconds before the limit. And a watchdog process on the machine
releases it 30 seconds before the limit, even if your computer is asleep or offline.

Before it tries a GPU type, the job checks your balance. It must cover 50 units (set `ODIA_MIN_BALANCE` to change the
floor), plus the GPU's cost for its whole time limit and 1 minute per upload part, plus what the account's running
machines would use in that time at their current rate. The GPU's cost comes from a table in the job script: 1.4 units
an hour for a T4, 2.0 for an L4, 6.7 for an A100 and 10.0 for a G4. If the balance falls short, the job skips that
type. For `train-a1` (19 upload parts), with nothing else running, that comes to about 113 units for a G4, 92 for an
A100 and 71 for an L4. Colab can charge more than the table: in December 2026 an L4 cost 2.73 units an hour, so a
10-hour L4 run that keeps 50 units needs about 78.

Right after Colab assigns the machine, and again after the upload, the job checks the account's usage rate. If that
rate would take the balance below the floor before the limit, the job moves the limit earlier, and the training script
plans for the new limit. During training the limit stays where it is. The job checks the balance about every 3
minutes for the first 20 minutes after the training script starts and about every 10 to 12 minutes after that.
Copying a snapshot delays the next check, so in the full run the checks were up to 17 minutes apart. If the balance
has dropped below the floor, the job stops the machine at once without downloading the outputs. Only the last snapshot
copied to `snapshot/` is kept.

The settings are in [configs/train-a1.json](configs/train-a1.json). The ones it does not set come from `DEFAULTS` in
[scripts/colab_train.py](scripts/colab_train.py), whose notes at the top explain each step. In short:

- It fine-tunes all weights for 5 epochs with AdamW: peak learning rate 2e-5, linear warm-up over the first 10% of
  the steps, then linear decay to zero.
- The decoder prompt is `<|startoftranscript|><|transcribe|><|notimestamps|>`, with no language token, because
  Whisper has none for Odia. The configs give IndicWhisper Odia the same prompt.
- The batch size is the smallest of 16, 32 and 64 that trains at least 90% as fast as the fastest and whose peak
  memory, counting the optimizer's state, stays under 85% of the GPU's. If none qualifies, it takes the one that needs
  the least memory. A short test on the GPU decides. On a 24 GB L4, batch 32 runs out of memory and batch 16 comes to
  101% of the GPU's memory by this count, so none qualifies and the fallback picks batch 16.
- It uses bf16 on GPUs that support it (L4, A100, G4) and fp16 with loss scaling on a T4.
- Every half epoch it transcribes the 300 dev clips and keeps the weights with the lowest mean of the Common Voice and
  SPRING-INX dev WERs.
- Every 30 minutes it saves a snapshot of the weights, and the job script copies it to `results/<run>/snapshot/`,
  replacing the one before, so a lost machine does not lose the whole run.

The first dev transcription and the first snapshot come about 4 minutes after the training script starts, and the
job script has copied that snapshot within about 10 minutes, so a broken setup fails early. The run's outputs land in
`results/whisper-small-odia-a1/`:

- `model.tar.part000`, `model.tar.part001`, ...: the kept weights as a Hugging Face model folder. Join and unpack them
  with `cat model.tar.part* | tar -x`. The folder's generation config sets the prompt above. Load it with
  `WhisperForConditionalGeneration.from_pretrained` and call `generate` without a `language` or `task` argument:
  passing either one makes transformers ignore the saved prompt.
- `predictions-<test set>.csv` for the new model and `predictions-baselines-<test set>.csv` for the baselines.
  `predictions.csv` has every model on every test set in one file. It is named `predictions.partial.csv` instead if a
  step failed or was skipped for lack of time, such as the baselines on a test set, or if a download failed.
- `train_items.csv.gz`: every clip, and whether it was used or why it was left out
- `train_log.csv`, `dev_predictions.csv`, `run_info.json` (the plan, the GPU, every dev score), `log.txt`, `job.log`
  and `outputs.sha256`
- `snapshot/`: the last snapshot copied. When training ends, the kept weights become the last snapshot, so after a
  finished run this folder holds them too.

Score each test set with both prediction files at once, here SPRING-INX:

```bash
uv run python scripts/score.py --manifest data/subsets/spring-inx-odia-test/manifest.csv \
    --predictions results/whisper-small-odia-a1/predictions-spring-inx-odia-test.csv \
        results/whisper-small-odia-a1/predictions-baselines-spring-inx-odia-test.csv \
    --out results/whisper-small-odia-a1/spring-inx-odia-test
```

## Results

Four models on the three test sets:

- Whisper-small fine-tuned here, as described under [Fine-tune Whisper-small](#fine-tune-whisper-small). The score
  files call it `whisper-small-odia-a1`.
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
| Common Voice 27.0 test | Whisper-small fine-tuned here | 32.6 (27.9-38.4) | 7.5 (5.9-9.5) | 12.7 |
| Common Voice 27.0 test | IndicWhisper Odia | 35.6 (32.8-38.7) | 8.0 (7.1-9.1) | 13.2 |
| Common Voice 27.0 test | auro/whisper-cli-small-or | 59.7 (54.6-66.5) | 15.6 (13.2-19.0) | 26.4 |
| Common Voice 27.0 test | openai/whisper-small, not fine-tuned | 174.2 (154.3-190.9) | 186.5 (170.9-203.3) | 184.1 |
| Kathbath test-unknown | Whisper-small fine-tuned here | 47.9 (41.6-52.2) | 15.7 (12.4-17.9) | 23.0 |
| Kathbath test-unknown | IndicWhisper Odia | 24.6 (21.5-26.5) | 6.9 (5.6-7.7) | 10.3 |
| Kathbath test-unknown | auro/whisper-cli-small-or | 80.1 (74.9-83.6) | 27.8 (23.1-31.0) | 43.4 |
| Kathbath test-unknown | openai/whisper-small, not fine-tuned | 186.9 (175.2-198.0) | 179.6 (171.0-193.6) | 190.1 |
| SPRING-INX test | Whisper-small fine-tuned here | 45.0 (43.9-46.0) | 24.4 (23.6-25.1) | 32.6 |
| SPRING-INX test | IndicWhisper Odia | 74.4 (73.3-75.6) | 46.8 (45.7-47.9) | 60.9 |
| SPRING-INX test | auro/whisper-cli-small-or | 98.0 (97.3-98.7) | 73.7 (72.3-75.2) | 84.2 |
| SPRING-INX test | openai/whisper-small, not fine-tuned | 216.4 (205.4-227.8) | 192.6 (185.4-199.9) | 217.6 |

WER and CER use this repo's normaliser and are the main numbers. The intervals are the bootstrap intervals described
under [Score](#score): they resample speakers on Common Voice and Kathbath, and clips on SPRING-INX. The last column
is only for comparing with published numbers that were measured after `BasicTextNormalizer`.

The model fine-tuned here is far ahead on SPRING-INX, about 30 points of WER below IndicWhisper Odia, and it is the
only one of the four that was trained on SPRING-INX. On Common Voice it is a little ahead of IndicWhisper Odia, but
their intervals overlap. None of the 479 Common Voice test sentences (matched by sentence ID or by text after
normalisation) and none of the 58 test speakers are among its training or dev clips. On Kathbath it is well behind:
IndicWhisper Odia was trained on Kathbath's training split, while the model fine-tuned here heard no Kathbath audio at
all. It beats auro/whisper-cli-small-or, the other fine-tuned Whisper-small, on all three test sets.

Without the 356 Kathbath clips whose reference has a digit (`--without-digits`, see [Score](#score)), 1,506 clips are
left:

| Model | WER % (95% interval) | CER % (95% interval) | WER % after `BasicTextNormalizer` |
|---|---|---|---|
| Whisper-small fine-tuned here | 45.4 (38.9-49.8) | 13.5 (10.1-15.7) | 20.5 |
| IndicWhisper Odia | 21.6 (18.7-23.5) | 4.5 (3.4-5.2) | 7.6 |
| auro/whisper-cli-small-or | 78.9 (72.9-82.6) | 26.1 (21.2-29.2) | 41.3 |
| openai/whisper-small, not fine-tuned | 186.2 (174.8-197.8) | 175.1 (165.9-188.4) | 184.9 |

### How the numbers were made

Every model decodes greedily (one beam) in fp16, 32 clips at a time, with torch 2.14.1 and transformers 5.24.1; each
run's `run_info.json` records the versions. The model fine-tuned here, IndicWhisper Odia and
auro/whisper-cli-small-or ran on a Colab L4 right after training. Each could write as many new tokens as its prompt
leaves room for in Whisper's 448 decoder positions: 445 for the first two and 447 for auro/whisper-cli-small-or. The
model fine-tuned here used up that room on 44 SPRING-INX clips, and 26 of those clips have a reference longer than 445
tokens. It also did on 2 Kathbath clips, where it repeated itself: those references have only 187 and 251 tokens. It
never did on Common Voice. Counts like these come from tokenizing the output text again, which can give a few tokens
more or fewer than the model generated, so they include every output that comes within 4 tokens of its limit. Two
kinds of output come out far shorter that way. A character that a model broke off shows as U+FFFD; tokenized again it
is 1 token (or 1 for a pair), where it mostly cost the model 2, so each U+FFFD counts as 2 tokens here. And 75 outputs
of the not-fine-tuned Whisper-small repeat one letter written byte by byte, 3 tokens a letter, which tokenizes again
to 2: they count as the 400 tokens they used, not 267.

The rows of the not-fine-tuned Whisper-small come from earlier runs on a Colab T4, one per test set, which let every
model write at most 400 new tokens. The not-fine-tuned model's output stops at that limit on 25% of the Common Voice
clips, 37% of the Kathbath clips and 43% of the SPRING-INX clips. It gets almost no word right: none on Common Voice,
0.07% of the reference words on Kathbath (all of them numbers in digits) and 0.3% on SPRING-INX (nearly all English
words in Latin script). So a higher limit could hardly lower its error rates.

In those runs the limit also stopped auro/whisper-cli-small-or on 116 SPRING-INX clips, 6 Kathbath clips and 1 Common
Voice clip, and IndicWhisper Odia on 190 SPRING-INX clips and no others. With the higher limit, 175 of IndicWhisper
Odia's 190 outputs got longer, and 96 used up the new room too. 25 of those 96 references are themselves longer than
445 tokens, and 77 have English words in Latin script, which IndicWhisper Odia writes in Odia script, at about 16
times the tokens per word of the Latin spelling. IndicWhisper Odia's WER on the 190 clips went from 81.4% to 80.7%.
Outputs that had stopped short of the old limit changed too, such as 246 of IndicWhisper Odia's and 369 of
auro/whisper-cli-small-or's on SPRING-INX. The GPU was different (a T4, then an L4), and in fp16 a tiny numeric
difference can change which token wins a close call. No WER or CER of either model, on a whole test set or on
Kathbath's no-digit clips, moved by more than 0.2 points.

Training took 297 minutes on the L4. With the upload, the transcription of the test sets and the downloads, the run
held the machine for about 6 hours and used 16.4 Colab compute units. The kept weights are from step 14,094 of 15,660
(epoch 4.5), which had the lowest mean dev WER: 34.1% on Common Voice and 45.2% on SPRING-INX.

To run the three other models on their own, use [configs/baselines-cv27-test.json](configs/baselines-cv27-test.json),
[configs/baselines-kathbath-odia-test.json](configs/baselines-kathbath-odia-test.json) and
[configs/baselines-spring-inx-odia-test.json](configs/baselines-spring-inx-odia-test.json). They pin every model:
Hub revisions for what comes from the Hugging Face Hub, and the zip's size and each file's CRC-32 for IndicWhisper
Odia. They set the limits above, and 444 tokens for the not-fine-tuned Whisper-small (its prompt also has a language
token). So a new run will not reproduce that model's rows exactly, and on a GPU other than an L4, such as the T4
below, the outputs of the other two can differ a little too. To run and score one, here Kathbath:

```bash
bash scripts/colab_infer_job.sh kathbath-odia-test configs/baselines-kathbath-odia-test.json T4 odia-base-kb 120
uv run python scripts/score.py --manifest data/subsets/kathbath-odia-test/manifest.csv \
    --predictions results/baselines-kathbath-odia-test/predictions.csv \
    --out results/baselines-kathbath-odia-test
```

`summary.md` names the models by their labels in the config: `indicwhisper-odia`, `auro-whisper-cli-small-or` and
`whisper-small-zero-shot`. With the 400-token limit, the three T4 runs held their machines for 113 minutes in all and
used about 2.4 units.

### Published numbers

The model card of auro/whisper-cli-small-or reports 27.0% WER on the Common Voice 11.0 test split. That number was
measured after `BasicTextNormalizer` (its `run.sh` passes `--do_normalize_eval`), so it is not comparable with our
59.7%. [docs/lists/](docs/lists/) lists the 203 clips of Vistaar's copy of that split (Mozilla counts 220), and 198 of
them are in the 27.0 test split. On those 198 clips we measure 26.2% after `BasicTextNormalizer`, close to the model
card, and 59.3% with our normaliser. The model's checkpoint was picked on the 11.0 test split, yet its WER on the other
281 clips (60.0%) is about the same. Up to 17 of those 281 may be 11.0 test clips missing from the list, and the
model's training clips may be in the 27.0 test split too. Neither can be checked without a copy of Common Voice 11.0.

The Vistaar paper ([arXiv:2305.15386](https://arxiv.org/abs/2305.15386), Table 4) reports 24.7% WER for IndicWhisper
Odia on the same Kathbath clips. We measure 24.6%. The paper also reports 35.2% on its Common Voice benchmark, 113
clips of the 11.0 test split. 111 of them are in the 27.0 test split, and on those we measure 32.7%. Vistaar's
[evaluation script](https://github.com/AI4Bharat/vistaar/blob/master/evaluation.py) prepares the text a little
differently from ours. For example, it deletes hyphens, which joins hyphenated words, while our normaliser splits them.

IndicWhisper Odia's training data includes Kathbath's training split (99 h, other speakers, recorded the same way) and
2 h of Common Voice. So it has seen recordings like those in two of the three test sets, and some of its Common Voice
training clips may be in the 27.0 test split.

### Why SPRING-INX is hard

SPRING-INX holds mock conversations and monologues, and in 56% of its test clips the transcribers wrote English words
in Latin script. Those words make up 11% of all reference words. IndicWhisper Odia never writes a Latin letter and
auro/whisper-cli-small-or rarely does. They write these words in Odia script or leave them out, so nearly every one
counts as an error. That explains little of their gap to the other two test sets: on the 1,089 clips with no
Latin-script word, IndicWhisper Odia still has 72.8% WER and 40.8% CER, and auro/whisper-cli-small-or 98.2% WER and
68.0% CER. auro/whisper-cli-small-or returns no words at all for 645 of the 2,476 clips (26%), so every reference word
of those clips counts as a deletion. Those 645 include 436 of the 1,387 clips with English words, and they hold 39% of
all the English words.

The model fine-tuned here saw such transcripts in SPRING-INX's train split, and it writes Latin letters in 1,247 of
its 2,476 outputs; 1,387 references have them. On the 1,089 clips with no Latin-script word its WER is 48.4% and its
CER 25.6%, a little worse than on the whole test set.

## Tests

`uv run pytest` runs the unit tests. `bash tests/fake_colab/run_all.sh` tests the inference job script against a fake
Colab CLI. It covers 38 cases, such as a refused GPU, a lost connection, a failed download and a stop command that
fails. It takes about 6 minutes and needs no GPU or Colab account. `bash tests/fake_colab/run_train_all.sh` does the
same for the training job script in 19 cases, such as a machine that the watchdog has to release, a balance that drops
below the floor during the run and a snapshot whose checksum list is wrong. It runs them on a fake clock, 10 times
faster than the real one (4 times in the two cases that test the watchdog's release), in about 3 minutes.

## Data terms

Common Voice is released under CC0, but its terms forbid re-hosting or re-sharing the data and trying to identify
speakers. So this repo holds no audio, transcripts or speaker data, and `.gitignore` keeps `data/` and `results/` out
of git. Do not upload Common Voice audio, transcripts or speaker IDs anywhere public, including Hugging Face. That
includes `manifest.csv` and `scores.csv`, which hold each clip's reference text and hashed speaker ID. It also
includes the prediction files, which hold each model's transcript of each clip, and a training run's
`dev_predictions.csv`, which holds the reference text of each dev clip next to the new model's transcript of it. To
share your scores, use `summary.md`: it holds error rates and counts of clips and speakers, but no transcripts or
speaker IDs.

The scripts download Kathbath and SPRING-INX from their publishers, and this repo holds none of their audio or text
either. Check each dataset's license with its publisher before you reuse the data.
[Kathbath's Hugging Face card](https://huggingface.co/datasets/ai4bharat/Kathbath) gives CC0 in its text and CC BY 4.0
in its license tag, and the card of the SPRING-INX copy states no license. Credit the publisher either way. Because of
that missing license, ask SPRING Lab before you publish a model trained on SPRING-INX.

## License

The code is MIT-licensed: see [LICENSE](LICENSE). That covers the code in this repo only; each dataset and model keeps
its own license and terms.
