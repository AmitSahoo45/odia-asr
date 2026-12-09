# Odia speech recognition with Whisper

The goal is to fine-tune OpenAI's Whisper to transcribe spoken Odia, including Odia mixed with English.

This repo holds the code to prepare Common Voice data and run Whisper models on a Google Colab GPU. It scores the
output with word error rate (WER) and character error rate (CER).

## What's in the repo

| Path | What it holds |
|---|---|
| `src/odia_asr/` | Common Voice reading, text normalisation, WER and CER scoring |
| `scripts/` | dataset statistics, test subsets, Colab inference, scoring |
| `configs/` | inference settings for Colab runs |
| `tests/` | unit tests, and a fake Colab CLI for testing the Colab job script |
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

## Run models on Colab

Pick a subset of clips and pack it for upload:

```bash
uv run python scripts/make_subset.py --cv-dir data/cv-corpus-27.0-2026-09-11/or \
    --split test --n 50 --name cv27-test-50
```

The same arguments always pick the same clips. The script writes two files to `data/subsets/cv27-test-50/`:
`manifest.csv` holds the reference text for scoring, and `upload.tar` holds the audio.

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

The script starts the machine, uploads the clips in 16 MiB parts with a checksum and runs `scripts/colab_infer.py`.
It downloads the results into `results/<run>/`, where `<run>` comes from the config's `out_dir`, and then stops the
machine. It also stops it when a step fails or you press Ctrl+C. If the script itself gets killed, `colab_infer.py`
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

## First results

Two models on 50 clips of the Common Voice 27.0 Odia test split
([configs/zero-shot-cv27-test-50.json](configs/zero-shot-cv27-test-50.json)), with 95% intervals:

| Model | WER % | CER % | WER % after Whisper's `BasicTextNormalizer` |
|---|---|---|---|
| openai/whisper-small, not fine-tuned | 161.7 (124.3-204.4) | 177.9 (141.1-217.8) | 143.5 |
| auro/whisper-cli-small-or | 57.8 (50.5-65.5) | 13.9 (11.6-16.4) | 22.4 |

WER and CER use this repo's normaliser and are the main numbers. The last column is only for comparison with published
numbers measured the same way.

The model card of auro/whisper-cli-small-or reports 27.0% WER. That number was measured on the Common Voice 11 test
split after `BasicTextNormalizer` (its `run.sh` passes `--do_normalize_eval`), so it is not comparable with the 57.8%
above. auro also picked its checkpoint on that test split, and at least 18 of these 50 clips are in it (see
[docs/lists/](docs/lists/)), so its scores here are probably optimistic.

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

## License

The code is MIT-licensed: see [LICENSE](LICENSE). That covers the code in this repo only; each dataset and model keeps
its own license and terms.
