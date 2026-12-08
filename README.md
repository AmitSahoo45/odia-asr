# Odia speech recognition with Whisper

Fine-tuning OpenAI's Whisper to transcribe spoken Odia, including Odia mixed with English. A learning project: data,
training, evaluation and release, end to end.

Status (8 Dec 2026): data checked, scoring and Colab inference code written, no model trained yet. Project notes and the
plan are in [docs/odia-asr-handoff.md](docs/odia-asr-handoff.md).

## Layout

| Path | What |
|---|---|
| `src/odia_asr/` | Common Voice reading, text normalisation, WER/CER scoring |
| `scripts/` | command-line steps: dataset statistics, subsets for Colab, Colab inference, scoring |
| `configs/` | inference configs for the Colab machine |
| `tests/` | unit tests for the code in `src/` and `scripts/` |
| `docs/` | handoff and plan, data notes, normalisation rules, compute log, lists of Common Voice clip names that published models used |
| `data/` | datasets and subsets, never committed |
| `results/` | outputs downloaded from Colab and scores, one folder per run, never committed |

## Setup (WSL)

The Python environment lives on WSL's own disk; the repo stays on D:. Set `UV_PROJECT_ENVIRONMENT` in every shell that
runs uv, or uv creates a second environment in `.venv` on D:.

```bash
cd /mnt/d/Projects/25-odia-asr
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/odia-asr
uv sync
uv run pytest
bash scripts/cv_stats.sh data/cv-corpus-27.0-2026-09-11/or
```

GPU work runs on Google Colab through the `colab` command-line tool, not on the laptop.

## Data

Common Voice Scripted Speech 27.0, Odia (CC0). Its terms forbid re-hosting or re-sharing the data and trying to identify
speakers, so the repo holds no audio, transcript files or speaker data. Notes on what the dataset holds:
[docs/data-cv27.md](docs/data-cv27.md).

## Scoring

WER and CER after the normalisation in [docs/normalization.md](docs/normalization.md), the same for every model.
