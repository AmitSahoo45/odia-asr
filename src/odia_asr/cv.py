"""Read a Common Voice locale folder and pick reproducible subsets of it.

The TSV files are split on tabs by hand: Common Voice sentences can start with a double quote, and
csv.reader with its default quoting would then swallow the tabs that follow.
"""

from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    """Rows of a Common Voice TSV file as dicts keyed by the header line."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = [line.rstrip("\r\n") for line in f]
    header = lines[0].split("\t")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != len(header):
            raise ValueError(f"{path}:{number}: {len(fields)} fields, header has {len(header)}")
        rows.append(dict(zip(header, fields)))
    return rows


def read_durations(cv_dir: str | Path) -> dict[str, float]:
    """Clip file name -> duration in seconds, from clip_durations.tsv."""
    return {row["clip"]: int(row["duration[ms]"]) / 1000 for row in read_tsv(Path(cv_dir) / "clip_durations.tsv")}


def read_split(cv_dir: str | Path, split: str) -> list[dict[str, str]]:
    """Clips of one official split or bucket (train, dev, test, validated, invalidated, other)."""
    return read_tsv(Path(cv_dir) / f"{split}.tsv")


def has_odia_letter(text: str) -> bool:
    """True if `text` holds at least one Odia letter (a letter in the Unicode block U+0B00..U+0B7F)."""
    return any("଀" <= ch <= "୿" and unicodedata.category(ch).startswith("L") for ch in text)


def with_odia_text(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split rows into (kept, dropped): dropped rows have no Odia letter in their sentence.

    In Common Voice 27.0, 22 clips in other.tsv have text that was lost before release and reads only '?' and '|'.
    Use this filter before picking clips for training or evaluation.
    """
    kept, dropped = [], []
    for row in rows:
        (kept if has_odia_letter(row["sentence"]) else dropped).append(row)
    return kept, dropped


def pick(rows: list[dict[str, str]], n: int, seed: int = 0) -> list[dict[str, str]]:
    """The n rows whose sha1("<seed>:<path>") is smallest: the same answer on every machine."""
    def key(row: dict[str, str]) -> str:
        return hashlib.sha1(f"{seed}:{row['path']}".encode("utf-8")).hexdigest()

    if n > len(rows):
        raise ValueError(f"asked for {n} clips, only {len(rows)} available")
    return sorted(rows, key=key)[:n]
