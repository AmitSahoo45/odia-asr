"""Fetch the transcripts of SPRING-INX Odia R1 (Hugging Face copy, pinned revision), reading two columns of each file.

Run in WSL from the repo root:
  uv run python scripts/spring_texts.py

Reads only the utterance_id and text columns of the 20 train and 3 validation parquet files, by HTTP Range requests:
one READ_AHEAD read per row group (491 of them), about 130 MB of the files' 9.5 GB, mostly the start of each row group's
audio, which is never decoded. Reads the test split from its local copy in
data/spring-inx-odia-r1/ (scripts/make_fetch_subset.py spring downloads it). Writes
data/spring-inx-odia-r1/texts.csv (split, utterance_id, text). Stops if a split does not have the dataset card's number
of rows; prints how many utterance IDs are in more than one split (make_train_set.py leaves such IDs out of training).
Range reads cannot check a file's sha256; the revision in the URL pins the content instead.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
READ_AHEAD = 256 << 10  # the id and text column chunks of a row group are next to each other and small


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def remote_texts(ci, url: str) -> list[tuple[str, str]]:
    import pyarrow.parquet as pq

    raw = ci.HttpRangeFile(url, read_ahead=READ_AHEAD)
    table = pq.ParquetFile(raw).read(columns=["utterance_id", "text"])
    return list(zip(table.column("utterance_id").to_pylist(), table.column("text").to_pylist(), strict=True))


def local_texts(path: Path) -> list[tuple[str, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["utterance_id", "text"])
    return list(zip(table.column("utterance_id").to_pylist(), table.column("text").to_pylist(), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "spring-inx-odia-r1")
    args = parser.parse_args()
    ci = load("colab_infer")
    mts = load("make_train_set")
    url = mts._URL
    jobs = [("train", url + name) for name, _size, _sha in mts.SPRING_TRAIN]
    jobs += [("validation", url + name) for name, _size, _sha in mts.SPRING_VALID]
    rows: list[tuple[str, str, str]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (split, _u), got in zip(jobs, pool.map(lambda j: remote_texts(ci, j[1]), jobs)):
            rows += [(split, uid, text) for uid, text in got]
    test_files = sorted(args.data_dir.glob("test-*.parquet"))
    if len(test_files) != 2:
        raise SystemExit(f"expected the 2 test parquet files in {args.data_dir}: run make_fetch_subset.py spring")
    for path in test_files:
        rows += [("test", uid, text) for uid, text in local_texts(path)]

    counts = Counter(split for split, _uid, _text in rows)
    expected = {"train": 43283, "validation": 4856, "test": 2476}  # the dataset card's numbers at this revision
    if dict(counts) != expected:
        raise SystemExit(f"rows per split {dict(counts)}, not {expected}")
    empty = [uid for _s, uid, text in rows if not text or not text.strip()]
    splits_of: dict[str, set[str]] = {}
    for split, uid, _text in rows:
        splits_of.setdefault(uid, set()).add(split)
    dup_within = sum(n - 1 for n in Counter((s, u) for s, u, _t in rows).values() if n > 1)
    shared = Counter(tuple(sorted(s)) for s in splits_of.values() if len(s) > 1)
    print(f"rows {dict(counts)}; empty texts {len(empty)}; IDs listed twice within a split {dup_within}")
    print(f"utterance IDs in more than one split: {sum(shared.values())} {dict(shared)}")
    out = args.data_dir / "texts.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "utterance_id", "text"])
        writer.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
