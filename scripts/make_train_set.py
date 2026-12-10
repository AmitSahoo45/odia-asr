"""Pack the training bundle for scripts/colab_train.py: the Common Voice pool (train and dev clips), the SPRING-INX
train and validation parquet files that the machine downloads itself, and the test sets to transcribe at the end.

Run in WSL from the repo root (after scripts/make_subset.py and scripts/make_fetch_subset.py made the test sets):
  uv run python scripts/make_train_set.py --cv-dir data/cv-corpus-27.0-2026-09-11/or --name train-a1
A small bundle for a trial run:
  uv run python scripts/make_train_set.py --cv-dir data/cv-corpus-27.0-2026-09-11/or --name train-trial \
      --cv-train-limit 400 --spring-train-files 1 --spring-valid-files 1

Common Voice pool: validated.tsv and other.tsv, without the clips, speakers and sentences of test.tsv (a sentence counts
as a test sentence by its sentence_id or by its normalised text), and without clips whose text has no Odia letter.
Common Voice 27.0 Odia leaves 7,915 clips. Dev: clips of the speakers who have fewer than --dev-max-clips clips in the
pool, so dev speakers are never heard in training; train: the rest. Of the dev clips, --dev-cv-clips (default 150) go
into the bundle (the smallest sha1("<seed>:<clip>")): generation runs at about one token per byte, so the dev
transcriptions during training stay short. --cv-train-limit keeps only that many train clips the same way, for trials.

Token limit: Whisper's decoder holds 448 positions, and a label takes the 3 prompt tokens
(<|startoftranscript|><|transcribe|><|notimestamps|>) plus its text tokens plus <|endoftext|> as a target, so a label
fits if its text has at most 445 tokens (the openai/whisper-small tokenizer at a pinned revision, on the text as
colab_train.py makes it: NFC, whitespace runs as one space, no leading space). Training and dev clips that do not fit
are left out, never cut short: Common Voice ones here, SPRING-INX ones (their audio is fetched on the machine) through
spring.json's exclude_train and exclude_validation, with the reason. A SPRING-INX ID that is also in validation or test
is left out of training too. Test clips are never left out: the test references that cannot fit (over 445, 444 and 446
text tokens: the room after the prompts of our model and IndicWhisper, zero-shot Whisper-small and auro) are counted in
bundle.json. SPRING-INX texts come from data/spring-inx-odia-r1/texts.csv (scripts/spring_texts.py).

Writes data/subsets/<name>/:
  manifest.csv  clip, sentence, duration_s, client_id, split (train or dev); stays on this computer
  upload.tar    bundle.json; cv/clips.csv (clip, sentence, duration_s, split) and cv/clips/<clip>; spring.json (the
                parquet files to fetch, with sizes and sha256, and the IDs to leave out); tests/<subset>.tar (copies of
                the test sets' upload.tar); code/colab_infer.py and code/odia_asr/normalize.py, which colab_train.py
                imports
No speaker IDs go into upload.tar. The tar has fixed file metadata, so the same arguments give the same bytes.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

from odia_asr.cv import pick, read_durations, read_split, with_odia_text
from odia_asr.normalize import normalize

REPO = Path(__file__).resolve().parents[1]

WHISPER = "openai/whisper-small"
WHISPER_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"  # the revision colab_train.py fine-tunes
MAX_POSITIONS = 448
# Text tokens that fit after each prompt: ours and IndicWhisper (3 prompt tokens), zero-shot Whisper-small with a
# detected language token (4), auro (its prompt is <|startoftranscript|> alone, and the first of the 447 tokens it may
# write is the <|notimestamps|> it writes itself: 446). The training rule uses "ours".
TEXT_ROOM = {"ours": MAX_POSITIONS - 3, "zero_shot": MAX_POSITIONS - 4, "auro": MAX_POSITIONS - 2}
MAX_TEXT_TOKENS = TEXT_ROOM["ours"]  # 445

SPRING_REPO = "SPRINGLab/SPRING_INX_Odia_R1"
SPRING_REVISION = "0aee5fd987bf1fc897629a82ce9c328600652999"  # the same revision as the test split
_URL = f"https://huggingface.co/datasets/{SPRING_REPO}/resolve/{SPRING_REVISION}/data/"
# (file, bytes, sha256), from the Hugging Face API at that revision (9 Dec 2026)
SPRING_TRAIN = [
    ("train-00000-of-00020.parquet", 433763604, "0f173fa113250967608ada784af35b8a083453b9b03a377f06dd9af278667078"),
    ("train-00001-of-00020.parquet", 431634963, "aa05a8815c1365580c02c6c5dc4dcbed4d88456bed69eb837b8086b437d78ff9"),
    ("train-00002-of-00020.parquet", 430141708, "22935d8db970b1331c78ac5e8025126c88749f6b2799ff46b5cf72cdddd8bd10"),
    ("train-00003-of-00020.parquet", 457071331, "bfe48e8be559bbf8ecc2700af890ff84eca393acb41a392276630002b4401242"),
    ("train-00004-of-00020.parquet", 393785497, "a631849127883730e86972dc1a632b792f250aa24753d9a3ba872858f7390693"),
    ("train-00005-of-00020.parquet", 400365241, "fc9b6f9ea6497706ce97b65b79224fbe1fea1a462fd7249009f7964efaff242d"),
    ("train-00006-of-00020.parquet", 458511011, "e577c7289c85d2a4f345799b7d78004fbf07c0b67b2bb3ae9c01ffbc6895574c"),
    ("train-00007-of-00020.parquet", 397184809, "3638abbb5ffc2186b33f5f3ef69dec19e4ca496a40d7b6938af9ea137efb6a9c"),
    ("train-00008-of-00020.parquet", 442941888, "2397dd663979447e3b67071c4aa26381d7577b5d407a6ae99d824fda5b91ad62"),
    ("train-00009-of-00020.parquet", 398448903, "0daa69547bfabd973bbad01a7e47edbfa9d3ee526f4d972fd0d9ea902664ff36"),
    ("train-00010-of-00020.parquet", 444636675, "a48adb218a9a344b146353925e5774b0f92e631ca62400a53ea57af4c20390ec"),
    ("train-00011-of-00020.parquet", 431256836, "a6c9f5ec2d1b06e44e88f94aba3bd88c37110f427d2e6129d98c4a2d57048603"),
    ("train-00012-of-00020.parquet", 441742023, "cfae3a197bb89c9e99d1e7a16c90c9d4ff0fa918e80ebb96573da2496445cb76"),
    ("train-00013-of-00020.parquet", 393782938, "2952f82a07eb42c2f41dc4aefcef9bb9e9ed493800ccc83b9f87fcfa3c5151d9"),
    ("train-00014-of-00020.parquet", 411435648, "78d7a35e86ac3b3b2b7c9913ecfd16ac2f674d312c4b975230dc40c124b27ed1"),
    ("train-00015-of-00020.parquet", 411618087, "18057806d72df3721ad78b0d0dce38cead179675a701f13a760bf8c7dcfb2a44"),
    ("train-00016-of-00020.parquet", 451680447, "0689754c1587c7004bb6ff2ebaccea44002927433f185d665777580c881a6afd"),
    ("train-00017-of-00020.parquet", 455489103, "83fc6f44a73a0613bf0b898c0db75c1b4340037bc7c4ff50a9c7f05e7cc3ef6f"),
    ("train-00018-of-00020.parquet", 393275768, "3c8c061b1cadd30d63241ac7375391760736d84c4f05371ac55d06fd5309dcf8"),
    ("train-00019-of-00020.parquet", 437787227, "a1b3aa7940f8d4563cfc2cf00b6f8009ba6ec4f1cf2898380144582d16d6dbbb"),
]
SPRING_VALID = [
    ("validation-00000-of-00003.parquet", 324706352, "9f90f124253be16631e2944d712bad5a81292848811749a576a1b03a64dd0ba5"),
    ("validation-00001-of-00003.parquet", 334133350, "eef3e77fb1d57d3eb4ca9197fce2c315bf481a29c4f16889ff58681d5230dac0"),
    ("validation-00002-of-00003.parquet", 285865003, "72662725e65eb86ff71214a0797b56db2ed7a63eb50d30a02770ecfbc8479aff"),
]
DEFAULT_TESTS = "cv27-test,kathbath-odia-test,spring-inx-odia-test"


def label_text(text: str) -> str:
    """The text a label is made of, as colab_train.label_text makes it (tests check that the two agree)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def token_counter():
    """A function from a list of texts to their numbers of Whisper text tokens (no special tokens)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(WHISPER, revision=WHISPER_REVISION)

    def count(texts: list[str]) -> list[int]:
        if not texts:
            return []
        return [len(ids) for ids in tok([label_text(t) for t in texts], add_special_tokens=False).input_ids]

    return count


def spring_exclusions(texts_csv: Path, count) -> tuple[dict, dict, dict]:
    """(exclude_train, exclude_validation, stats) from texts.csv: {utterance_id: reason}. Leaves out labels over
    MAX_TEXT_TOKENS text tokens, and train IDs that are also in validation or test."""
    rows: dict[str, list[tuple[str, str]]] = {"train": [], "validation": [], "test": []}
    with open(texts_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["split"]].append((r["utterance_id"], r["text"]))
    if not rows["train"] or not rows["validation"]:
        raise SystemExit(f"{texts_csv} has no train or validation rows: run scripts/spring_texts.py")
    other = {"validation": {u for u, _ in rows["validation"]}, "test": {u for u, _ in rows["test"]}}
    excluded: dict[str, dict[str, str]] = {"train": {}, "validation": {}}
    stats: dict[str, dict] = {}
    for split in ("train", "validation"):
        counts = count([t for _, t in rows[split]])
        for (uid, _), n in zip(rows[split], counts, strict=True):
            if n > MAX_TEXT_TOKENS:
                excluded[split][uid] = f"label over {MAX_TEXT_TOKENS} text tokens"
            elif split == "train" and uid in other["validation"]:
                excluded[split][uid] = "also in validation"
            elif uid in other["test"]:
                excluded[split][uid] = "also in test"
        stats[split] = {"clips": len(rows[split]), "max_text_tokens": max(counts),
                        "left_out": dict(Counter(excluded[split].values()))}
    return excluded["train"], excluded["validation"], stats


def test_room(subsets_root: Path, tests: list[str], count) -> dict:
    """For each test set: clips whose reference has more text tokens than each model's prompt leaves room for. These
    clips stay in the test set; they are counted so that the results can say so."""
    out = {}
    for t in tests:
        with open(subsets_root / t / "manifest.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        counts = count([r["sentence"] for r in rows])
        out[t] = {"clips": len(rows), "max_text_tokens": max(counts, default=0)}
        for room in sorted(set(TEXT_ROOM.values())):
            over = [r["clip"] for r, n in zip(rows, counts, strict=True) if n > room]
            out[t][f"over_{room}"] = {"clips": len(over), "ids": over}
    return out


def fixed_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def cv_pool(cv_dir: Path) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Clips of validated.tsv and other.tsv that may be used for training: no test clip, no clip of a test speaker, no
    recording of a test sentence (same sentence_id or same normalised text), no clip without an Odia letter.
    Returns the rows and how many clips each rule left out."""
    test = read_split(cv_dir, "test")
    test_clips = {r["path"] for r in test}
    test_speakers = {r["client_id"] for r in test}
    test_ids = {r["sentence_id"] for r in test if r.get("sentence_id")}
    test_texts = {normalize(r["sentence"]) for r in test}
    rows = read_split(cv_dir, "validated") + read_split(cv_dir, "other")
    dropped: Counter = Counter()
    kept, seen = [], set()
    for r in rows:
        if r["path"] in seen:
            dropped["listed twice"] += 1
        elif r["path"] in test_clips:
            dropped["test clip"] += 1
        elif r["client_id"] in test_speakers:
            dropped["test speaker"] += 1
        elif r.get("sentence_id") in test_ids or normalize(r["sentence"]) in test_texts:
            dropped["test sentence"] += 1
        else:
            kept.append(r)
        seen.add(r["path"])
    kept, no_odia = with_odia_text(kept)
    dropped["no Odia letter"] += len(no_odia)
    return kept, dict(dropped)


def split_dev(rows: list[dict[str, str]], dev_max_clips: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(train, dev): dev holds every clip of the speakers with fewer than dev_max_clips clips in rows."""
    counts = Counter(r["client_id"] for r in rows)
    dev_speakers = {s for s, n in counts.items() if n < dev_max_clips}
    train = [r for r in rows if r["client_id"] not in dev_speakers]
    dev = [r for r in rows if r["client_id"] in dev_speakers]
    return train, dev


def spring_spec(train_files: int | None, valid_files: int | None, exclude_train: dict | None = None,
                exclude_validation: dict | None = None) -> dict:
    def files(table, n):
        chosen = table if n is None else table[:n]
        return [{"url": _URL + name, "size": size, "sha256": sha} for name, size, sha in chosen]

    return {"repo": SPRING_REPO, "revision": SPRING_REVISION, "id_column": "utterance_id", "text_column": "text",
            "audio_column": "audio", "train": files(SPRING_TRAIN, train_files),
            "validation": files(SPRING_VALID, valid_files), "max_text_tokens": MAX_TEXT_TOKENS,
            "exclude_train": dict(sorted((exclude_train or {}).items())),
            "exclude_validation": dict(sorted((exclude_validation or {}).items()))}


def add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = fixed_metadata(tarfile.TarInfo(name))
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-dir", required=True, type=Path, help="Common Voice locale folder")
    parser.add_argument("--name", required=True, help="bundle name, e.g. train-a1")
    parser.add_argument("--dev-max-clips", type=int, default=100,
                        help="speakers with fewer clips than this in the pool go to dev (default 100)")
    parser.add_argument("--dev-cv-clips", type=int, default=150,
                        help="Common Voice dev clips to put in the bundle (default 150)")
    parser.add_argument("--cv-train-limit", type=int, help="keep only this many Common Voice train clips")
    parser.add_argument("--spring-texts", type=Path, default=REPO / "data" / "spring-inx-odia-r1" / "texts.csv",
                        help="SPRING-INX transcripts (scripts/spring_texts.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spring-train-files", type=int, help="fetch only the first N SPRING-INX train files")
    parser.add_argument("--spring-valid-files", type=int, help="fetch only the first N SPRING-INX validation files")
    parser.add_argument("--tests", default=DEFAULT_TESTS, help=f"test subsets to transcribe (default {DEFAULT_TESTS})")
    parser.add_argument("--subsets-root", type=Path, default=REPO / "data" / "subsets")
    args = parser.parse_args()

    tests = [t for t in args.tests.split(",") if t]
    for t in tests:
        if not (args.subsets_root / t / "upload.tar").is_file():
            raise SystemExit(f"missing {args.subsets_root / t / 'upload.tar'}: make that test set first")
    count = token_counter()
    durations = read_durations(args.cv_dir)
    pool, dropped = cv_pool(args.cv_dir)
    # the token rule, before the dev split, so that it does not change which speakers are dev speakers
    too_long = {r["path"] for r, n in zip(pool, count([r["sentence"] for r in pool]), strict=True)
                if n > MAX_TEXT_TOKENS}
    train, dev = split_dev(pool, args.dev_max_clips)
    cv_left_out = {"clips": len(too_long), "hours": round(sum(durations[c] for c in too_long) / 3600, 3),
                   "reason": f"label over {MAX_TEXT_TOKENS} text tokens"}
    train = [r for r in train if r["path"] not in too_long]
    dev = [r for r in dev if r["path"] not in too_long]
    dev_all = len(dev)
    dev = pick(dev, args.dev_cv_clips, args.seed) if args.dev_cv_clips < len(dev) else dev
    if args.cv_train_limit is not None:
        train = pick(train, args.cv_train_limit, args.seed)
    train.sort(key=lambda r: r["path"])
    dev.sort(key=lambda r: r["path"])
    exclude_train, exclude_validation, spring_stats = spring_exclusions(args.spring_texts, count)
    rooms = test_room(args.subsets_root, tests, count)

    out = args.subsets_root / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clip", "sentence", "duration_s", "client_id", "split"])
        for split, rows in (("train", train), ("dev", dev)):
            for r in rows:
                writer.writerow([r["path"], r["sentence"], f"{durations[r['path']]:.3f}", r["client_id"], split])

    clips_csv = io.StringIO()
    writer = csv.writer(clips_csv, lineterminator="\n")
    writer.writerow(["clip", "sentence", "duration_s", "split"])
    for split, rows in (("train", train), ("dev", dev)):
        for r in rows:
            writer.writerow([r["path"], r["sentence"], f"{durations[r['path']]:.3f}", split])

    def hours(rows):
        return round(sum(durations[r["path"]] for r in rows) / 3600, 2)

    bundle = {
        "name": args.name,
        "made_by": "scripts/make_train_set.py",
        "tokenizer": {"repo": WHISPER, "revision": WHISPER_REVISION, "max_text_tokens": MAX_TEXT_TOKENS},
        "cv": {"train_clips": len(train), "train_hours": hours(train), "dev_clips": len(dev), "dev_hours": hours(dev),
               "dev_clips_before_cap": dev_all, "dev_cv_clips": args.dev_cv_clips,
               "train_speakers": len({r["client_id"] for r in train}), "dev_speakers": len({r["client_id"] for r in dev}),
               "dev_max_clips": args.dev_max_clips, "train_limit": args.cv_train_limit, "pool_dropped": dropped,
               "left_out_by_token_limit": cv_left_out},
        "spring": {"revision": SPRING_REVISION, "train_files": args.spring_train_files,
                   "valid_files": args.spring_valid_files, "texts": spring_stats},
        "tests": tests,
        "test_references_over_room": rooms,
    }
    spec = spring_spec(args.spring_train_files, args.spring_valid_files, exclude_train, exclude_validation)
    with tarfile.open(out / "upload.tar", "w", format=tarfile.PAX_FORMAT) as tar:
        add_bytes(tar, "bundle.json", json.dumps(bundle, indent=2).encode("utf-8"))
        add_bytes(tar, "spring.json", json.dumps(spec, indent=2).encode("utf-8"))
        add_bytes(tar, "cv/clips.csv", clips_csv.getvalue().encode("utf-8"))
        for r in train + dev:
            tar.add(args.cv_dir / "clips" / r["path"], arcname=f"cv/clips/{r['path']}", filter=fixed_metadata)
        for t in tests:
            tar.add(args.subsets_root / t / "upload.tar", arcname=f"tests/{t}.tar", filter=fixed_metadata)
        tar.add(REPO / "scripts" / "colab_infer.py", arcname="code/colab_infer.py", filter=fixed_metadata)
        add_bytes(tar, "code/odia_asr/__init__.py", b"")
        tar.add(REPO / "src" / "odia_asr" / "normalize.py", arcname="code/odia_asr/normalize.py", filter=fixed_metadata)

    size_mb = (out / "upload.tar").stat().st_size / 1e6
    print(f"Common Voice pool {len(pool)} clips (left out: {dropped})")
    print(f"Common Voice clips over {MAX_TEXT_TOKENS} text tokens, left out: {cv_left_out['clips']} "
          f"({cv_left_out['hours']} h)")
    print(f"train {len(train)} clips, {hours(train)} h, {bundle['cv']['train_speakers']} speakers; "
          f"dev {len(dev)} of {dev_all} clips, {hours(dev)} h, {bundle['cv']['dev_speakers']} speakers")
    for split, s in spring_stats.items():
        print(f"SPRING-INX {split}: {s['clips']} clips, longest label {s['max_text_tokens']} text tokens, "
              f"left out {s['left_out']}")
    for t, r in rooms.items():
        print(f"test {t}: {r['clips']} clips, longest reference {r['max_text_tokens']} text tokens; references over "
              + ", ".join(f"{room}: {r[f'over_{room}']['clips']}" for room in sorted(set(TEXT_ROOM.values()))))
    print(f"SPRING-INX files to fetch on the machine: {len(spring_spec(args.spring_train_files, None)['train'])} train, "
          f"{len(spring_spec(None, args.spring_valid_files)['validation'])} validation; tests: {', '.join(tests)}")
    print(f"upload.tar {size_mb:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
