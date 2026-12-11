"""The laptop's side of scoring kept training snapshots (scripts/colab_snapshot_eval_job.sh). Run in WSL from the repo
root:
  uv run python -I scripts/snapshot_eval.py pack
  uv run python -I scripts/snapshot_eval.py check --dir results/b1-snapshot-scores/step-7578 --step 7578

pack: writes data/subsets/b1-snapshot-eval/ (upload.tar, dev.csv, tests.txt). The dev set is the one colab_train.py
  chose from the training bundle: 150 Common Voice dev clips and 150 SPRING-INX validation clips. Runs A and B logged
  the same selection from the same bundle, so the clips, their order and their texts come from run A's
  dev_predictions.csv (the rows of its first dev transcription). The Common Voice rows must be the bundle's dev rows,
  in order and with the same texts; scripts/colab_snapshot_eval.py checks the SPRING-INX rows against the parquet
  files on the machine. upload.tar holds dev.csv, the 150 Common Voice dev clips (dev/cv/), spring.json, bundle.json,
  the test sets (tests/), code/colab_infer.py and code/odia_asr/ from the bundle (as run B ran them) and
  code/colab_train.py (for its helpers), with fixed file metadata.
check: the outputs of one step. dev_predictions.csv holds dev.csv's 300 rows, in order; its WERs, computed again here
  with colab_train.py's word_error_rate and odia_asr.normalize, are dev_scores.json's; each test set's predictions
  have one row for every clip of its manifest and no other, all labelled LABEL-stepN. Exits 1 if anything differs.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "data" / "subsets" / "train-a1" / "upload.tar"
RUN_A_DEV = REPO / "results" / "whisper-small-odia-a1" / "dev_predictions.csv"
EVAL_DIR = REPO / "data" / "subsets" / "b1-snapshot-eval"
CODE = ["code/colab_infer.py", "code/odia_asr/__init__.py", "code/odia_asr/normalize.py"]
PRED_COLUMNS = ["model", "clip", "hypothesis", "detected_language"]


def colab_train():
    """scripts/colab_train.py as a module, for word_error_rate (it imports torch only inside its run)."""
    spec = importlib.util.spec_from_file_location("colab_train", REPO / "scripts" / "colab_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_bytes(header, rows) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def read_dev(path: Path) -> list[tuple[str, str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["set"], r["clip"], r["reference"]) for r in csv.DictReader(f)]


def pack(_args) -> None:
    with open(RUN_A_DEV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    first = min(int(r["step"]) for r in rows)
    dev = [(r["set"], r["clip"], r["reference"]) for r in rows if int(r["step"]) == first]
    sets = [s for s, _c, _r in dev]
    if sets != ["cv"] * 150 + ["spring"] * 150 or len({(s, c) for s, c, _r in dev}) != 300:
        raise SystemExit(f"{RUN_A_DEV}: step {first} does not hold 150 Common Voice rows, then 150 SPRING-INX rows")
    files = {"dev.csv": csv_bytes(["set", "clip", "reference"], dev)}
    with tarfile.open(BUNDLE) as tar:
        def read(name: str) -> bytes:
            member = tar.extractfile(name)
            if member is None:
                raise SystemExit(f"{BUNDLE} has no file {name}")
            return member.read()

        cv_rows = list(csv.DictReader(io.StringIO(read("cv/clips.csv").decode("utf-8"), newline="")))
        cv_dev = [(r["clip"], r["sentence"]) for r in cv_rows if r["split"] == "dev"]
        if cv_dev != [(c, ref) for s, c, ref in dev if s == "cv"]:
            raise SystemExit("the bundle's Common Voice dev rows are not the Common Voice rows of run A's dev set")
        bundle = json.loads(read("bundle.json"))
        files["bundle.json"] = read("bundle.json")
        files["spring.json"] = read("spring.json")
        for subset in bundle["tests"]:
            files[f"tests/{subset}.tar"] = read(f"tests/{subset}.tar")
        for name in CODE:
            files[name] = read(name)
        for clip, _text in cv_dev:
            files[f"dev/cv/{clip}"] = read(f"cv/clips/{clip}")
    files["code/colab_train.py"] = (REPO / "scripts" / "colab_train.py").read_bytes()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(EVAL_DIR / "upload.tar", "w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)  # mtime 0, owner 0, mode 644
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (EVAL_DIR / "dev.csv").write_bytes(files["dev.csv"])
    (EVAL_DIR / "tests.txt").write_text("".join(f"{s}\n" for s in bundle["tests"]), encoding="utf-8")
    size = (EVAL_DIR / "upload.tar").stat().st_size
    print(f"{len(files)} files, {size / 1e6:.1f} MB -> {EVAL_DIR / 'upload.tar'}; dev: 150 Common Voice and 150 "
          f"SPRING-INX clips (run A's step {first}); tests: {', '.join(bundle['tests'])}")


def check(args) -> None:
    d, step = args.dir, args.step
    label = f"{args.label}-step{step}"
    problems = []
    dev = read_dev(EVAL_DIR / "dev.csv")
    with open(d / "dev_predictions.csv", encoding="utf-8", newline="") as f:
        preds = list(csv.DictReader(f))
    if [(r["set"], r["clip"], r["reference"]) for r in preds] != dev:
        problems.append("dev_predictions.csv: its rows are not dev.csv's, in order")
    if any(r["step"] != str(step) for r in preds):
        problems.append(f"dev_predictions.csv: a row of another step than {step}")
    scores = json.loads((d / "dev_scores.json").read_text(encoding="utf-8"))
    ct = colab_train()
    from odia_asr.normalize import normalize

    wers = []
    for name in ("cv", "spring"):
        got = ct.word_error_rate([(r["reference"], r["hypothesis"]) for r in preds if r["set"] == name], normalize)
        if got != scores.get(name):
            problems.append(f"dev {name}: {got} here, {scores.get(name)} in dev_scores.json")
        wers.append(got["wer"])
    mean = sum(wers) / len(wers)
    if mean != scores.get("mean_wer") or scores.get("step") != step:
        problems.append(f"dev mean WER {mean} here, {scores.get('mean_wer')} in dev_scores.json (step "
                        f"{scores.get('step')})")
    counts = []
    for subset in (EVAL_DIR / "tests.txt").read_text(encoding="utf-8").split():
        with open(REPO / "data" / "subsets" / subset / "manifest.csv", encoding="utf-8", newline="") as f:
            clips = [r["clip"] for r in csv.DictReader(f)]
        path = d / f"predictions-{subset}.csv"
        if not path.exists():
            problems.append(f"no {path.name}")
            continue
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if reader.fieldnames != PRED_COLUMNS:
            problems.append(f"{path.name}: columns {reader.fieldnames}, not {PRED_COLUMNS}")
        models = sorted({r["model"] for r in rows})
        if models != [label]:
            problems.append(f"{path.name}: models {models[:3]}, not {label}")
        seen = Counter(r["clip"] for r in rows)
        if set(seen) != set(clips) or any(n != 1 for n in seen.values()) or len(clips) != len(set(clips)):
            problems.append(f"{path.name}: {len(rows)} rows for {len(seen)} clips; the manifest has {len(clips)}")
        counts.append(f"{subset} {len(rows)}")
    if problems:
        print(f"step {step}: CHECK FAILED")
        for p in problems:
            print(f"  {p}")
        raise SystemExit(1)
    print(f"step {step}: checked: dev WER cv {wers[0]:.4f}, spring {wers[1]:.4f}, mean {mean:.4f} (same as "
          f"dev_scores.json); predictions {', '.join(counts)}, one per clip, labelled {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pack")
    c = sub.add_parser("check")
    c.add_argument("--dir", required=True, type=Path)
    c.add_argument("--step", required=True, type=int)
    c.add_argument("--label", default="indicwhisper-odia-b1")
    args = parser.parse_args()
    pack(args) if args.command == "pack" else check(args)


if __name__ == "__main__":
    main()
