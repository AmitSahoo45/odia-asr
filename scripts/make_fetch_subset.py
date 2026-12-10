"""Make a test set whose audio the Colab machine downloads itself, so that it never goes through this laptop's upload.

Run in WSL from the repo root:
  uv run python scripts/make_fetch_subset.py kathbath --name kathbath-odia-test
  uv run python scripts/make_fetch_subset.py spring --name spring-inx-odia-test

Writes data/subsets/<name>/:
  manifest.csv  clip, sentence, duration_s, client_id, split   (stays local; score.py reads it)
  upload.tar    clips.csv (clip, duration_s) and fetch.json      (colab_infer.py downloads the clips that fetch.json names)
kathbath: Kathbath Odia test-unknown (AI4Bharat) from the Vistaar benchmark zip. Reads the zip's file list and
  kathbath/odia/manifest.json with HTTP Range requests (a few MB), and pins the zip's size and each clip's CRC-32.
spring: the SPRING-INX Odia R1 test split (SPRING Lab, IIT Madras) from Hugging Face at a fixed revision. Downloads its
  two parquet files (0.49 GB) to data/spring-inx-odia-r1/ unless they are there already, checks their sha256, and reads
  the text and each clip's length from them.
client_id: Kathbath's file names carry the speaker ("The speaker and gender information are present in the name of the
  audio file", AI4Bharat's IndicSUPERB README), as <utterance>-<speaker>-<gender>.wav: test-unknown has 16 speaker
  numbers, each with one gender letter. client_id is "kathbath-<speaker>", so score.py's intervals resample speakers.
  The SPRING-INX copy has no speaker IDs, so its client_id is empty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST_COLUMNS = ["clip", "sentence", "duration_s", "client_id", "split"]
CLIP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

KATHBATH_URL = "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/kathbath.zip"
KATHBATH_DIR = "kathbath/odia/"
KATHBATH_NAME = re.compile(r"\d+-(\d+)-[a-z]\.wav")  # <utterance>-<speaker>-<gender>.wav

SPRING_REPO = "SPRINGLab/SPRING_INX_Odia_R1"
SPRING_REVISION = "0aee5fd987bf1fc897629a82ce9c328600652999"
_SPRING_URL = f"https://huggingface.co/datasets/{SPRING_REPO}/resolve/{SPRING_REVISION}/data/"
SPRING_FILES = [  # (url, bytes, sha256), from the Hugging Face API at that revision (9 Dec 2026)
    (_SPRING_URL + "test-00000-of-00002.parquet", 224964788,
     "c38287b306de1150549a1aa6b3e096dc299a3b5a2e233ee923418bdb88c15238"),
    (_SPRING_URL + "test-00001-of-00002.parquet", 261602987,
     "d5d0cc9cb933d20f6d43f68f45d230f54c1deb86c7d833879c42e2be66964d57"),
]


def colab_infer():
    """scripts/colab_infer.py as a module: the laptop reads remote files with the same code as the Colab machine."""
    spec = importlib.util.spec_from_file_location("colab_infer", REPO / "scripts" / "colab_infer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kathbath_speaker(clip: str) -> str:
    """client_id for a Kathbath clip: "kathbath-<speaker>" from its file name, or "" if the name has another shape."""
    m = KATHBATH_NAME.fullmatch(clip)
    return f"kathbath-{m.group(1)}" if m else ""


def kathbath(ci, url: str = KATHBATH_URL) -> tuple[list[dict], dict]:
    """Manifest rows and fetch.json for Kathbath Odia test-unknown, from the remote zip's file list and manifest."""
    raw = ci.HttpRangeFile(url, read_ahead=1 << 20)
    with zipfile.ZipFile(raw) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        lines = zf.read(KATHBATH_DIR + "manifest.json").decode("utf-8").splitlines()
    rows, files = [], []
    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        member = entry["audio_filepath"]
        if not member.startswith(KATHBATH_DIR) or member not in infos:
            raise SystemExit(f"{url}: manifest.json names {member}, which is not in the zip")
        clip = member.rsplit("/", 1)[-1]
        rows.append({"clip": clip, "sentence": entry["text"], "duration_s": f"{float(entry['duration']):.3f}",
                     "client_id": kathbath_speaker(clip), "split": "test-unknown"})
        files.append([member, clip, infos[member].CRC])
    return rows, {"kind": "zip", "url": url, "size": raw.size, "files": files}


def wav_seconds(data: bytes) -> float:
    """Length of a WAV file in seconds, from its fmt and data chunks."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, byte_rate = 12, 0
    while pos + 8 <= len(data):
        chunk, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        if chunk == b"fmt ":
            byte_rate = int.from_bytes(data[pos + 16:pos + 20], "little")
        elif chunk == b"data":
            if not byte_rate:
                raise ValueError("WAV data chunk before its fmt chunk")
            return min(size, len(data) - pos - 8) / byte_rate
        pos += 8 + size + (size & 1)
    raise ValueError("WAV file without a data chunk")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def spring(ci, data_dir: Path, files: list[tuple[str, int, str]] = SPRING_FILES) -> tuple[list[dict], dict]:
    """Manifest rows and fetch.json for the SPRING-INX Odia test split, from local copies of its parquet files."""
    import pyarrow.parquet as pq

    rows = []
    for url, size, sha256 in files:
        dest = data_dir / url.rsplit("/", 1)[-1]
        if not (dest.is_file() and dest.stat().st_size == size and sha256_of(dest) == sha256):
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {url} ({size / 1e6:.0f} MB)")
            ci.download(url, dest, size, sha256)
        for batch in pq.ParquetFile(dest).iter_batches(columns=["utterance_id", "text", "audio"], batch_size=100):
            ids = batch.column("utterance_id").to_pylist()
            texts = batch.column("text").to_pylist()
            audio = batch.column("audio").field("bytes").to_pylist()
            for uid, text, wav in zip(ids, texts, audio, strict=True):
                if text is None or wav is None:
                    raise SystemExit(f"{dest}: {uid} has no text or no audio")
                rows.append({"clip": uid + ".wav", "sentence": text, "duration_s": f"{wav_seconds(wav):.3f}",
                             "client_id": "", "split": "test"})
    fetch = {"kind": "parquet", "files": [{"url": u, "size": s, "sha256": h} for u, s, h in files],
             "id_column": "utterance_id", "audio_column": "audio", "suffix": ".wav"}
    return rows, fetch


def write_subset(out: Path, rows: list[dict], fetch: dict) -> None:
    """Writes manifest.csv and upload.tar (clips.csv and fetch.json, with fixed file metadata) into out."""
    clips = [r["clip"] for r in rows]
    if not clips or len(set(clips)) != len(clips):
        raise SystemExit("no clips, or clip names that are not unique")
    bad = [c for c in clips if not CLIP_NAME.fullmatch(c)]
    if bad:
        raise SystemExit(f"clip names that are not plain file names: {bad[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows([r[c] for c in MANIFEST_COLUMNS] for r in rows)
    clips_csv = io.StringIO()
    writer = csv.writer(clips_csv, lineterminator="\n")
    writer.writerow(["clip", "duration_s"])
    writer.writerows([r["clip"], r["duration_s"]] for r in rows)
    members = {"clips.csv": clips_csv.getvalue(), "fetch.json": json.dumps(fetch, ensure_ascii=False, indent=1) + "\n"}
    with tarfile.open(out / "upload.tar", "w", format=tarfile.PAX_FORMAT) as tar:
        for name, text in members.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)  # mtime 0, owner 0, mode 644
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    hours = sum(float(r["duration_s"]) for r in rows) / 3600
    print(f"{len(rows)} clips, {hours:.2f} h of audio, upload.tar {(out / 'upload.tar').stat().st_size / 1e3:.0f} kB "
          f"-> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["kathbath", "spring"])
    parser.add_argument("--name", required=True, help="subset name, e.g. kathbath-odia-test")
    parser.add_argument("--out-root", type=Path, default=REPO / "data" / "subsets")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "spring-inx-odia-r1",
                        help="where the SPRING-INX parquet files are kept")
    args = parser.parse_args()
    ci = colab_infer()
    rows, fetch = kathbath(ci) if args.source == "kathbath" else spring(ci, args.data_dir)
    write_subset(args.out_root / args.name, rows, fetch)


if __name__ == "__main__":
    main()
