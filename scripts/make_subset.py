"""Pick a reproducible subset of Common Voice clips and pack it for upload to Colab.

Run in WSL from the repo root:
  uv run python scripts/make_subset.py --cv-dir data/cv-corpus-27.0-2026-09-11/or \
      --split test --n 50 --name cv27-test-50

Writes data/subsets/<name>/:
  manifest.csv  clip, sentence, duration_s, client_id, split  (stays on the laptop; score.py reads it)
  upload.tar    clips.csv (clip, duration_s) and clips/<clip>   (uploaded to Colab with the inference config)
Clips whose text has no Odia letter are left out first (Common Voice 27.0 has 22 such clips in other.tsv). The pick is
then the n clips with the smallest sha1("<seed>:<clip>"), so the same arguments give the same subset anywhere, and the
tar has fixed file metadata, so the same subset gives the same bytes.
"""

from __future__ import annotations

import argparse
import csv
import io
import tarfile
from pathlib import Path

from odia_asr.cv import pick, read_durations, read_split, with_odia_text

REPO = Path(__file__).resolve().parents[1]


def fixed_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-dir", required=True, type=Path, help="Common Voice locale folder, e.g. data/cv-corpus-27.0-2026-09-11/or")
    parser.add_argument("--split", required=True, help="train, dev, test, validated, invalidated or other")
    parser.add_argument("--n", required=True, type=int, help="number of clips")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True, help="subset name, e.g. cv27-test-50")
    parser.add_argument("--out-root", type=Path, default=REPO / "data" / "subsets")
    args = parser.parse_args()

    durations = read_durations(args.cv_dir)
    usable, dropped = with_odia_text(read_split(args.cv_dir, args.split))
    if dropped:
        print(f"left out {len(dropped)} clips whose text has no Odia letter")
    rows = pick(usable, args.n, args.seed)
    out = args.out_root / args.name
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clip", "sentence", "duration_s", "client_id", "split"])
        for r in rows:
            writer.writerow([r["path"], r["sentence"], f"{durations[r['path']]:.3f}", r["client_id"], args.split])

    clips_csv = io.StringIO()
    writer = csv.writer(clips_csv, lineterminator="\n")
    writer.writerow(["clip", "duration_s"])
    for r in rows:
        writer.writerow([r["path"], f"{durations[r['path']]:.3f}"])
    data = clips_csv.getvalue().encode("utf-8")

    with tarfile.open(out / "upload.tar", "w", format=tarfile.PAX_FORMAT) as tar:
        info = fixed_metadata(tarfile.TarInfo("clips.csv"))
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for r in rows:
            tar.add(args.cv_dir / "clips" / r["path"], arcname=f"clips/{r['path']}", filter=fixed_metadata)

    minutes = sum(durations[r["path"]] for r in rows) / 60
    speakers = len({r["client_id"] for r in rows})
    size_mb = (out / "upload.tar").stat().st_size / 1e6
    print(f"{len(rows)} clips, {minutes:.1f} min of audio, {speakers} speakers, upload.tar {size_mb:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
