#!/usr/bin/env bash
# Count clips, hours, speakers and sentences in a Common Voice locale folder, and check
# that the official train/dev/test splits share no speakers or sentences.
# Usage: scripts/cv_stats.sh data/cv-corpus-27.0-2026-09-11/or
# Runs in Git Bash and in WSL bash. Needs only coreutils, grep and a POSIX awk.
set -euo pipefail

dir="${1:?usage: scripts/cv_stats.sh CV_LOCALE_DIR}"
here="$(cd "$(dirname "$0")" && pwd)"
for f in clip_durations.tsv train.tsv dev.tsv test.tsv validated.tsv invalidated.tsv other.tsv; do
  [ -f "$dir/$f" ] || { echo "missing $dir/$f" >&2; exit 1; }
done
[ -d "$dir/clips" ] || { echo "missing $dir/clips" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
ls "$dir/clips" > "$tmp/ondisk.txt"

export LC_ALL=C
awk -f "$here/cv_stats.awk" \
  role=dur "$dir/clip_durations.tsv" \
  role=disk "$tmp/ondisk.txt" \
  role=train "$dir/train.tsv" \
  role=dev "$dir/dev.tsv" \
  role=test "$dir/test.tsv" \
  role=validated "$dir/validated.tsv" \
  role=invalidated "$dir/invalidated.tsv" \
  role=other "$dir/other.tsv"

# What the clip text (column 4) contains, per file. grep -P needs a UTF-8 locale for code points.
count() { LC_ALL=C.UTF-8 grep -cP "$1" "$2" || true; }
echo
echo "| File | Latin letters | ASCII digits | Odia digits | Zero-width (non-)joiner | Degree sign | Full stop |"
echo "|---|---|---|---|---|---|---|"
for f in train dev test validated invalidated other; do
  tail -n +2 "$dir/$f.tsv" | cut -f4 | tr -d '\r' > "$tmp/text.txt"
  echo "| $f | $(count '[A-Za-z]' "$tmp/text.txt") | $(count '[0-9]' "$tmp/text.txt") | $(count '[\x{0B66}-\x{0B6F}]' "$tmp/text.txt") | $(count '[\x{200C}\x{200D}]' "$tmp/text.txt") | $(count '\x{00B0}' "$tmp/text.txt") | $(count '\.' "$tmp/text.txt") |"
done
echo "(clips whose text has at least one such character)"
