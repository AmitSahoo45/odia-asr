"""Score predictions against references: WER and CER per model, with 95% bootstrap intervals, and a second WER after
Whisper's BasicTextNormalizer (only for comparing with published numbers that used it).

Run in WSL from the repo root:
  uv run python scripts/score.py --manifest data/subsets/cv27-test-50/manifest.csv \
      --predictions results/zero-shot-cv27-test-50/predictions.csv --out results/zero-shot-cv27-test-50 \
      --expect-models whisper-small-zero-shot,auro-whisper-cli-small-or

predictions.csv needs the columns model, clip and hypothesis (colab_infer.py writes them); more than one file can be
given. Every model must have exactly one prediction for every clip of the manifest. Everything is checked and scored
before anything is written. The intervals resample speakers (the manifest's client_id) with all their clips; a clip
without a speaker ID counts as a speaker of its own, so a set without any resamples clips. --without-digits adds a
second table: only the clips whose reference has no digit (any script).
Writes <out>/scores.csv (one row per model and clip, with the normalised reference text and the speaker hash: keep it
out of git) and <out>/summary.md, and prints the summary.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from odia_asr.scoring import bootstrap_ci_by_group, cer, score_clip, wer, wer_basic


def has_digit(text: str) -> bool:
    """True if text has a decimal digit of any script (0-9, Odia digits, ...)."""
    return any(ch.isdecimal() for ch in text)


def table(scored: dict, refs: dict, clips: set, resamples: int) -> list[str]:
    """Markdown rows: WER, CER and their intervals per model, over the given clips."""
    lines = [
        "| Model | Clips | WER % | 95% CI | CER % | 95% CI | WER % after Whisper's BasicTextNormalizer |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, rows in scored.items():
        kept = [(clip, s) for clip, _, s in rows if clip in clips]
        scores = [s for _, s in kept]
        groups = [refs[clip]["client_id"] for clip, _ in kept]
        w_lo, w_hi = bootstrap_ci_by_group(scores, groups, wer, resamples)
        c_lo, c_hi = bootstrap_ci_by_group(scores, groups, cer, resamples)
        lines.append(
            f"| {model} | {len(scores)} | {100 * wer(scores):.1f} | {100 * w_lo:.1f}-{100 * w_hi:.1f} "
            f"| {100 * cer(scores):.1f} | {100 * c_lo:.1f}-{100 * c_hi:.1f} | {100 * wer_basic(scores):.1f} |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expect-models", default="", help="comma-separated labels that must all be present")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--without-digits", action="store_true",
                        help="also score only the clips whose reference has no digit")
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8", newline="") as f:
        refs = {row["clip"]: row for row in csv.DictReader(f)}
    hyps: dict[str, dict[str, dict[str, str]]] = {}
    for path in args.predictions:
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                model, clip = row["model"], row["clip"]
                if clip not in refs:
                    raise SystemExit(f"{model}: prediction for a clip that is not in the manifest: {clip}")
                if clip in hyps.setdefault(model, {}):
                    raise SystemExit(f"{model}: two predictions for {clip}")
                hyps[model][clip] = row
    if not hyps:
        raise SystemExit(f"no predictions in {', '.join(p.as_posix() for p in args.predictions)}")
    expected = [m for m in args.expect_models.split(",") if m]
    absent = [m for m in expected if m not in hyps]
    if absent:
        raise SystemExit(f"no predictions for: {', '.join(absent)}")

    scored = {}
    for model, by_clip in hyps.items():
        missing = sorted(set(refs) - set(by_clip))
        if missing:
            raise SystemExit(f"{model}: no prediction for {len(missing)} clips, e.g. {missing[:3]}")
        scored[model] = [(clip, by_clip[clip], score_clip(ref["sentence"], by_clip[clip]["hypothesis"]))
                         for clip, ref in refs.items()]

    with_id = [r["client_id"] for r in refs.values() if r.get("client_id")]
    if len(with_id) == len(refs):
        resampled = f"Intervals resample the {len(set(with_id))} speakers, each with all their clips."
    elif not with_id:
        resampled = "Intervals resample clips: this set has no speaker IDs."
    else:
        resampled = (f"Intervals resample speakers ({len(set(with_id))} known, for {len(with_id)} clips); each of the "
                     f"other {len(refs) - len(with_id)} clips counts as a speaker of its own.")
    predictions = ", ".join(p.as_posix() for p in args.predictions)
    summary = [f"Manifest: {args.manifest.as_posix()} ({len(refs)} clips). Predictions: {predictions}.", ""]
    summary += table(scored, refs, set(refs), args.resamples)
    if args.without_digits:
        clean = {clip for clip, ref in refs.items() if not has_digit(ref["sentence"])}
        summary += ["", f"Only the {len(clean)} clips whose reference has no digit (left out: {len(refs) - len(clean)}):",
                    ""]
        summary += table(scored, refs, clean, args.resamples)
    summary += [
        "",
        f"WER and CER: text normalised as in docs/normalization.md (the main metric). {resampled} Last column: text "
        "normalised with transformers' Whisper BasicTextNormalizer, as the Whisper fine-tuning scripts do with "
        "--do_normalize_eval. It turns Odia vowel signs into spaces and splits words, so compare it only with numbers "
        "measured the same way on the same clips.",
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "scores.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "model", "clip", "client_id", "duration_s", "detected_language", "ref_norm", "hyp_norm",
            "ref_words", "word_sub", "word_del", "word_ins", "ref_chars", "char_errors",
            "basic_ref_words", "basic_word_errors",
        ])
        for model, rows in scored.items():
            for clip, pred, s in rows:
                ref = refs[clip]
                writer.writerow([
                    model, clip, ref["client_id"], ref["duration_s"], pred.get("detected_language", ""), s.ref, s.hyp,
                    s.ref_words, s.word_sub, s.word_del, s.word_ins, s.ref_chars, s.char_errors,
                    s.basic_ref_words, s.basic_word_errors,
                ])
    (args.out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
