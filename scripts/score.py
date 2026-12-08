"""Score predictions against references: WER and CER per model, with a first 95% bootstrap interval.

Run in WSL from the repo root:
  uv run python scripts/score.py --manifest data/subsets/cv27-test-50/manifest.csv \
      --predictions results/zero-shot-cv27-test-50/predictions.csv --out results/zero-shot-cv27-test-50 \
      --expect-models whisper-small-zero-shot,auro-whisper-cli-small-or

predictions.csv needs the columns model, clip and hypothesis (colab_infer.py writes them). Every model must have exactly
one prediction for every clip of the manifest. Everything is checked and scored before anything is written.
Writes <out>/scores.csv (one row per model and clip, with the normalised reference text and the speaker hash: keep it
out of git) and <out>/summary.md, and prints the summary.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from odia_asr.scoring import bootstrap_ci, cer, score_clip, wer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expect-models", default="", help="comma-separated labels that must all be present")
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8", newline="") as f:
        refs = {row["clip"]: row for row in csv.DictReader(f)}
    hyps: dict[str, dict[str, dict[str, str]]] = {}
    with open(args.predictions, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            model, clip = row["model"], row["clip"]
            if clip not in refs:
                raise SystemExit(f"{model}: prediction for a clip that is not in the manifest: {clip}")
            if clip in hyps.setdefault(model, {}):
                raise SystemExit(f"{model}: two predictions for {clip}")
            hyps[model][clip] = row
    if not hyps:
        raise SystemExit(f"no predictions in {args.predictions}")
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

    summary = [
        f"Manifest: {args.manifest.as_posix()} ({len(refs)} clips). Predictions: {args.predictions.as_posix()}.",
        "",
        "| Model | Clips | WER % | 95% CI | CER % | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for model, rows in scored.items():
        scores = [s for _, _, s in rows]
        w_lo, w_hi = bootstrap_ci(scores, wer, args.resamples)
        c_lo, c_hi = bootstrap_ci(scores, cer, args.resamples)
        summary.append(
            f"| {model} | {len(scores)} | {100 * wer(scores):.1f} | {100 * w_lo:.1f}-{100 * w_hi:.1f} "
            f"| {100 * cer(scores):.1f} | {100 * c_lo:.1f}-{100 * c_hi:.1f} |"
        )
    summary += ["", "Text normalised as in docs/normalization.md. Intervals resample clips, not speakers."]

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "scores.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "model", "clip", "client_id", "duration_s", "detected_language", "ref_norm", "hyp_norm",
            "ref_words", "word_sub", "word_del", "word_ins", "ref_chars", "char_errors",
        ])
        for model, rows in scored.items():
            for clip, pred, s in rows:
                ref = refs[clip]
                writer.writerow([
                    model, clip, ref["client_id"], ref["duration_s"], pred.get("detected_language", ""), s.ref, s.hyp,
                    s.ref_words, s.word_sub, s.word_del, s.word_ins, s.ref_chars, s.char_errors,
                ])
    (args.out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
