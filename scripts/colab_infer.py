"""Transcribe a set of clips with one or more Whisper models. Runs on the Colab GPU machine.

Run it from WSL with a long idle timeout (colab exec gives up after 30 s without output by default, while the job keeps
running on the machine):
  colab exec -s NAME --timeout 1800 --env ODIA_INFER_CONFIG=/content/odia/infer_config.json -f scripts/colab_infer.py
or on the machine itself: python colab_infer.py --config /content/odia/infer_config.json
scripts/colab_infer_job.sh runs a whole job from WSL: machine, uploads, this script, downloads, stop.

If $ODIA_MAX_SECONDS is set, the script ends its own process (the notebook kernel) with exit code 124 after that many
seconds. colab_infer_job.sh sets it to 2 minutes past the job's time limit, so that a run cannot keep the machine busy
after the job script has died; Colab then ends the idle machine.

The config path comes from --config, else $ODIA_INFER_CONFIG, else /content/odia/infer_config.json. Example config:
{
  "upload_tar": "/content/odia/upload.tar",   optional: unpacked into work_dir first (clips.csv and clips/)
  "work_dir": "/content/odia/data",
  "out_dir": "/content/odia/out/zero-shot",   must not already hold a predictions.csv: one folder per run
  "batch_size": 16,
  "max_new_tokens": 400,                       at most 444: Whisper allows 448 tokens including a 4-token prompt
  "models": [
    {"label": "whisper-small-zero-shot", "name": "openai/whisper-small",
     "generate": {"task": "transcribe", "num_beams": 1}},
    {"label": "auro-whisper-cli-small-or", "name": "auro/whisper-cli-small-or",
     "generate": {"use_cache": true, "num_beams": 1}}
  ]
}

"generate" holds extra arguments for model.generate. Always set num_beams, so that every model decodes the same way.
Pass "task" or "language" only to stock Whisper: transformers applies a checkpoint's own forced_decoder_ids only when
neither is passed, and passing one that its generation config has no map for raises ValueError. Some checkpoints turn
the decoding cache off in their config (auro/whisper-cli-small-or does): pass "use_cache": true for those. Whisper has
no Odia language token ("or", "odia" and "oriya" raise ValueError), and forcing a related language such as "hi" or "bn"
forces that script. So zero-shot Whisper writes Odia speech in another language's script: its WER is at least 100% by
construction and its CER is close to 100%.

Writes, in out_dir: predictions.csv (model, clip, hypothesis, detected_language), rows added after each model;
run_info.json (config path, versions, GPU, timings, generation settings, errors); log.txt (progress). Exits with an
error if any model failed, after writing what the other models produced. Uses only packages Colab ships with.
detected_language comes from the "language" argument, else the checkpoint's forced language token, else a language
token the model generated itself, else Whisper's language detection (run outside the timed part), else stays empty.
transformers 4.48 and later strip the prompt tokens from generate's output, so the token is rarely in the output.

colab exec sends this file's text as one notebook cell and puts "import os" and one line per --env value in front of it.
So this file must not use "from __future__" imports (they must come first, so the cell would fail with a SyntaxError),
must not rely on __file__ (a cell has none), and stays ASCII-only (the CLI reads it with the locale's encoding).
tests/test_cv_and_scripts.py checks all three.
"""

import argparse
import csv
import json
import os
import platform
import re
import tarfile
import threading
import time
import traceback
from pathlib import Path

DEFAULT_CONFIG = "/content/odia/infer_config.json"
LANG_TOKEN = re.compile(r"<\|([a-z]{2,3})\|>")
CONTROL_TOKEN = re.compile(r"<\|[^|<>\s]*\|>")
SAMPLE_RATE = 16000


def strip_control_tokens(text: str) -> tuple[str, int]:
    """Removes Whisper control tokens such as <|notimestamps|> that skip_special_tokens kept because the model's
    tokenizer does not mark them as special. Returns the text and the number of tokens removed."""
    clean, n = CONTROL_TOKEN.subn(" ", text)
    return (" ".join(clean.split()) if n else clean.strip()), n


def config_path() -> str:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    args, _ = parser.parse_known_args()  # ignores the arguments a notebook kernel was started with
    return args.config or os.environ.get("ODIA_INFER_CONFIG") or DEFAULT_CONFIG


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def lang_code(token: str) -> str:
    m = LANG_TOKEN.fullmatch(token)
    return m.group(1) if m else token


def forced_language(model, processor, gen: dict) -> str:
    """The language token a checkpoint forces through forced_decoder_ids, if transformers will use it."""
    if "task" in gen or "language" in gen:
        return ""
    for pair in getattr(model.generation_config, "forced_decoder_ids", None) or []:
        if pair[0] == 1 and pair[1] is not None:
            return lang_code(processor.tokenizer.convert_ids_to_tokens(int(pair[1])))
    return ""


def detect_languages(model, processor, features) -> list[str]:
    """Whisper's own language guess per clip; empty strings if the checkpoint cannot detect languages."""
    import torch

    if not getattr(model.generation_config, "lang_to_id", None):
        return [""] * features.shape[0]
    try:
        with torch.inference_mode():
            ids = model.detect_language(input_features=features)
        return [lang_code(t) for t in processor.tokenizer.convert_ids_to_tokens(ids.reshape(-1).tolist())]
    except Exception:  # transformers without detect_language: leave the column empty
        return [""] * features.shape[0]


def generation_settings(model) -> dict:
    gc = model.generation_config
    forced = getattr(gc, "forced_decoder_ids", None)
    return {
        "forced_decoder_ids": [list(p) for p in forced] if forced else None,
        "language": getattr(gc, "language", None),
        "task": getattr(gc, "task", None),
        "has_lang_to_id": bool(getattr(gc, "lang_to_id", None)),
        "has_task_to_id": bool(getattr(gc, "task_to_id", None)),
    }


def start_time_limit():
    """Ends this process with exit code 124 after $ODIA_MAX_SECONDS seconds. Returns the timer, or None if unset."""
    limit = os.environ.get("ODIA_MAX_SECONDS")
    if not limit:
        return None
    timer = threading.Timer(float(limit), os._exit, (124,))
    timer.daemon = True
    timer.start()
    return timer


def main() -> None:
    timer = start_time_limit()  # before the slow imports, so that the limit covers them too
    try:
        transcribe()
    finally:
        if timer is not None:
            timer.cancel()


def transcribe() -> None:
    path = config_path()
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    work_dir = Path(cfg.get("work_dir", "/content/odia/data"))
    out_dir = Path(cfg.get("out_dir", "/content/odia/out"))
    predictions = out_dir / "predictions.csv"
    if predictions.exists():
        raise SystemExit(f"{predictions} already exists: give this run its own out_dir")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "log.txt")
    log(f"config {path}; importing torch and transformers")

    import librosa
    import torch
    import transformers
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = {
        "config_path": path,
        "config": cfg,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "librosa": librosa.__version__,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "models": [],
    }
    log(f"device {info['device']}, python {info['python']}, torch {info['torch']}, transformers {info['transformers']}")

    if cfg.get("upload_tar"):
        with tarfile.open(cfg["upload_tar"]) as tar:
            tar.extractall(work_dir, filter="data")
        log(f"unpacked {cfg['upload_tar']} into {work_dir}")
    with open(work_dir / "clips.csv", encoding="utf-8", newline="") as f:
        clips = sorted(csv.DictReader(f), key=lambda r: float(r["duration_s"]))

    started = time.time()
    audio = {}
    for n, r in enumerate(clips, start=1):
        audio[r["clip"]], _ = librosa.load(work_dir / "clips" / r["clip"], sr=SAMPLE_RATE, mono=True)
        if n % 50 == 0:
            log(f"decoded {n}/{len(clips)} clips")
    audio_s = sum(len(a) for a in audio.values()) / SAMPLE_RATE
    info["audio_load_s"] = round(time.time() - started, 1)
    info["audio_minutes"] = round(audio_s / 60, 2)
    log(f"decoded {len(audio)} clips, {audio_s / 60:.1f} min of audio, in {info['audio_load_s']} s")

    with open(predictions, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(["model", "clip", "hypothesis", "detected_language"])

    batch_size = int(cfg.get("batch_size", 16))
    for spec in cfg["models"]:
        label = spec.get("label", spec["name"])
        gen = {"max_new_tokens": int(cfg.get("max_new_tokens", 400)), **spec.get("generate", {})}
        record = {"label": label, "name": spec["name"], "generate": gen}
        model = None
        try:
            log(f"{label}: loading {spec['name']}")
            t0 = time.time()
            processor = WhisperProcessor.from_pretrained(spec["name"])
            model = WhisperForConditionalGeneration.from_pretrained(spec["name"])
            if device == "cuda":
                model = model.half()
            model = model.to(device).eval()
            record["load_s"] = round(time.time() - t0, 1)
            record["generation_config"] = generation_settings(model)
            log(f"{label}: loaded in {record['load_s']} s")

            fixed = gen.get("language") or forced_language(model, processor, gen)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            rows, infer_s, removed = [], 0.0, 0
            for i in range(0, len(clips), batch_size):
                batch = clips[i:i + batch_size]
                tb = time.time()
                features = processor.feature_extractor(
                    [audio[r["clip"]] for r in batch], sampling_rate=SAMPLE_RATE, return_tensors="pt"
                ).input_features.to(device=device, dtype=model.dtype)
                with torch.inference_mode():
                    ids = model.generate(input_features=features, **gen)
                infer_s += time.time() - tb
                texts = processor.batch_decode(ids, skip_special_tokens=True)
                if fixed:
                    langs = [fixed] * len(batch)
                else:
                    langs = [m.group(1) if (m := LANG_TOKEN.search(full)) else ""
                             for full in processor.batch_decode(ids, skip_special_tokens=False)]
                    if not all(langs):
                        langs = detect_languages(model, processor, features)
                for r, text, lang in zip(batch, texts, langs, strict=True):
                    text, n = strip_control_tokens(text)
                    removed += n
                    rows.append([label, r["clip"], text, lang])
                log(f"{label}: {min(i + batch_size, len(clips))}/{len(clips)} clips")
            record["control_tokens_removed"] = removed
            if removed:
                log(f"{label}: removed {removed} Whisper control tokens (such as <|notimestamps|>) from the text")
            record["infer_s"] = round(infer_s, 1)
            record["real_time_factor"] = round(infer_s / audio_s, 4)
            if device == "cuda":
                record["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            with open(predictions, "a", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
            log(f"{label}: done, {record['infer_s']} s of feature extraction and decoding")
        except Exception:  # record what broke and go on with the next model
            record["error"] = traceback.format_exc()
            log(f"{label}: FAILED\n{record['error']}")
        finally:
            model = None
            if device == "cuda":
                torch.cuda.empty_cache()
        info["models"].append(record)
        with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

    failed = [m["label"] for m in info["models"] if "error" in m]
    if failed:
        raise SystemExit(f"models failed: {', '.join(failed)}; see {out_dir / 'run_info.json'}")
    log(f"all done; outputs in {out_dir}")


if __name__ == "__main__":
    main()
