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
  "max_new_tokens": 444,                       448 decoder positions minus the prompt (3 or 4 tokens; per model below)
  "models": [
    {"label": "whisper-small-zero-shot", "name": "openai/whisper-small", "revision": "COMMIT",
     "generate": {"task": "transcribe", "num_beams": 1}},
    {"label": "auro-whisper-cli-small-or", "name": "auro/whisper-cli-small-or",
     "generate": {"use_cache": true, "num_beams": 1}},
    {"label": "indicwhisper-odia", "name": "AI4Bharat odia_models.zip",
     "zip": {"url": "https://...", "size": BYTES, "files": [["MEMBER", "config.json", CRC32], ...]},
     "processor": "openai/whisper-medium", "processor_revision": "COMMIT",
     "generation_config": {"forced_decoder_ids": [[1, 50359], [2, 50363]], "task": null, "language": null},
     "generate": {"use_cache": true, "num_beams": 1}}
  ]
}

A model comes from the Hugging Face Hub ("name", optional "revision"), or from files in a remote zip ("zip": the zip's
size, then each file's member name, path in the model folder and CRC-32; "name" only labels it). "processor" loads the
feature extractor and tokenizer from another repo. "generation_config" sets attributes of the model's generation config
after loading. If work_dir holds fetch.json after unpacking (scripts/make_fetch_subset.py puts it in upload.tar), the
clips that clips.csv names are downloaded on the machine first: from a remote zip by HTTP Range requests, or from
parquet files; sizes, CRC-32s and sha256s in fetch.json must match, or the run stops.

"generate" holds extra arguments for model.generate. Always set num_beams, so that every model decodes the same way,
and max_new_tokens: 448 decoder positions minus that model's prompt (444 for stock Whisper with a language or task
token, 445 for a forced 3-token prompt, 447 for a prompt of <|startoftranscript|> alone), so no output is cut short.
Pass "task" or "language" only to stock Whisper: transformers applies a checkpoint's own forced_decoder_ids only when
neither is passed, and passing one that its generation config has no map for raises ValueError. Some checkpoints turn
the decoding cache off in their config (auro/whisper-cli-small-or does): pass "use_cache": true for those. Whisper has
no Odia language token ("or", "odia" and "oriya" raise ValueError), and a related language such as "hi" or "bn" in the
prompt still gives another script (the baselines got mostly Devanagari, even after a detected "bn"). So zero-shot Whisper
writes Odia speech in a non-Odia script: no word matches, so its WER is at least 100%, and its long, repetitive outputs
can push its CER well past 100%.

Writes, in out_dir: predictions.csv (model, clip, hypothesis, detected_language), rows added after each model;
run_info.json (config path, versions, GPU, timings, generation settings, errors); log.txt (progress). Exits with an
error if any model failed, after writing what the other models produced. Uses only packages Colab ships with.
detected_language comes from the "language" argument, else the checkpoint's forced language token, else a language
token the model generated itself, else Whisper's language detection (run outside the timed part), else stays empty. It
stays empty, with no detection, when the forced prompt has a task token where the language token goes: such a model
was trained without one.
transformers 4.48 and later strip the prompt tokens from generate's output, so the token is rarely in the output.

colab exec sends this file's text as one notebook cell and puts "import os" and one line per --env value in front of it.
So this file must not use "from __future__" imports (they must come first, so the cell would fail with a SyntaxError),
must not rely on __file__ (a cell has none), and stays ASCII-only (the CLI reads it with the locale's encoding).
tests/test_cv_and_scripts.py checks all three.
"""

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import platform
import re
import shutil
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_CONFIG = "/content/odia/infer_config.json"
LANG_TOKEN = re.compile(r"<\|([a-z]{2,3})\|>")
CONTROL_TOKEN = re.compile(r"<\|[^|<>\s]*\|>")
SAMPLE_RATE = 16000
HTTP_TRIES = 4
RETRY_WAIT_S = 5.0  # wait before the second try; it doubles each time
READ_AHEAD = 32 << 20  # a Range request fetches at least this many bytes, so zip members stored together share requests


def strip_control_tokens(text: str) -> tuple[str, int]:
    """Removes Whisper control tokens such as <|notimestamps|> that skip_special_tokens kept because the model's
    tokenizer does not mark them as special. Returns the text and the number of tokens removed."""
    clean, n = CONTROL_TOKEN.subn(" ", text)
    return (" ".join(clean.split()) if n else clean.strip()), n


def http_get(url: str, first: int | None = None, last: int | None = None):
    """Opens a GET request for url, or for its bytes first..last (both included)."""
    headers = {"User-Agent": "odia-asr-colab-infer"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)


def retried(fn):
    """fn(), tried up to HTTP_TRIES times while the network or the server fails; an HTTP 4xx answer is final."""
    for attempt in range(1, HTTP_TRIES + 1):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == HTTP_TRIES:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == HTTP_TRIES:
                raise
        time.sleep(RETRY_WAIT_S * 2 ** (attempt - 1))


def download(url: str, dest: Path, size: int, sha256: str) -> None:
    """Downloads url to dest; stops unless the size and the sha256 are the expected ones."""
    def get() -> str:
        digest, n = hashlib.sha256(), 0
        with http_get(url) as r, open(dest, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                n += len(chunk)
        if n != size:
            raise OSError(f"{url}: got {n} bytes, not {size}")  # cut short: try again
        return digest.hexdigest()

    got = retried(get)
    if got != sha256:
        raise SystemExit(f"{url} has sha256 {got}, not {sha256}: the file changed on the server")


class HttpRangeFile(io.RawIOBase):
    """A remote file, read with HTTP Range requests and seekable, so that zipfile can take a few members out of a large
    zip. A read outside the cached block fetches READ_AHEAD bytes (or more, if asked) from there on."""

    def __init__(self, url: str, read_ahead: int = READ_AHEAD):
        super().__init__()
        self.url, self.read_ahead, self.requests = url, read_ahead, 0
        self.block, self.size = self.fetch(0, 0)
        self.pos = self.block_start = 0

    def fetch(self, first: int, last: int) -> tuple[bytes, int]:
        """Bytes first..last and the size of the whole file."""
        def get():
            with http_get(self.url, first, last) as r:
                cr = r.headers.get("Content-Range", "")
                m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr.strip())
                if r.status != 206 or not m or int(m.group(1)) != first:  # never read a whole file by mistake
                    raise ValueError(f"{self.url} does not answer Range requests (HTTP {r.status}, Content-Range {cr!r})")
                data = r.read()
            if len(data) != int(m.group(2)) - first + 1:
                raise OSError(f"{self.url}: got {len(data)} bytes for {first}-{m.group(2)}")  # cut short: try again
            return data, int(m.group(3))

        self.requests += 1
        return retried(get)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        if pos < 0:
            raise ValueError(f"negative seek position {pos}")
        self.pos = pos
        return pos

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        if self.pos < self.block_start or self.pos + n > self.block_start + len(self.block):
            self.block, _ = self.fetch(self.pos, min(self.size, self.pos + max(n, self.read_ahead)) - 1)
            self.block_start = self.pos
        i = self.pos - self.block_start
        buffer[:n] = self.block[i:i + n]
        self.pos += n
        return n


def fetch_zip_files(spec: dict, dest: str | Path, log) -> dict:
    """Copies files out of a remote zip into dest. spec: {"url", "size", "files": [[member, path in dest, CRC-32], ...]}.
    Stops if the zip's size or a member's CRC-32 is not the one in spec: the archive changed on the server. zipfile
    checks each file's data against its CRC-32 too. Returns what run_info.json records."""
    t0 = time.time()
    raw = HttpRangeFile(spec["url"])
    if raw.size != spec["size"]:
        raise SystemExit(f"{spec['url']} is {raw.size} bytes, not {spec['size']}: it changed on the server")
    with zipfile.ZipFile(raw) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        missing = [f[0] for f in spec["files"] if f[0] not in infos]
        if missing:
            raise SystemExit(f"{spec['url']} lacks {len(missing)} of the files, e.g. {missing[:3]}")
        files = sorted(spec["files"], key=lambda f: infos[f[0]].header_offset)  # one pass through the archive
        for n, (member, path, crc) in enumerate(files, start=1):
            info = infos[member]
            if info.CRC != crc:
                raise SystemExit(f"{member} in {spec['url']} has CRC-32 {info.CRC}, not {crc}: it changed on the server")
            if Path(path).is_absolute() or ".." in Path(path).parts:
                raise SystemExit(f"{path}: a path in the zip spec must stay inside {dest}")
            target = Path(dest) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            if n % 500 == 0 or info.file_size > 1e8:
                log(f"fetched {n}/{len(files)} files from {spec['url']} ({info.file_size / 1e6:.0f} MB: {member})")
    return {"url": spec["url"], "files": len(files), "requests": raw.requests, "seconds": round(time.time() - t0, 1)}


def fetch_parquet_clips(spec: dict, dest: Path, wanted: set, log) -> dict:
    """Downloads parquet files and writes the audio of each row whose id + suffix is a wanted clip to dest/<clip>.
    spec: {"files": [{"url", "size", "sha256"}, ...], "id_column", "audio_column" (struct with "bytes"), "suffix"}."""
    import pyarrow.parquet as pq

    t0 = time.time()
    folder = dest.parent / "parquet"
    folder.mkdir(parents=True, exist_ok=True)
    written = set()
    for n, f in enumerate(spec["files"], start=1):
        path = folder / f"{n:03d}.parquet"
        download(f["url"], path, f["size"], f["sha256"])
        log(f"downloaded {f['url']} ({f['size'] / 1e6:.0f} MB, sha256 checked)")
        columns = [spec["id_column"], spec["audio_column"]]
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=100):
            ids = batch.column(spec["id_column"]).to_pylist()
            audio = batch.column(spec["audio_column"]).field("bytes").to_pylist()
            for uid, data in zip(ids, audio, strict=True):
                clip = uid + spec["suffix"]
                if clip not in wanted:
                    continue
                if clip in written:
                    raise SystemExit(f"{clip} is in the parquet files twice")
                (dest / clip).write_bytes(data)
                written.add(clip)
    return {"files": len(spec["files"]), "seconds": round(time.time() - t0, 1)}


def fetch_clips(work_dir: Path, clips: list[dict], log) -> dict | None:
    """If work_dir holds fetch.json, downloads the clips that clips.csv names into work_dir/clips/ on this machine.
    Returns what run_info.json records, or None without fetch.json."""
    path = work_dir / "fetch.json"
    if not path.exists():
        return None
    spec = json.loads(path.read_text(encoding="utf-8"))
    dest = work_dir / "clips"
    dest.mkdir(parents=True, exist_ok=True)
    wanted = {r["clip"] for r in clips}
    log(f"fetching {len(wanted)} clips on the machine ({spec['kind']})")
    if spec["kind"] == "zip":
        info = fetch_zip_files(spec, dest, log)
    elif spec["kind"] == "parquet":
        info = fetch_parquet_clips(spec, dest, wanted, log)
    else:
        raise SystemExit(f"fetch.json: unknown kind {spec['kind']!r}")
    missing = sorted(c for c in wanted if not (dest / c).is_file())
    if missing:
        raise SystemExit(f"{len(missing)} clips of clips.csv were not fetched, e.g. {missing[:3]}")
    log(f"fetched {len(wanted)} clips in {info['seconds']} s")
    return {"kind": spec["kind"], **info}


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


def forced_language(model, processor, gen: dict) -> str | None:
    """What forced_decoder_ids put in the prompt's language slot, if transformers will use them (only when neither task
    nor language is set): a language code such as "bn", "" for a task token there (a model trained without a language
    token), or None when nothing is forced there."""
    gc = model.generation_config
    if "task" in gen or "language" in gen or getattr(gc, "task", None) or getattr(gc, "language", None):
        return None
    for pair in getattr(gc, "forced_decoder_ids", None) or []:
        if pair[0] == 1 and pair[1] is not None:
            m = LANG_TOKEN.fullmatch(processor.tokenizer.convert_ids_to_tokens(int(pair[1])))
            return m.group(1) if m else ""
    return None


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
    fetched = fetch_clips(work_dir, clips, log)
    if fetched:
        info["fetch"] = fetched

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
        gen = {"max_new_tokens": int(cfg.get("max_new_tokens", 444)), **spec.get("generate", {})}
        record = {"label": label, "name": spec["name"], "generate": gen}
        model = None
        try:
            log(f"{label}: loading {spec['name']}")
            t0 = time.time()
            source = spec["name"]
            if "zip" in spec:  # a checkpoint that is not on the Hugging Face Hub
                source = str(work_dir / "models" / label)
                record["fetch"] = fetch_zip_files(spec["zip"], source, log)
            if "processor" in spec:
                processor = WhisperProcessor.from_pretrained(spec["processor"], revision=spec.get("processor_revision"))
            else:
                processor = WhisperProcessor.from_pretrained(source, revision=spec.get("revision"))
            model = WhisperForConditionalGeneration.from_pretrained(source, revision=spec.get("revision"))
            for key, value in spec.get("generation_config", {}).items():
                setattr(model.generation_config, key, value)
            if device == "cuda":
                model = model.half()
            model = model.to(device).eval()
            record["load_s"] = round(time.time() - t0, 1)
            record["generation_config"] = generation_settings(model)
            log(f"{label}: loaded in {record['load_s']} s")

            fixed = gen["language"] if gen.get("language") else forced_language(model, processor, gen)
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
                if fixed is not None:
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
