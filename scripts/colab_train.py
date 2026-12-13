"""Fine-tune Whisper on Odia on the Colab GPU machine (approach A), then transcribe the test sets with the new model
and with the baseline models.

scripts/colab_train_job.sh runs this file, for example:
  bash -l scripts/colab_train_job.sh train-a1 configs/train-a1.json G4,A100,L4 odia-train
The job uploads the bundle that scripts/make_train_set.py packs (data/subsets/NAME/upload.tar) and the config, runs
this file with colab exec, copies each model snapshot listed in out_dir/snapshot.sha256 while the run goes on, and at
the end downloads log.txt, predictions.csv, run_info.json and every file listed in out_dir/outputs.sha256.

Steps:
 1. Unpack the bundle into work_dir; import colab_infer.py and odia_asr/normalize.py from its code/ folder.
 2. Decode the Common Voice clips with librosa (as colab_infer.py does), in one thread per CPU; take the
    SPRING-INX parquet files that spring.json pins (sha256 checked) from PREFETCH_DIR, where colab_train_job.sh has
    them fetched during the upload, or fetch them here; read their WAV audio. All audio stays in
    memory as 16-bit samples.
 3. Leave out training clips: those spring.json lists (labels that do not fit, an ID also in validation), clips over
    max_audio_s, labels over max_text_tokens, text that normalises to nothing. Labels are never cut short. Dev: the
    bundle's Common Voice dev clips (held-out speakers) and dev_spring_clips SPRING-INX validation clips that pass the
    same rules.
 4. Batch size: the smallest of batch_candidates whose training speed (forward and backward, clips per second) is at
    least batch_threshold of the fastest one, measured on the GPU first (the weights do not change), and whose peak
    memory, with AdamW's state added, stays under batch_mem_share of the GPU's. With effective_batch set, each
    optimizer step takes effective_batch clips whatever the batch size: the gradients of effective_batch / batch
    size batches are added up first (every candidate must divide it). Otherwise grad_accum batches make a step.
 5. Fine-tune all weights for `epochs` epochs. Decoder input <|startoftranscript|><|transcribe|><|notimestamps|> +
    text, targets text + <|endoftext|>; no language token, and no loss on the two prompt tokens. Text: NFC, whitespace
    runs as one space, no leading space (for Odia a leading space is token 220, which generate suppresses as the first
    token), otherwise as transcribed. AdamW, linear warm-up over warmup_fraction of the steps and linear decay to 0,
    gradient clipping, SpecAugment; bf16 autocast on GPUs of compute capability 8 or more (L4, A100, G4), fp16
    autocast with loss scaling on older ones (T4). Log-mel features are made on the GPU (checked against
    WhisperFeatureExtractor), so the loader threads only pad arrays.
 6. Fail early: at step first_eval_step, a dev transcription and a snapshot; then the speed is measured and the
    finish time projected (training, our model on the test sets, the baselines). If the projection passes the time
    limit ($ODIA_MAX_SECONDS), training is shortened to fit, and run_info.json says so.
 7. Greedy dev transcription every eval_every_epochs; the weights with the lowest mean of the Common Voice and
    SPRING-INX dev WERs are kept (float16, in CPU memory). Every snapshot_every_minutes: the current weights as
    snapshot-STEP.tar.partNNN, listed in snapshot.sha256. When training ends, the kept weights as one more snapshot
    (or the one taken at their step listed again), so that the job copies them while the test sets run.
 8. The kept weights as a Hugging Face model folder (float16 model.safetensors, config, generation config with
    forced_decoder_ids [[1, 50359], [2, 50363]] and no task or language, processor), checked by loading it back (the
    weights, and the prompt that generate makes from the saved generation config alone), packed as
    model.tar.partNNN (16 MiB parts) and listed in outputs.sha256 before any test set runs.
 9. Each test set, transcribed by colab_infer.transcribe with the saved model, greedy, max_new_tokens 445 (448
    decoder positions minus the 3 prompt tokens); then the "baselines" models on each test set, each with its own
    max_new_tokens, while time is left. Test clips are never left out.

Config (JSON; path from --config, else $ODIA_INFER_CONFIG, else /content/odia/infer_config.json): the keys of DEFAULTS
below, plus "upload_tar" and "out_dir" (/content/odia/out/RUN), "label" (the model's name in predictions.csv) and
"base_revision". The model to start from is base_model on the Hugging Face Hub, or, with base_zip (a colab_infer.py
zip spec), files fetched from a remote zip while the audio is read; base_model then only names it, and "processor"
names the Hub repo of its feature extractor and tokenizer. "limit_minutes" and "reserve_minutes" are for
colab_train_job.sh, which turns them into $ODIA_MAX_SECONDS. If $ODIA_MAX_SECONDS is set, the process ends itself with
exit code 124 after that many seconds, and the plan keeps the whole run inside that time less 2 minutes.

Writes in out_dir: log.txt; run_info.json; predictions.csv (header first, then the rows of every test set for every
model); predictions-SUBSET.csv (our model) and predictions-baselines-SUBSET.csv; train_log.csv; dev_predictions.csv;
train_items.csv.gz (every clip: use or reason left out); model.tar.partNNN; outputs.sha256 (sha256sum format). Ends
with "all done; outputs in OUT_DIR" in log.txt only if every step, every test set and every baseline worked.

As colab_infer.py, this file is sent as one notebook cell: no "from __future__" import, no __file__, ASCII only
(tests/test_cv_and_scripts.py checks all three).
"""

import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import unicodedata
import urllib.error
import wave
from collections import deque
from pathlib import Path

DEFAULT_CONFIG = "/content/odia/infer_config.json"
PREFETCH_DIR = "/content/odia/prefetch"  # where colab_train_job.sh has the SPRING-INX files fetched during the upload
BASE_DIR = Path("/content/odia/models/base")  # the starting checkpoint, when it comes from base_zip
SAMPLE_RATE = 16000
SOT, TRANSCRIBE, NOTIMESTAMPS, EOT = 50258, 50359, 50363, 50257
PROMPT = [SOT, TRANSCRIBE, NOTIMESTAMPS]
FORCED_DECODER_IDS = [[1, TRANSCRIBE], [2, NOTIMESTAMPS]]
MAX_TARGET_POSITIONS = 448
MAX_TEXT_TOKENS = MAX_TARGET_POSITIONS - len(PROMPT)  # 445: a label of n text tokens takes n + 3 decoder positions
IGNORE = -100
PART_BYTES = 16 << 20
TIED_KEY = "proj_out.weight"  # the output layer shares the decoder's token embeddings; saved once, as Hub models are

DEFAULTS = {
    "work_dir": "/content/odia/data",
    "label": "whisper-small-odia",
    "base_model": "openai/whisper-small",
    "base_revision": None,
    "base_zip": None,  # {"url", "size", "files"}: the starting checkpoint from a remote zip, not from the Hub
    "processor": None,  # Hub repo of the feature extractor and tokenizer (default: base_model)
    "processor_revision": None,
    "epochs": 5,
    "batch_candidates": [16, 32, 64],  # at most 64: with 96, 5 epochs are too few steps for a language new to Whisper
    "batch_threshold": 0.9,  # the smallest batch whose clips/s reach this share of the fastest candidate's
    "batch_mem_share": 0.85,  # and whose sweep peak memory plus AdamW state stays under this share of the GPU
    "effective_batch": None,  # clips per optimizer step, whatever the batch size (gradient accumulation)
    "grad_accum": 1,  # batches per optimizer step when effective_batch is not set
    "lr": 2e-5,
    "warmup_fraction": 0.1,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "first_eval_step": 10,  # fail early: a dev transcription and a snapshot at this step
    "measure_steps": 50,  # then time this many steps to project the finish time
    "eval_every_epochs": 0.5,
    "snapshot_every_minutes": 30,
    "keep_snapshots": 1,
    "dev_spring_clips": 150,
    "fleurs_dev": None,
    "kathbath_train": None,
    "max_audio_s": 30.0,
    "max_text_tokens": MAX_TEXT_TOKENS,
    "spec_augment": {"mask_time_prob": 0.05, "mask_time_length": 10, "mask_feature_prob": 0.05,
                     "mask_feature_length": 10},
    "eval_batch_size": "auto",  # 64 on GPUs with 40 GB or more, else 32
    "test_batch_size": "auto",
    "max_new_tokens": MAX_TEXT_TOKENS,
    "loader_threads": "auto",  # half the CPUs, from 2 to 8
    "spring_train_limit": None,  # keep only this many SPRING-INX training clips (trial runs)
    "test_limit": None,  # transcribe only the first N clips of each test set (trial runs)
    "baselines": [],  # colab_infer.py model specs, each with its own generate.max_new_tokens and a speed_factor
    # planning the time after training: saving and checking the model, fetching the test sets, loading a model for
    # one test set, fetching a checkpoint from a zip, and a safety factor on the whole
    "export_s": 120,
    "test_fetch_s": 120,
    "per_run_s": 30,
    "zip_fetch_s": 420,  # the IndicWhisper checkpoint took 5 to 6 min to fetch on a T4 machine (9 Dec)
    "post_margin": 1.2,
    "seed": 0,
}


# ---- helpers without torch (tests/test_cv_and_scripts.py runs them) ----

def label_text(text: str) -> str:
    """The text a label is made of: Unicode NFC, runs of whitespace as one space, no space at either end."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def label_ids(text_ids):
    """(decoder input, targets) for one clip. In: the prompt and the text; out: the text and <|endoftext|>. The two
    targets for the prompt tokens after <|startoftranscript|> are IGNORE."""
    dec_in = PROMPT + list(text_ids)
    targets = [IGNORE] * (len(PROMPT) - 1) + list(text_ids) + [EOT]
    if len(dec_in) > MAX_TARGET_POSITIONS:
        raise ValueError(f"a label of {len(text_ids)} text tokens does not fit in {MAX_TARGET_POSITIONS} positions")
    return dec_in, targets


def pad(seqs, value):
    width = max(len(s) for s in seqs)
    return [list(s) + [value] * (width - len(s)) for s in seqs]


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_error_rate(pairs, normalize) -> dict:
    """WER over (reference, hypothesis) pairs after normalize, summed over clips as scripts/score.py does."""
    words = errors = 0
    for ref, hyp in pairs:
        r, h = normalize(ref).split(), normalize(hyp).split()
        words += len(r)
        errors += edit_distance(r, h)
    return {"wer": errors / words if words else None, "ref_words": words, "word_errors": errors, "clips": len(pairs)}


def hash_order(keys, seed) -> list:
    """keys in a fixed pseudo-random order: by sha1("<seed>:<key>")."""
    return sorted(keys, key=lambda k: hashlib.sha1(f"{seed}:{k}".encode("utf-8")).hexdigest())


KATHBATH_NAME = re.compile(r"\d+-(\d+)-[a-z]\.(?:wav|m4a)")


def has_digit(text: str) -> bool:
    return any(ch.isdecimal() for ch in text)


def has_latin(text: str) -> bool:
    return any("LATIN" in unicodedata.name(ch, "") for ch in text)


def fleurs_drop_reason(text: str, n_samples: int, n_tokens: int, normalize, max_audio_s: float = 30.0,
                       max_text_tokens: int = MAX_TEXT_TOKENS):
    """Reason to drop a FLEURS dev clip, or None to keep it (matches colab_snapshot_eval.py)."""
    if n_samples > int(max_audio_s * SAMPLE_RATE):
        return f"over {max_audio_s:g} s"
    if has_digit(text):
        return "has digit"
    if has_latin(text):
        return "has Latin letter"
    if n_tokens > max_text_tokens:
        return f"label over {max_text_tokens} text tokens"
    if not normalize(text):
        return "no text after normalisation"
    return None


def kathbath_speaker(clip: str) -> str:
    """'kathbath-<speaker>' from a Kathbath filename (<utt>-<speaker>-<m/f>.wav|.m4a), or ''."""
    m = KATHBATH_NAME.fullmatch(clip)
    return f"kathbath-{m.group(1)}" if m else ""


def verify_tar_header(block: bytes):
    """Validates a 512-byte POSIX/GNU tar header including its checksum. Returns (name, size, typeflag) or None."""
    if len(block) != 512 or block == b"\x00" * 512:
        return None
    if block[257:262] != b"ustar":
        return None
    chk_raw = block[148:156].rstrip(b"\x00 ").lstrip(b" ")
    if not chk_raw:
        return None
    try:
        stored = int(chk_raw, 8)
    except ValueError:
        return None
    calc = sum(block[:148]) + 8 * 32 + sum(block[156:])
    if stored != calc:
        return None
    if block[124] & 0x80:
        size = int.from_bytes(bytes([block[124] & 0x7F]) + block[125:136], "big")
    else:
        sz_raw = block[124:136].rstrip(b"\x00 ").lstrip(b" ")
        if not sz_raw:
            size = 0
        else:
            try:
                size = int(sz_raw, 8)
            except ValueError:
                return None
    name = block[0:100].split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
    prefix = block[345:500].split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
    if prefix:
        name = f"{prefix}/{name}"
    typeflag = chr(block[156])
    return name, size, typeflag


def mp4_duration_s(data: bytes):
    """Duration in seconds from an MP4/M4A moov->mvhd atom, or None if not found."""
    def iter_boxes(buf: bytes, start: int, end: int):
        pos = start
        while pos + 8 <= end:
            size = struct.unpack(">I", buf[pos:pos + 4])[0]
            btype = buf[pos + 4:pos + 8]
            hdr = 8
            if size == 1:
                if pos + 16 > end:
                    break
                size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
                hdr = 16
            elif size == 0:
                size = end - pos
            if size < hdr or pos + size > end:
                break
            yield btype, pos + hdr, pos + size
            pos += size

    for btype, start, end in iter_boxes(data, 0, len(data)):
        if btype == b"moov":
            for stype, sstart, send in iter_boxes(data, start, end):
                if stype == b"mvhd":
                    if sstart + 20 > send:
                        return None
                    ver = data[sstart]
                    if ver == 0 and sstart + 20 <= send:
                        timescale, dur = struct.unpack(">II", data[sstart + 12:sstart + 20])
                    elif ver == 1 and sstart + 32 <= send:
                        timescale, dur = struct.unpack(">IQ", data[sstart + 20:sstart + 32])
                    else:
                        return None
                    return dur / timescale if timescale > 0 else None
    return None


def sample_balanced_by_speaker(items_by_speaker: dict, target_hours: float, seed: int) -> list:
    """Deterministically samples ~target_hours balanced across speakers via water-filling + round-robin top-up.
    Each item dict must hold 'id' and 'duration_s'."""
    target_s = float(target_hours) * 3600.0
    speakers = sorted(spk for spk, lst in items_by_speaker.items() if lst)
    if not speakers or target_s <= 0:
        return []
    ordered = {}
    avail = {}
    for spk in speakers:
        by_id = {it["id"]: it for it in items_by_speaker[spk]}
        ordered[spk] = [by_id[cid] for cid in hash_order(list(by_id), seed)]
        avail[spk] = sum(float(it["duration_s"]) for it in ordered[spk])
    if sum(avail.values()) <= target_s:
        return [it for spk in speakers for it in ordered[spk]]
    # Water-filling: find cap_s such that sum(min(avail[s], cap_s)) == target_s
    rem_s = target_s
    rem_spks = sorted(speakers, key=lambda s: avail[s])
    cap_s = target_s / len(rem_spks)
    for idx, spk in enumerate(rem_spks):
        share = rem_s / (len(rem_spks) - idx)
        if avail[spk] <= share:
            rem_s -= avail[spk]
        else:
            cap_s = share
            break
    picked = {spk: [] for spk in speakers}
    picked_s = {spk: 0.0 for spk in speakers}
    next_idx = {spk: 0 for spk in speakers}
    for spk in speakers:
        lst = ordered[spk]
        i = 0
        while i < len(lst) and picked_s[spk] + float(lst[i]["duration_s"]) <= cap_s:
            picked[spk].append(lst[i])
            picked_s[spk] += float(lst[i]["duration_s"])
            i += 1
        next_idx[spk] = i
    # Top up round-robin (lowest picked duration first) until total reaches target_s
    total_s = sum(picked_s.values())
    while total_s < target_s:
        cands = [spk for spk in speakers if next_idx[spk] < len(ordered[spk])]
        if not cands:
            break
        spk = min(cands, key=lambda s: (picked_s[s], s))
        it = ordered[spk][next_idx[spk]]
        next_idx[spk] += 1
        picked[spk].append(it)
        picked_s[spk] += float(it["duration_s"])
        total_s += float(it["duration_s"])
    return [it for spk in speakers for it in picked[spk]]


def speaker_hour_stats(items: list) -> dict:
    by_spk = {}
    for it in items:
        spk = it["speaker"]
        by_spk[spk] = by_spk.get(spk, 0.0) + float(it["duration_s"]) / 3600.0
    if not by_spk:
        return {"speakers": 0, "min": 0.0, "median": 0.0, "max": 0.0}
    vals = sorted(by_spk.values())
    return {"speakers": len(vals), "min": round(vals[0], 3), "median": round(statistics.median(vals), 3),
            "max": round(vals[-1], 3)}


def lr_at(step: int, peak: float, warmup: int, total: int) -> float:
    """Learning rate of optimizer step `step` (from 1): linear warm-up to peak, then linear decay to 0 at total."""
    if step <= warmup:
        return peak * step / max(warmup, 1)
    return peak * max(0.0, (total - step) / max(total - warmup, 1))


def choose_batch(results, threshold: float, mem_share: float):
    """The smallest batch size in results ([{"batch", "clips_per_s", "mem_share"}], failed ones without clips_per_s)
    whose speed is at least threshold of the fastest and whose memory share is under mem_share; None if none is."""
    ok = [r for r in results if r.get("clips_per_s")]
    if not ok:
        return None
    best = max(r["clips_per_s"] for r in ok)
    fits = [r["batch"] for r in ok if r["clips_per_s"] >= threshold * best and r["mem_share"] < mem_share]
    if fits:
        return min(fits)
    return min(ok, key=lambda r: r["mem_share"])["batch"]


def accumulation(batch: int, effective_batch, grad_accum: int) -> int:
    """Batches per optimizer step: effective_batch / batch if effective_batch is set (batch must divide it), else
    grad_accum."""
    if effective_batch is None:
        return int(grad_accum)
    if batch < 1 or int(effective_batch) % batch:
        raise ValueError(f"a batch of {batch} does not divide effective_batch {effective_batch}")
    return int(effective_batch) // batch


def eval_points_for(steps_per_epoch: int, total: int, every_epochs: float, first: int) -> list:
    """Steps after which the dev set is transcribed: `first`, every every_epochs epochs, and the last step."""
    every = max(1, round(steps_per_epoch * every_epochs))
    points = {p for p in range(every, total, every)} | {total}
    if 0 < first < total:
        points.add(first)
    return sorted(points)


def steps_that_fit(seconds: float, sec_per_step: float, eval_s: float, eval_every_steps: int, snapshot_s: float,
                   snapshot_every_s: float) -> int:
    """How many training steps fit in `seconds`, counting the dev transcriptions and snapshots they bring."""
    per_step = sec_per_step + eval_s / max(eval_every_steps, 1) + snapshot_s * sec_per_step / max(snapshot_every_s, 1)
    return max(0, int((seconds - eval_s) / per_step))


def to_int16(y):
    import numpy as np

    return np.clip(np.rint(np.asarray(y, dtype=np.float32) * 32767.0), -32768, 32767).astype(np.int16)


def wav_int16(data: bytes):
    """The samples of a 16-bit mono 16 kHz WAV file, or None for any other format."""
    import numpy as np

    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
                return None
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()
    except (wave.Error, EOFError):
        return None


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def split_into_parts(path: Path, part_bytes: int = PART_BYTES) -> list:
    """Splits path into NAME.part000, NAME.part001, ... next to it and deletes it. Returns [(sha256, part name)]."""
    parts = []
    with open(path, "rb") as f:
        while data := f.read(part_bytes):
            name = f"{path.name}.part{len(parts):03d}"
            (path.parent / name).write_bytes(data)
            parts.append((hashlib.sha256(data).hexdigest(), name))
    path.unlink()
    return parts


def write_sha256_list(path: Path, entries) -> None:
    """Writes [(sha256, name)] in sha256sum format; replaces path in one step, so a reader never sees half a list."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(f"{sha}  {name}\n" for sha, name in entries), encoding="utf-8")
    os.replace(tmp, path)


def pack_folder(folder: Path, tar_path: Path) -> None:
    with tarfile.open(tar_path, "w") as tar:
        for p in sorted(folder.iterdir()):
            tar.add(p, arcname=f"{folder.name}/{p.name}")


def utc(t: float) -> str:
    return time.strftime("%H:%M UTC", time.gmtime(t))


def config_path() -> str:
    import argparse

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    args, _ = parser.parse_known_args()  # ignores the arguments a notebook kernel was started with
    return args.config or os.environ.get("ODIA_INFER_CONFIG") or DEFAULT_CONFIG


def start_time_limit():
    """Ends this process with exit code 124 after $ODIA_MAX_SECONDS seconds. Returns the timer, or None if unset."""
    limit = os.environ.get("ODIA_MAX_SECONDS")
    if not limit:
        return None
    timer = threading.Timer(float(limit), os._exit, (124,))
    timer.daemon = True
    timer.start()
    return timer


def gpu_utilization() -> str:
    """nvidia-smi's GPU utilization in percent, or "" if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return out[0].strip() if out else ""
    except (OSError, subprocess.SubprocessError):
        return ""


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class Prefetch:
    """Makes the next batches in `workers` threads, `depth` ahead of the training loop, and hands them over in order.
    wait_s counts the seconds the loop waited for a batch."""

    def __init__(self, make, jobs, workers: int = 4, depth: int = 8):
        from concurrent.futures import ThreadPoolExecutor

        self.make, self.jobs, self.wait_s = make, iter(jobs), 0.0
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="batches")
        self.pending = deque(self.pool.submit(make, next(self.jobs)) for _ in range(max(1, depth)))

    def get(self):
        future = self.pending.popleft()
        self.pending.append(self.pool.submit(self.make, next(self.jobs)))
        t0 = time.time()
        item = future.result()
        self.wait_s += time.time() - t0
        return item

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    timer = start_time_limit()  # before the slow imports, so that the limit covers them too
    try:
        train()
    finally:
        if timer is not None:
            timer.cancel()


# ---- the run ----

def train() -> None:
    t_start = time.time()
    path = config_path()
    with open(path, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **json.load(f)}
    work_dir, out_dir = Path(cfg["work_dir"]), Path(cfg["out_dir"])
    if (out_dir / "predictions.csv").exists():
        raise SystemExit(f"{out_dir / 'predictions.csv'} already exists: give this run its own out_dir")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(out_dir / "log.txt")
    limit = os.environ.get("ODIA_MAX_SECONDS")
    end_by = t_start + float(limit) - 120 if limit else None  # the job script's deadline for this process
    info = {"config_path": path, "config": cfg, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "end_by": utc(end_by) if end_by else None, "outputs": []}

    def save_info():
        tmp = out_dir / "run_info.json.tmp"
        tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, out_dir / "run_info.json")

    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(["model", "clip", "hypothesis", "detected_language"])
    save_info()
    log(f"colab_train.py started; must end by {info['end_by'] or 'no limit'}")
    try:
        run(cfg, work_dir, out_dir, log, info, save_info, t_start, end_by)
    except (Exception, SystemExit) as e:
        info["error"] = traceback.format_exc()
        save_info()
        log(f"FAILED: {type(e).__name__}: {e}\n{info['error']}")
        raise SystemExit(f"colab_train.py failed: {e}; see {out_dir / 'run_info.json'}") from None


def run(cfg, work_dir, out_dir, log, info, save_info, t_start, end_by) -> None:
    log(f"config {info['config_path']}; unpacking {cfg['upload_tar']}")
    with tarfile.open(cfg["upload_tar"]) as tar:
        tar.extractall(work_dir, filter="data")
    sys.path.insert(0, str(work_dir / "code"))
    import colab_infer as ci
    from odia_asr.normalize import normalize

    bundle = json.loads((work_dir / "bundle.json").read_text(encoding="utf-8"))
    spring = json.loads((work_dir / "spring.json").read_text(encoding="utf-8"))
    info["bundle"] = bundle
    max_text = int(cfg["max_text_tokens"])
    if max_text > MAX_TEXT_TOKENS or int(cfg["max_new_tokens"]) > MAX_TEXT_TOKENS:
        raise SystemExit(f"max_text_tokens and max_new_tokens must be at most {MAX_TEXT_TOKENS}")
    for spec in cfg["baselines"]:
        if int(spec.get("generate", {}).get("max_new_tokens", 0)) < 1:
            raise SystemExit(f"baseline {spec.get('label')}: give generate.max_new_tokens (448 minus its prompt)")
    for b in cfg["batch_candidates"]:
        accumulation(int(b), cfg["effective_batch"], cfg["grad_accum"])  # a config error stops the run here
    base_fetch = None
    if cfg["base_zip"]:  # the starting checkpoint: fetched in a thread while the audio is read
        if not cfg["processor"]:
            raise SystemExit("base_zip needs processor: the zip holds no feature extractor or tokenizer")
        from concurrent.futures import ThreadPoolExecutor as FetchPool

        pool = FetchPool(max_workers=1, thread_name_prefix="base-fetch")
        base_fetch = pool.submit(ci.fetch_zip_files, cfg["base_zip"], BASE_DIR, log)
        pool.shutdown(wait=False)  # the fetch runs on; nothing else goes to this pool
        log(f"fetching {cfg['base_model']} from {cfg['base_zip']['url']} into {BASE_DIR} while the audio is read")

    # test sets: their audio length, for planning
    test_audio = {}
    for subset in bundle.get("tests", []):
        with tarfile.open(work_dir / "tests" / f"{subset}.tar") as tar:
            member = tar.extractfile("clips.csv")
            rows = list(csv.DictReader(io.TextIOWrapper(member, encoding="utf-8", newline="")))
        if cfg["test_limit"] is not None:
            rows = rows[:int(cfg["test_limit"])]
        test_audio[subset] = sum(float(r["duration_s"]) for r in rows)
    info["test_audio_s"] = {k: round(v, 1) for k, v in test_audio.items()}

    # -- 2. audio. Common Voice first, in one thread per CPU (the decoding and resampling run in C). No fork: a
    # notebook kernel has threads of its own, and a forked child can hang on a lock that one of them held.
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    import librosa
    import numpy as np

    with open(work_dir / "cv" / "clips.csv", encoding="utf-8", newline="") as f:
        cv_rows = list(csv.DictReader(f))
    paths = [str(work_dir / "cv" / "clips" / r["clip"]) for r in cv_rows]
    t0 = time.time()
    librosa.load(paths[0], sr=SAMPLE_RATE, mono=True)  # loads librosa's decoders once, before the threads use them
    items = []
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=cpus, thread_name_prefix="decode") as pool:
        loaded = pool.map(partial(librosa.load, sr=SAMPLE_RATE, mono=True), paths)
        for n, (r, (y, _sr)) in enumerate(zip(cv_rows, loaded, strict=True), start=1):
            items.append({"source": "cv", "id": r["clip"], "split": r["split"], "text": r["sentence"],
                          "audio": to_int16(y)})
            if n % 2000 == 0:
                log(f"decoded {n}/{len(cv_rows)} Common Voice clips")
    info["cv_decode_s"] = round(time.time() - t0, 1)
    log(f"decoded {len(cv_rows)} Common Voice clips in {info['cv_decode_s']} s with {cpus} threads")

    import pyarrow.parquet as pq

    folder = work_dir / "spring"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [("train", f) for f in spring["train"]] + [("validation", f) for f in spring["validation"]]
    early = Path(PREFETCH_DIR)
    early_used, fetched_here = [], []  # file names; list.append is safe across the download threads

    def fetcher_running():
        """True while the process that colab_train_job.sh started to fetch these files during the upload runs."""
        try:
            pid = int((early / "pid").read_text())
            return b"fetch_spring.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        except (OSError, ValueError):
            return False

    def fetch(job):
        split, f = job
        name = f["url"].rsplit("/", 1)[-1]
        dest, ok = folder / name, early / (name + ".ok")
        wait_until = time.time() + 900  # a stuck fetcher must not hold the run up: then fetch the file here
        while not ok.exists() and fetcher_running() and time.time() < wait_until:
            time.sleep(2)
        try:
            if ok.read_text().strip() == f["sha256"] and (early / name).stat().st_size == int(f["size"]):
                os.replace(early / name, dest)  # the fetcher checked its sha256
                early_used.append(name)
                return split, dest
        except OSError:
            pass
        ci.download(f["url"], dest, f["size"], f["sha256"])
        fetched_here.append(name)
        return split, dest

    t0 = time.time()
    other_format = 0
    with ThreadPoolExecutor(max_workers=4) as downloads:
        for split, dest in downloads.map(fetch, jobs):  # in order: read one file while the next ones download
            columns = [spring["id_column"], spring["text_column"], spring["audio_column"]]
            for batch in pq.ParquetFile(dest).iter_batches(columns=columns, batch_size=128):
                ids = batch.column(spring["id_column"]).to_pylist()
                texts = batch.column(spring["text_column"]).to_pylist()
                audio = batch.column(spring["audio_column"]).field("bytes").to_pylist()
                for uid, text, data in zip(ids, texts, audio, strict=True):
                    samples = wav_int16(data)
                    if samples is None:  # not 16-bit mono 16 kHz: decode as colab_infer.py would
                        other_format += 1
                        y, _sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
                        samples = to_int16(y)
                    items.append({"source": "spring", "id": uid, "split": split, "text": text or "",
                                  "audio": samples})
            dest.unlink()
            log(f"read {dest.name} ({split}); {len(items)} clips so far")
    info["spring_read_s"] = round(time.time() - t0, 1)
    info["spring_other_format"] = other_format
    info["spring_files"] = {"fetched_during_upload": len(early_used), "fetched_here": len(fetched_here)}

    # -- 2b. optional FLEURS Odia dev (same 150 clips as weight-mix job) & Kathbath Odia train (streamed, ~30 h)
    dev_fleurs = []
    fleurs_norm_texts = set()
    early_tok = None
    if cfg["fleurs_dev"] or cfg["kathbath_train"]:
        from transformers import WhisperTokenizerFast

        tok_repo = cfg["processor"] or cfg["base_model"]
        tok_rev = cfg["processor_revision"] if cfg["processor"] else cfg["base_revision"]
        early_tok = WhisperTokenizerFast.from_pretrained(tok_repo, revision=tok_rev)

    if cfg["fleurs_dev"]:
        fspec = cfg["fleurs_dev"]
        t0 = time.time()
        fdir = work_dir / "fleurs"
        if fdir.exists():
            shutil.rmtree(fdir)
        fdir.mkdir(parents=True)
        tsv_path = fdir / "dev.tsv"
        tar_path = fdir / "dev.tar.gz"
        ci.download(fspec["tsv"]["url"], tsv_path, int(fspec["tsv"]["size"]), fspec["tsv"]["sha256"])
        ci.download(fspec["audio_tar"]["url"], tar_path, int(fspec["audio_tar"]["size"]), fspec["audio_tar"]["sha256"])
        f_raw = []
        seen_f = set()
        for n, line in enumerate(tsv_path.read_text(encoding="utf-8").splitlines(), start=1):
            cols = line.split("\t")
            if len(cols) != 7:
                raise SystemExit(f"FLEURS dev.tsv line {n}: expected 7 cols, got {len(cols)}")
            sid, fname, raw_tr, _tr, _chars, nsamples, gender = cols
            if fname in seen_f:
                raise SystemExit(f"FLEURS dev.tsv: duplicate clip {fname}")
            seen_f.add(fname)
            f_raw.append({"sentence_id": sid, "clip": fname, "reference": raw_tr, "num_samples": int(nsamples)})
        f_toks = early_tok([label_text(r["reference"]) for r in f_raw], add_special_tokens=False).input_ids
        f_dropped, f_elig = {}, []
        for r, ids in zip(f_raw, f_toks, strict=True):
            reason = fleurs_drop_reason(r["reference"], r["num_samples"], len(ids), normalize,
                                        float(cfg["max_audio_s"]), max_text)
            if reason is not None:
                f_dropped[reason] = f_dropped.get(reason, 0) + 1
            else:
                f_elig.append(r)
        n_fleurs = int(fspec.get("clips", 150))
        chosen_f = set(hash_order([r["clip"] for r in f_elig], cfg["seed"])[:n_fleurs])
        picked_f = [r for r in f_elig if r["clip"] in chosen_f]
        if len(picked_f) != n_fleurs:
            raise SystemExit(f"FLEURS dev: picked {len(picked_f)}, expected {n_fleurs}")
        csv_buf = io.StringIO()
        w_f = csv.writer(csv_buf, lineterminator="\n")
        w_f.writerow(["set", "clip", "reference"])
        for r in picked_f:
            w_f.writerow(["fleurs", r["clip"], r["reference"]])
        csv_bytes = csv_buf.getvalue().encode("utf-8")
        got_fsha = hashlib.sha256(csv_bytes).hexdigest()
        want_fsha = fspec.get("dev_csv_sha256")
        if want_fsha and got_fsha != want_fsha:
            raise SystemExit(f"FLEURS dev_fleurs.csv sha256 {got_fsha} != expected {want_fsha}: clip set drifted")
        (out_dir / "dev_fleurs.csv").write_bytes(csv_bytes)
        wanted_f = {r["clip"] for r in picked_f}
        f_audio_map = {}
        max_samples_f = int(float(cfg["max_audio_s"]) * SAMPLE_RATE)
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name not in wanted_f:
                    continue
                data = tar.extractfile(member).read()
                samples = wav_int16(data)
                if samples is None:
                    y, _sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
                    samples = to_int16(y)
                if len(samples) > max_samples_f:
                    raise SystemExit(f"FLEURS {name}: decoded length {len(samples)} > {max_samples_f}")
                f_audio_map[name] = samples
        tar_path.unlink()
        if len(f_audio_map) != n_fleurs:
            raise SystemExit(f"FLEURS dev.tar.gz: found {len(f_audio_map)} of {n_fleurs} clips")
        for r in f_raw:
            nf = normalize(r["reference"])
            if nf:
                fleurs_norm_texts.add(nf)
        for r in picked_f:
            dev_fleurs.append({"source": "fleurs", "id": r["clip"], "split": "dev", "text": r["reference"],
                               "audio": f_audio_map[r["clip"]], "use": "dev", "reason": None})
        info["fleurs_dev"] = {"clips": len(dev_fleurs), "dev_csv_sha256": got_fsha, "dropped": f_dropped,
                              "hours": round(sum(len(it["audio"]) for it in dev_fleurs) / SAMPLE_RATE / 3600, 3),
                              "seconds": round(time.time() - t0, 1)}
        log(f"FLEURS dev: {len(dev_fleurs)} clips ({info['fleurs_dev']['hours']} h, sha256 verified) in "
            f"{info['fleurs_dev']['seconds']} s")

    kb_train_items = []
    if cfg["kathbath_train"]:
        kspec = cfg["kathbath_train"]
        t_kb0 = time.time()
        guard_path = Path(kspec["guard_path"])
        if not guard_path.is_file():
            raise SystemExit(f"missing Kathbath guard file {guard_path}")
        guard = json.loads(guard_path.read_text(encoding="utf-8"))
        kb_test_speakers = set(guard["test_speakers"])
        kb_test_norm_hashes = set(guard["test_norm_sha256"])
        # Cross-check test-unknown speakers from tests/kathbath-odia-test.tar in upload.tar
        kb_test_tar = work_dir / "tests" / "kathbath-odia-test.tar"
        if kb_test_tar.is_file():
            with tarfile.open(kb_test_tar) as tar:
                t_rows = list(csv.DictReader(io.TextIOWrapper(tar.extractfile("clips.csv"), encoding="utf-8",
                                                              newline="")))
            tar_spks = {kathbath_speaker(r["clip"]) for r in t_rows if kathbath_speaker(r["clip"])}
            if tar_spks != kb_test_speakers:
                raise SystemExit(f"Kathbath test speakers mismatch: guard {len(kb_test_speakers)} vs tar {len(tar_spks)}")

        def read_exact(stream, n: int) -> bytes:
            chunks = []
            left = n
            while left > 0:
                buf = stream.read(min(left, 1 << 20))
                if not buf:
                    raise EOFError(f"short read: needed {n}, missing {left} bytes")
                chunks.append(buf)
                left -= len(buf)
            return b"".join(chunks)

        def skip_exact(stream, n: int) -> None:
            left = n
            while left > 0:
                buf = stream.read(min(left, 1 << 20))
                if not buf:
                    raise EOFError(f"short skip: missing {left} bytes")
                left -= len(buf)

        def stream_tar(url: str, start_off: int, total_size: int, prefix: str, stop_after_prefix: bool,
                       state: dict | None = None):
            """Streams an uncompressed tar from start_off, verifying EVERY 512-byte header checksum."""
            if start_off > 0:
                resp = ci.http_get(url, start_off, total_size - 1)
                cr = resp.headers.get("Content-Range", "")
                if resp.status != 206 or not cr.startswith(f"bytes {start_off}-"):
                    resp.close()
                    raise ValueError(f"{url}: Range from {start_off} gave HTTP {resp.status}, Content-Range={cr!r}")
            else:
                resp = ci.http_get(url)
            headers_ok = 0
            seen_prefix = False
            long_name = None
            try:
                while True:
                    hdr = resp.read(512)
                    if not hdr:
                        break
                    if len(hdr) < 512:
                        hdr += read_exact(resp, 512 - len(hdr))
                    if hdr == b"\x00" * 512:
                        if state is not None:
                            state["ended_cleanly"] = True
                            state["end_reason"] = "eof"
                        break
                    parsed = verify_tar_header(hdr)
                    if parsed is None:
                        raise ValueError(f"tar header checksum failed after {headers_ok} headers (start_off={start_off})")
                    headers_ok += 1
                    name, size, typeflag = parsed
                    if long_name is not None:
                        name = long_name
                        long_name = None
                    padded = ((size + 511) // 512) * 512
                    if typeflag == "L":
                        raw_ln = read_exact(resp, padded)[:size]
                        long_name = raw_ln.rstrip(b"\x00").decode("utf-8", errors="surrogateescape")
                        continue
                    if name.startswith(prefix):
                        seen_prefix = True
                        if typeflag in ("\x00", "0"):
                            payload = read_exact(resp, padded)[:size]
                            yield name, payload, headers_ok
                        elif padded:
                            skip_exact(resp, padded)
                    else:
                        if stop_after_prefix and seen_prefix:
                            if state is not None:
                                state["ended_cleanly"] = True
                                state["end_reason"] = f"next_header:{name}"
                            break
                        if padded:
                            skip_exact(resp, padded)
            finally:
                resp.close()

        def range_find_prefix(url: str, total_size: int, prefix: str):
            """Finds the exact 512-byte start offset of `prefix` in an uncompressed tar via Range probes, verifying
            tar header checksums. Returns start_off or None on any ambiguity."""
            target_lang = prefix.split("/")[1]
            step = 1 << 30  # 1 GiB
            win = 256 << 10  # 256 KiB per probe (512-byte aligned)

            def probe_at(off: int):
                end = min(off + win, total_size) - 1
                with ci.http_get(url, off, end) as r:
                    if r.status != 206:
                        raise ValueError(f"HTTP {r.status}")
                    buf = r.read()
                langs = set()
                first_hit = None
                for p in range(0, len(buf) - 511, 512):
                    res = verify_tar_header(buf[p:p + 512])
                    if res is not None:
                        nm = res[0]
                        parts = nm.split("/")
                        if len(parts) >= 2 and parts[0] == "kb_data_clean_m4a" and parts[1]:
                            langs.add(parts[1])
                            if first_hit is None:
                                first_hit = (off + p, nm)
                return off, langs, first_hit

            offsets = list(range(0, total_size, step))
            with ThreadPoolExecutor(max_workers=8) as pool:
                probes = list(pool.map(probe_at, offsets))
            odia_idxs = [i for i, (_o, ls, _h) in enumerate(probes) if target_lang in ls]
            if not odia_idxs or odia_idxs != list(range(odia_idxs[0], odia_idxs[-1] + 1)):
                log(f"Kathbath Range-seek: {target_lang} coarse probes non-contiguous ({odia_idxs}): falling back")
                return None
            if odia_idxs[0] == 0:
                return 0
            lo = offsets[odia_idxs[0] - 1]
            hi = offsets[odia_idxs[0]]
            # Binary search exact transition block where target_lang starts
            while hi - lo > (512 << 10):
                mid = ((lo + hi) // 2) & ~511
                _o, ls, _h = probe_at(mid)
                if not ls:
                    log(f"Kathbath Range-seek: no valid tar header at {mid}: falling back")
                    return None
                if target_lang in ls:
                    hi = mid
                else:
                    lo = mid
            # Scan final window linearly block-by-block verifying every tar header checksum
            scan_start = max(0, lo)
            scan_end = min(total_size, hi + (512 << 10)) - 1
            with ci.http_get(url, scan_start, scan_end) as r:
                if r.status != 206:
                    return None
                buf = r.read()
            prev_lang = None
            for p in range(0, len(buf) - 511, 512):
                res = verify_tar_header(buf[p:p + 512])
                if res is None:
                    continue
                nm = res[0]
                if nm.startswith(prefix):
                    if prev_lang is None and scan_start + p > 0:
                        log("Kathbath Range-seek: no preceding verified header before prefix: falling back")
                        return None
                    log(f"Kathbath Range-seek: found {prefix} at offset {scan_start + p} "
                        f"(after {prev_lang!r}, first header {nm!r})")
                    return scan_start + p
                parts = nm.split("/")
                if len(parts) >= 2 and parts[0] == "kb_data_clean_m4a":
                    prev_lang = parts[1]
            return None

        # 1) Stream transcripts_n2w.tar (209 MB) to get Odia train transcripts
        t_tr0 = time.time()
        tr_text = None
        for nm, payload, _hc in stream_tar(kspec["transcripts_url"], 0, int(kspec["transcripts_size"]),
                                           kspec["transcripts_member"], True):
            if nm == kspec["transcripts_member"]:
                tr_text = payload.decode("utf-8")
                break
        if tr_text is None:
            raise SystemExit(f"missing {kspec['transcripts_member']} in {kspec['transcripts_url']}")
        kb_rows = []
        seen_kb = set()
        for line_no, line in enumerate(tr_text.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                raise SystemExit(f"Kathbath transcript line {line_no}: expected tab-separated clip and text")
            clip, text = parts[0].strip(), parts[1].strip()
            if clip in seen_kb:
                raise SystemExit(f"Kathbath transcript duplicate clip {clip}")
            seen_kb.add(clip)
            spk = kathbath_speaker(clip)
            if not spk:
                raise SystemExit(f"Kathbath clip {clip}: cannot parse speaker ID")
            kb_rows.append({"id": clip, "speaker": spk, "text": text})
        log(f"Kathbath transcripts: {len(kb_rows)} Odia train rows read in {time.time() - t_tr0:.1f} s")

        # 2) Text & speaker contamination filtering (items 5 & 6)
        kb_toks = early_tok([label_text(r["text"]) for r in kb_rows], add_special_tokens=False).input_ids
        kb_dropped = {
            "test_unknown_speaker": 0,
            "matches_kathbath_test_text": 0,
            "matches_fleurs_dev_text": 0,
            "label_over_445_tokens": 0,
            "empty_after_normalize": 0,
            "missing_audio": 0,
            "over_30s": 0,
            "decode_failed": 0,
            "decoded_over_30s": 0,
        }
        kb_text_ok = {}
        for r, ids in zip(kb_rows, kb_toks, strict=True):
            norm = normalize(r["text"])
            if r["speaker"] in kb_test_speakers:
                kb_dropped["test_unknown_speaker"] += 1
            elif not norm:
                kb_dropped["empty_after_normalize"] += 1
            elif hashlib.sha256(norm.encode("utf-8")).hexdigest() in kb_test_norm_hashes:
                kb_dropped["matches_kathbath_test_text"] += 1
            elif norm in fleurs_norm_texts:
                kb_dropped["matches_fleurs_dev_text"] += 1
            elif len(ids) > max_text:
                kb_dropped["label_over_445_tokens"] += 1
            else:
                r["ids"] = ids
                kb_text_ok[r["id"]] = r
        log(f"Kathbath text/speaker filters: {len(kb_text_ok)}/{len(kb_rows)} kept; dropped={kb_dropped}")

        # 3) Stream Odia train .m4a audio from train_audio.tar (Range-seek once if verified, else sequential stream)
        kb_m4a_dir = work_dir / "kb_m4a"
        if kb_m4a_dir.exists():
            shutil.rmtree(kb_m4a_dir)
        kb_m4a_dir.mkdir(parents=True)
        audio_url = kspec["audio_url"]
        audio_size = int(kspec["audio_size"])
        train_prefix = kspec["audio_train_prefix"]
        fetch_mode = "sequential-stream"
        headers_verified = 0
        m4a_durations = {}

        def fetch_odia_audio(start_off: int, stop_after: bool):
            nonlocal headers_verified
            found = {}
            hcount = 0
            st = {"ended_cleanly": False, "end_reason": "incomplete"}
            for nm, payload, hc in stream_tar(audio_url, start_off, audio_size, kspec["audio_prefix"], stop_after, st):
                hcount = hc
                if not nm.startswith(train_prefix):
                    continue
                clip = nm[len(train_prefix):]
                if "/" in clip or clip not in kb_text_ok:
                    continue
                (kb_m4a_dir / clip).write_bytes(payload)
                found[clip] = mp4_duration_s(payload)
                if len(found) % 10000 == 0:
                    log(f"streamed {len(found)}/{len(kb_text_ok)} Odia Kathbath clips ({hcount} headers verified)")
            headers_verified = hcount
            return found, st

        t_au0 = time.time()
        start_off = None
        try:
            start_off = range_find_prefix(audio_url, audio_size, kspec["audio_prefix"])
        except Exception as e:
            log(f"Kathbath Range-seek failed ({type(e).__name__}: {e}): falling back to sequential stream")
            start_off = None
        if start_off is not None:
            try:
                m4a_durations, st = fetch_odia_audio(start_off, stop_after=True)
                min_ok = int(0.99 * len(kb_text_ok))
                if st["ended_cleanly"] and len(m4a_durations) >= min_ok:
                    fetch_mode = "range-seek"
                    log(f"Kathbath Range-seek clean boundary ({st['end_reason']})")
                else:
                    log(f"Kathbath Range-seek found {len(m4a_durations)}/{len(kb_text_ok)} clips "
                        f"(ended_cleanly={st['ended_cleanly']}, reason={st['end_reason']}): "
                        f"falling back to sequential stream")
                    shutil.rmtree(kb_m4a_dir)
                    kb_m4a_dir.mkdir(parents=True)
                    m4a_durations = {}
            except Exception as e:
                log(f"Kathbath Range-seek stream error ({type(e).__name__}: {e}): falling back to sequential stream")
                shutil.rmtree(kb_m4a_dir)
                kb_m4a_dir.mkdir(parents=True)
                m4a_durations = {}
        if not m4a_durations:
            fetch_mode = "sequential-stream"
            m4a_durations, _st = fetch_odia_audio(0, stop_after=False)
        log(f"Kathbath audio fetched via {fetch_mode} ({len(m4a_durations)}/{len(kb_text_ok)} clips, "
            f"{headers_verified} tar headers verified) in {time.time() - t_au0:.1f} s")

        # 4) Ensure ffmpeg exists, resolve any missing mvhd durations, filter > 30 s, and sample ~30 h balanced
        if not shutil.which("ffmpeg"):
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)
        kb_by_spk = {}
        max_audio_s = float(cfg["max_audio_s"])
        for clip, r in kb_text_ok.items():
            if clip not in m4a_durations:
                kb_dropped["missing_audio"] += 1
                continue
            dur = m4a_durations[clip]
            if dur is None:
                p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "default=noprint_wrappers=1:nokey=1", str(kb_m4a_dir / clip)],
                                   capture_output=True, text=True)
                try:
                    dur = float(p.stdout.strip())
                except ValueError:
                    kb_dropped["decode_failed"] += 1
                    continue
            if dur > max_audio_s:
                kb_dropped["over_30s"] += 1
                continue
            r["duration_s"] = dur
            kb_by_spk.setdefault(r["speaker"], []).append(r)
        eligible_kb = [r for lst in kb_by_spk.values() for r in lst]
        sampled_kb = sample_balanced_by_speaker(kb_by_spk, float(kspec["target_hours"]), int(cfg["seed"]))

        # 5) Decode ONLY the sampled .m4a clips to 16 kHz mono int16 across all CPUs, then delete kb_m4a_dir
        t_dec0 = time.time()
        max_samples_kb = int(max_audio_s * SAMPLE_RATE)

        def decode_m4a(r):
            p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(kb_m4a_dir / r["id"]),
                                "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
                               capture_output=True)
            if p.returncode != 0 or not p.stdout:
                return r, None
            arr = np.frombuffer(p.stdout, dtype="<i2").copy()
            return r, arr

        decoded_kb = []
        with ThreadPoolExecutor(max_workers=cpus, thread_name_prefix="kb-dec") as pool:
            for n, (r, arr) in enumerate(pool.map(decode_m4a, sampled_kb), start=1):
                if arr is None or len(arr) == 0:
                    kb_dropped["decode_failed"] += 1
                elif len(arr) > max_samples_kb:
                    kb_dropped["decoded_over_30s"] += 1
                else:
                    r["duration_s"] = len(arr) / SAMPLE_RATE
                    decoded_kb.append({"source": "kathbath", "id": r["id"], "split": "train", "text": r["text"],
                                       "speaker": r["speaker"], "duration_s": r["duration_s"], "audio": arr})
                if n % 4000 == 0:
                    log(f"decoded {n}/{len(sampled_kb)} sampled Kathbath clips")
        shutil.rmtree(kb_m4a_dir, ignore_errors=True)

        kb_train_items = decoded_kb
        sampled_hours = round(sum(it["duration_s"] for it in kb_train_items) / 3600.0, 3)
        spk_stats = speaker_hour_stats(kb_train_items)
        sampled_spks = {it["speaker"] for it in kb_train_items}
        overlap = sorted(sampled_spks & kb_test_speakers)
        info["kathbath_train"] = {
            "fetch_mode": fetch_mode,
            "headers_verified": headers_verified,
            "total_transcript_rows": len(kb_rows),
            "eligible_clips": len(eligible_kb),
            "eligible_hours": round(sum(r["duration_s"] for r in eligible_kb) / 3600.0, 3),
            "eligible_speakers": len(kb_by_spk),
            "sampled_clips": len(kb_train_items),
            "sampled_hours": sampled_hours,
            "sampled_speakers": spk_stats["speakers"],
            "hours_per_speaker": {"min": spk_stats["min"], "median": spk_stats["median"], "max": spk_stats["max"]},
            "dropped": kb_dropped,
            "test_speaker_overlap": overlap,
            "decode_s": round(time.time() - t_dec0, 1),
            "total_s": round(time.time() - t_kb0, 1),
        }
        save_info()
        log(f"KATHBATH TRAIN SUMMARY: mode={fetch_mode}, clips={len(kb_train_items)}, hours={sampled_hours}, "
            f"speakers={spk_stats['speakers']}, hours_per_speaker(min={spk_stats['min']}, "
            f"median={spk_stats['median']}, max={spk_stats['max']}), dropped={json.dumps(kb_dropped)}, "
            f"test_speaker_overlap={overlap}")
        if overlap:
            raise SystemExit(f"STOP: sampled Kathbath speakers overlap test-unknown: {overlap}")
        min_h, max_h = float(kspec.get("min_hours", 27.0)), float(kspec.get("max_hours", 33.0))
        if not (min_h <= sampled_hours <= max_h):
            raise SystemExit(f"STOP: sampled Kathbath hours {sampled_hours} outside [{min_h}, {max_h}]")
        items.extend(kb_train_items)

    # -- 3. labels and the clips to use
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import LogitsProcessor, LogitsProcessorList, WhisperForConditionalGeneration, WhisperProcessor

    if not torch.cuda.is_available():
        raise SystemExit("no GPU")
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # bf16 where the GPU has it (compute capability 8 or more: L4, A100, G4); torch.cuda.is_bf16_supported() alone
    # also says yes on a T4, where bf16 is only emulated. There: fp16, with loss scaling.
    capability = torch.cuda.get_device_capability(0)
    bf16_reported = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if capability[0] >= 8 and bf16_reported else torch.float16
    gpu_mem = torch.cuda.get_device_properties(0).total_memory
    info.update({"python": platform.python_version(), "torch": torch.__version__,
                 "transformers": transformers.__version__, "librosa": librosa.__version__,
                 "device": torch.cuda.get_device_name(0), "gpu_mem_gb": round(gpu_mem / 1e9, 1), "cpus": cpus,
                 "compute_capability": f"{capability[0]}.{capability[1]}", "bf16_supported_reported": bf16_reported,
                 "precision": ("bf16 autocast" if amp_dtype == torch.bfloat16
                               else "fp16 autocast with loss scaling")})
    log(f"device {info['device']} ({info['gpu_mem_gb']} GB), {cpus} CPUs, {info['precision']}, torch {info['torch']}, "
        f"transformers {info['transformers']}")

    def auto_batch(value):
        return int(value) if value != "auto" else (64 if gpu_mem >= 40e9 else 32)

    eval_bs, test_bs = auto_batch(cfg["eval_batch_size"]), auto_batch(cfg["test_batch_size"])
    loader_threads = max(2, min(8, cpus // 2)) if cfg["loader_threads"] == "auto" else int(cfg["loader_threads"])

    if cfg["processor"]:
        processor = WhisperProcessor.from_pretrained(cfg["processor"], revision=cfg["processor_revision"])
    else:
        processor = WhisperProcessor.from_pretrained(cfg["base_model"], revision=cfg["base_revision"])
    tok = processor.tokenizer
    for token, want in (("<|startoftranscript|>", SOT), ("<|transcribe|>", TRANSCRIBE),
                        ("<|notimestamps|>", NOTIMESTAMPS), ("<|endoftext|>", EOT)):
        if tok.convert_tokens_to_ids(token) != want:
            raise SystemExit(f"{token} is {tok.convert_tokens_to_ids(token)} in this tokenizer, not {want}")
    for it, ids in zip(items, tok([label_text(it["text"]) for it in items], add_special_tokens=False).input_ids,
                       strict=True):
        it["ids"] = ids

    excluded = {"train": spring.get("exclude_train", {}), "validation": spring.get("exclude_validation", {})}
    max_samples = int(float(cfg["max_audio_s"]) * SAMPLE_RATE)
    dropped = {}

    def reason_for(it):
        if it["source"] == "spring" and it["id"] in excluded.get(it["split"], {}):
            return excluded[it["split"]][it["id"]]
        if len(it["audio"]) > max_samples:
            return f"over {cfg['max_audio_s']:g} s"
        if len(it["ids"]) > max_text:
            return f"label over {max_text} text tokens"
        if not normalize(it["text"]):
            return "no text after normalisation"
        return None

    train_items, dev_cv, spring_valid = [], [], []
    for it in items:
        it["reason"] = reason_for(it)
        if it["reason"]:
            key = f"{it['source']} {it['split']}: {it['reason']}"
            d = dropped.setdefault(key, {"clips": 0, "hours": 0.0})
            d["clips"] += 1
            d["hours"] += len(it["audio"]) / SAMPLE_RATE / 3600
        elif it["split"] == "train":
            train_items.append(it)
        elif it["source"] == "cv" and it["split"] == "dev":
            dev_cv.append(it)
        elif it["source"] == "spring" and it["split"] == "validation":
            spring_valid.append(it)
    if cfg["spring_train_limit"] is not None:
        keep = set(hash_order([it["id"] for it in train_items if it["source"] == "spring"],
                              cfg["seed"])[:int(cfg["spring_train_limit"])])
        train_items = [it for it in train_items if it["source"] != "spring" or it["id"] in keep]
    chosen = set(hash_order([it["id"] for it in spring_valid], cfg["seed"])[:int(cfg["dev_spring_clips"])])
    dev_spring = [it for it in spring_valid if it["id"] in chosen]
    for it in train_items:
        it["use"] = "train"
    for it in dev_cv + dev_spring:
        it["use"] = "dev"
    for d in dropped.values():
        d["hours"] = round(d["hours"], 3)

    def hours(rows):
        return round(sum(len(it["audio"]) for it in rows) / SAMPLE_RATE / 3600, 2)

    dev_audio_s = sum(len(it["audio"]) for it in dev_cv + dev_spring + dev_fleurs) / SAMPLE_RATE
    train_sources = ("cv", "spring", "kathbath") if cfg["kathbath_train"] else ("cv", "spring")
    dev_counts = {"cv": len(dev_cv), "spring": len(dev_spring)}
    if dev_fleurs:
        dev_counts["fleurs"] = len(dev_fleurs)
    info["data"] = {
        "train_clips": {s: sum(it["source"] == s for it in train_items) for s in train_sources},
        "train_hours": {s: hours([it for it in train_items if it["source"] == s]) for s in train_sources},
        "dev_clips": dev_counts,
        "dev_hours": round(dev_audio_s / 3600, 3),
        "dropped": dropped,
        "max_text_tokens": max_text,
        "longest_label_tokens": max(len(it["ids"]) for it in train_items) if train_items else 0,
    }
    log(f"training clips {info['data']['train_clips']}, hours {info['data']['train_hours']}; "
        f"dev {info['data']['dev_clips']}; left out: {json.dumps(dropped, ensure_ascii=False)}")
    with gzip.open(out_dir / "train_items.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "id", "split", "duration_s", "text_tokens", "use", "reason"])
        for it in items:
            writer.writerow([it["source"], it["id"], it["split"], f"{len(it['audio']) / SAMPLE_RATE:.3f}",
                             len(it["ids"]), it.get("use", ""), it["reason"] or ""])
    save_info()
    if not train_items:
        raise SystemExit("no training clips left")
    if not dev_cv and not dev_spring:
        raise SystemExit("no dev clips to choose the weights by")
    del items, spring_valid

    # -- model
    if base_fetch is not None:
        t0 = time.time()
        info["base_fetch"] = base_fetch.result()  # raises what the fetch raised
        info["base_fetch"]["waited_s"] = round(time.time() - t0, 1)
        save_info()
        log(f"{cfg['base_model']}: {info['base_fetch']['files']} files fetched in {info['base_fetch']['seconds']} s "
            f"(waited {info['base_fetch']['waited_s']} s for them here)")
        model = WhisperForConditionalGeneration.from_pretrained(str(BASE_DIR))
    else:
        model = WhisperForConditionalGeneration.from_pretrained(cfg["base_model"], revision=cfg["base_revision"])
    model.float()  # float32 weights for AdamW, whatever dtype the checkpoint was saved in
    if getattr(model.config, "forced_decoder_ids", None) is not None:
        model.config.forced_decoder_ids = None  # generate must take the prompt from the generation config
    model.config.use_cache = False
    model.config.apply_spec_augment = True
    for key, value in cfg["spec_augment"].items():
        setattr(model.config, key, value)
    gc = model.generation_config
    gc.forced_decoder_ids, gc.task, gc.language = FORCED_DECODER_IDS, None, None
    model.to(device)
    info["generation_config"] = ci.generation_settings(model)

    class FirstInput(LogitsProcessor):
        """Records the decoder input at the first generation step: the prompt that generate made."""

        def __init__(self):
            self.ids = None

        def __call__(self, input_ids, scores):
            if self.ids is None:
                self.ids = input_ids[0].tolist()
            return scores

    fe = processor.feature_extractor
    mel_filters = torch.from_numpy(np.asarray(fe.mel_filters)).to(device, torch.float32)
    window = torch.hann_window(fe.n_fft, device=device)

    def pad_int16(rows):
        x = np.zeros((len(rows), fe.n_samples), dtype=np.int16)
        for i, it in enumerate(rows):
            a = it["audio"][:fe.n_samples]
            x[i, :len(a)] = a
        return torch.from_numpy(x)

    def log_mel(x):
        """Log-mel features on the GPU from padded 16-bit audio, computed as WhisperFeatureExtractor computes them
        with torch (the inference path); checked against it below. Always in float32, also inside autocast: float16
        would turn the 1e-10 floor into 0 and can overflow on loud clips."""
        with torch.autocast("cuda", enabled=False):
            spec = torch.stft(x.float() / 32768.0, fe.n_fft, fe.hop_length, window=window, return_complex=True)
            mel = torch.clamp(mel_filters.T @ (spec[..., :-1].abs() ** 2), min=1e-10).log10()
            mel = torch.maximum(mel, mel.amax(dim=(1, 2), keepdim=True) - 8.0)
            return (mel + 4.0) / 4.0

    def features(rows, dtype=torch.float32):
        return log_mel(pad_int16(rows).to(device)).to(dtype)

    sample = (dev_cv[:2] + dev_spring[:2] + train_items)[:4]
    reference = fe([it["audio"].astype(np.float32) / 32768.0 for it in sample], sampling_rate=SAMPLE_RATE,
                   return_tensors="pt").input_features
    info["feature_check_max_diff"] = float((features(sample).cpu() - reference).abs().max())
    if not info["feature_check_max_diff"] < 1e-3:
        raise SystemExit(f"GPU features differ from WhisperFeatureExtractor's by {info['feature_check_max_diff']}")
    log(f"GPU log-mel features match WhisperFeatureExtractor's (max difference {info['feature_check_max_diff']:.2e})")

    def check_prompt(m, rows, dtype):
        probe = FirstInput()
        m.eval()
        with torch.inference_mode():
            m.generate(input_features=features(rows[:1], dtype), max_new_tokens=2, num_beams=1, use_cache=True,
                       logits_processor=LogitsProcessorList([probe]))
        if probe.ids != PROMPT:
            raise SystemExit(f"generate starts with {probe.ids}, not {PROMPT}: the prompt is not the trained one")
        return probe.ids

    check_rows = dev_cv or dev_spring
    info["prompt_check"] = check_prompt(model, check_rows, torch.float32)
    log(f"prompt check: generate starts with {info['prompt_check']}")

    def transcribe_rows(rows):
        """Greedy transcriptions of rows (in their order), with the model in eval mode."""
        model.eval()
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["audio"]))
        hyps = [None] * len(rows)
        for i in range(0, len(order), eval_bs):
            idx = order[i:i + eval_bs]
            with torch.inference_mode():
                feats = features([rows[j] for j in idx])  # float32, as in training
                with torch.autocast("cuda", dtype=amp_dtype):
                    ids = model.generate(input_features=feats, num_beams=1, use_cache=True,
                                         max_new_tokens=int(cfg["max_new_tokens"]))
            for j, text in zip(idx, processor.batch_decode(ids, skip_special_tokens=True), strict=True):
                hyps[j] = ci.strip_control_tokens(text)[0]
        model.train()
        return hyps

    def make_batch(rows):
        dec, tgt = zip(*(label_ids(it["ids"]) for it in rows), strict=True)
        return (pad_int16(rows).pin_memory(), torch.tensor(pad(dec, EOT)).pin_memory(),
                torch.tensor(pad(tgt, IGNORE)).pin_memory())

    base, head = model.base_model, model.get_output_embeddings()  # WhisperModel and proj_out

    def forward_backward(batch, scale=None):
        """Loss and gradients of one batch. The output layer runs only where there is a target: the logits of a whole
        padded batch (batch x 448 x 51865 floats) would take gigabytes. Checked against the full model below."""
        audio, dec, tgt = (x.to(device, non_blocking=True) for x in batch)
        feats = log_mel(audio)
        keep = tgt != IGNORE
        with torch.autocast("cuda", dtype=amp_dtype):
            hidden = base(input_features=feats, decoder_input_ids=dec).last_hidden_state
            logits = head(hidden[keep])
        loss = F.cross_entropy(logits.float(), tgt[keep])
        (scale(loss) if scale else loss).backward()
        return loss.detach()

    by_length = sorted(train_items, key=lambda it: len(it["ids"]))
    model.eval()
    with torch.no_grad():  # the longest and the shortest label, so that the padding is checked too
        audio, dec, tgt = (x.to(device) for x in make_batch([by_length[-1], by_length[0]]))
        feats = log_mel(audio)
        logits = model(input_features=feats, decoder_input_ids=dec).logits
        full = float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                     ignore_index=IGNORE))
        keep = tgt != IGNORE
        short = float(F.cross_entropy(head(base(input_features=feats, decoder_input_ids=dec).last_hidden_state[keep])
                                      .float(), tgt[keep]))
        del audio, dec, tgt, feats, logits, keep
    info["loss_check"] = {"full_model": full, "forward_backward": short}
    if not abs(full - short) <= 1e-3 * max(1.0, abs(full)):
        raise SystemExit(f"forward_backward's loss {short} is not the full model's {full}")
    log(f"loss check: {short:.5f} from forward_backward, {full:.5f} from the full model")

    # -- 4. batch size: training speed per candidate, forward and backward only (no optimizer step); the peak memory
    # also counts a batch of the longest labels, and AdamW's state (two float32 copies of the weights, made at the first
    # optimizer step), which the sweep does not make
    model.train()
    adamw_bytes = 2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    info["adamw_state_gb"] = round(adamw_bytes / 1e9, 2)
    srng = random.Random(cfg["seed"] + 1)
    sweep = []
    for b in sorted(int(x) for x in cfg["batch_candidates"]):
        if b > len(train_items):
            break
        rec = {"batch": b}
        try:
            n_timed = max(3, math.ceil(128 / b))
            batches_ = [make_batch(srng.sample(train_items, b)) for _ in range(2 + n_timed)]
            torch.cuda.reset_peak_memory_stats()
            for k, batch in enumerate(batches_):
                if k == 2:
                    torch.cuda.synchronize()
                    t0 = time.time()
                forward_backward(batch)
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            rec["clips_per_s"] = round(b * n_timed / (time.time() - t0), 2)
            forward_backward(make_batch(by_length[-b:]))
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            rec["mem_share"] = round((torch.cuda.max_memory_allocated() + adamw_bytes) / gpu_mem, 3)
        except torch.cuda.OutOfMemoryError:
            rec = {"batch": b, "error": "out of memory"}
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        sweep.append(rec)
        log(f"batch {b}: " + (f"{rec['clips_per_s']} clips/s, peak memory with AdamW's state {rec['mem_share']:.0%} "
                              f"of the GPU" if "clips_per_s" in rec else rec["error"]))
        if "error" in rec:
            break
    bs = choose_batch(sweep, float(cfg["batch_threshold"]), float(cfg["batch_mem_share"]))
    if bs is None:
        raise SystemExit(f"no batch size works: {sweep}")
    accum = accumulation(bs, cfg["effective_batch"], cfg["grad_accum"])
    info["batch_sweep"] = sweep

    # -- 5. the plan, in epochs
    steps_per_epoch = max(1, len(train_items) // (bs * accum))
    epochs = float(cfg["epochs"])
    total = max(1, round(epochs * steps_per_epoch))
    warmup = max(1, round(float(cfg["warmup_fraction"]) * total))
    first_eval = min(int(cfg["first_eval_step"]), total)
    measure_to = min(first_eval + int(cfg["measure_steps"]), total)
    eval_every = max(1, round(steps_per_epoch * float(cfg["eval_every_epochs"])))
    eval_points = eval_points_for(steps_per_epoch, total, float(cfg["eval_every_epochs"]), first_eval)
    plan = {"batch_size": bs, "grad_accum": accum, "lr": float(cfg["lr"]), "warmup_steps": warmup,
            "epochs": epochs, "steps_per_epoch": steps_per_epoch, "total_steps": total, "eval_points": eval_points,
            "train_clips": len(train_items), "loader_threads": loader_threads,
            "snapshot_every_minutes": float(cfg["snapshot_every_minutes"])}
    info["plan"], info["evals"], info["snapshots"] = plan, [], []
    save_info()
    log(f"plan: batch {bs}{f' x {accum} accumulated' if accum > 1 else ''} (the smallest within "
        f"{cfg['batch_threshold']:.0%} of the fastest in the sweep), "
        f"peak learning rate {cfg['lr']:g}, warm-up {warmup} steps ({cfg['warmup_fraction']:.0%}), {epochs:g} epochs "
        f"= {total} steps of {bs * accum} clips; dev transcription at step {first_eval} and every "
        f"{cfg['eval_every_epochs']:g} epoch; snapshots every {cfg['snapshot_every_minutes']:g} min")

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)  # bf16 needs no loss scaling
    rng = random.Random(cfg["seed"])

    def batches():
        while True:  # epochs; the last incomplete batch of each is skipped
            order = list(range(len(train_items)))
            rng.shuffle(order)
            for i in range(0, len(order) - bs + 1, bs):
                yield [train_items[j] for j in order[i:i + bs]]

    tlog = open(out_dir / "train_log.csv", "w", encoding="utf-8", newline="")
    tlog_writer = csv.writer(tlog, lineterminator="\n")
    tlog_writer.writerow(["step", "epoch", "minutes", "lr", "loss", "grad_norm", "clips_per_s", "data_wait_pct",
                          "gpu_util_pct", "gpu_mem_gb", "loss_scale"])
    dev_file = open(out_dir / "dev_predictions.csv", "w", encoding="utf-8", newline="")
    dev_writer = csv.writer(dev_file, lineterminator="\n")
    dev_writer.writerow(["step", "set", "clip", "reference", "hypothesis"])
    best = {"wer": float("inf"), "step": 0}
    best_state = None
    snapshot_files: list = []
    timing = {"eval_s": None, "rate": None, "snapshot_s": 10.0}

    def cpu_state():
        return {k: v.detach().to("cpu", torch.float16, copy=True) for k, v in model.state_dict().items()}

    def export(state, folder):
        """A Hugging Face model folder from a float16 state dict."""
        from safetensors.torch import save_file

        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        save_file({k: v.contiguous() for k, v in state.items() if k != TIED_KEY}, str(folder / "model.safetensors"),
                  metadata={"format": "pt"})
        model.config.use_cache = True
        try:
            model.config.save_pretrained(folder)
        finally:
            model.config.use_cache = False
        model.generation_config.save_pretrained(folder)
        processor.save_pretrained(folder)

    def snapshot(step, state=None):
        """The current weights (or state, float16) as snapshot-STEP.tar parts, listed in snapshot.sha256."""
        t0 = time.time()
        folder = work_dir / "snapshot" / f"{cfg['label']}-step{step}"
        export(cpu_state() if state is None else state, folder)
        tar_path = out_dir / f"snapshot-{step:06d}.tar"
        pack_folder(folder, tar_path)
        shutil.rmtree(folder)
        parts = split_into_parts(tar_path)
        write_sha256_list(out_dir / "snapshot.sha256", parts)
        snapshot_files.append(parts)
        while len(snapshot_files) > 2:  # keep the one before, in case a copy of it is still running
            for _sha, name in snapshot_files.pop(0):
                (out_dir / name).unlink(missing_ok=True)
        timing["snapshot_s"] = time.time() - t0
        info["snapshots"].append({"step": step, "parts": len(parts), "seconds": round(timing["snapshot_s"], 1),
                                  "minutes_since_start": round((time.time() - t_start) / 60, 1),
                                  **({"kept_weights": True} if state is not None else {})})
        save_info()
        log(f"snapshot of step {step}: {len(parts)} parts, listed in snapshot.sha256")

    def dev_eval(step):
        nonlocal best, best_state
        t0 = time.time()
        result = {"step": step}
        dev_sets = [("cv", dev_cv), ("spring", dev_spring)]
        if dev_fleurs:
            dev_sets.append(("fleurs", dev_fleurs))
        for name, rows in dev_sets:
            if not rows:
                continue
            hyps = transcribe_rows(rows)
            result[name] = word_error_rate([(it["text"], h) for it, h in zip(rows, hyps)], normalize)
            dev_writer.writerows([step, name, it["id"], it["text"], h] for it, h in zip(rows, hyps))
        dev_file.flush()
        wers = [result[s]["wer"] for s, _ in dev_sets if s in result and result[s]["wer"] is not None]
        if not wers:
            raise SystemExit("no dev clips with words to choose the weights by")
        result["mean_wer"] = sum(wers) / len(wers)
        timing["eval_s"] = time.time() - t0
        timing["rate"] = timing["eval_s"] / max(dev_audio_s, 1.0)
        result["seconds"] = round(timing["eval_s"], 1)
        if result["mean_wer"] < best["wer"]:
            best = {"wer": result["mean_wer"], "step": step}
            best_state = cpu_state()
        info["evals"].append(result)
        info["best"] = best
        save_info()
        log(f"dev at step {step}: " + ", ".join(f"{s} WER {result[s]['wer']:.4f}" for s, _ in dev_sets
                                                  if s in result) + f"; mean {result['mean_wer']:.4f} "
            f"(best {best['wer']:.4f} at step {best['step']}); {timing['eval_s']:.0f} s")

    def post_seconds():
        """Seconds that the export, our model's test sets and the baselines need, from the last dev transcription's
        speed (seconds per second of audio; Whisper-medium decodes about speed_factor times slower)."""
        audio, runs = sum(test_audio.values()), len(test_audio)
        s = float(cfg["export_s"]) + float(cfg["test_fetch_s"]) + timing["rate"] * audio + cfg["per_run_s"] * runs
        for spec in cfg["baselines"]:
            s += timing["rate"] * audio * float(spec.get("speed_factor", 1.0)) + cfg["per_run_s"] * runs
            if "zip" in spec:
                s += float(cfg["zip_fetch_s"])
        return s * float(cfg["post_margin"])

    def project(step, sec_per_step, now, why):
        """Logs the projected finish time; shortens training if the run would pass end_by. Returns the new total."""
        snap_every = float(cfg["snapshot_every_minutes"]) * 60
        post = post_seconds()
        evals_left = sum(p > step for p in eval_points)
        train_left = (total - step) * sec_per_step + evals_left * timing["eval_s"] + \
            timing["snapshot_s"] * (total - step) * sec_per_step / snap_every
        new_total = total
        if end_by is not None and now + train_left + post > end_by:
            fit = steps_that_fit(end_by - now - post, sec_per_step, timing["eval_s"], eval_every,
                                 timing["snapshot_s"], snap_every)
            new_total = max(step, step + fit)
        proj = {"at_step": step, "why": why, "sec_per_step": round(sec_per_step, 4),
                "clips_per_s": round(bs * accum / sec_per_step, 1), "post_training_minutes": round(post / 60, 1),
                "train_ends": utc(now + train_left), "all_ends": utc(now + train_left + post),
                "limit": utc(end_by) if end_by else None}
        if new_total < total:
            proj.update({"shortened_from_steps": total, "shortened_to_steps": new_total,
                         "shortened_to_epochs": round(new_total / steps_per_epoch, 2)})
        info.setdefault("projections", []).append(proj)
        save_info()
        log(f"projection at step {step} ({why}): {sec_per_step:.3f} s per step ({proj['clips_per_s']} clips/s); "
            f"training ends {proj['train_ends']}, test sets and baselines (about {proj['post_training_minutes']} min) "
            f"end {proj['all_ends']}; limit {proj['limit']}" +
            (f". SHORTENED to {new_total} steps ({proj['shortened_to_epochs']} epochs) to end in time"
             if new_total < total else ""))
        return new_total

    log(f"training: {len(train_items)} clips, batch {bs} x {accum}, {steps_per_epoch} steps per epoch, {total} steps")
    prefetch = Prefetch(make_batch, batches(), workers=loader_threads,
                        depth=2 * loader_threads)
    model.train()
    t_train0 = time.time()
    step, loss_sum, loss_n, gnorm, lr = 0, torch.zeros((), device=device), 0, 0.0, 0.0
    t_log, t_snapshot, t_measure, wait_mark = time.time(), None, None, 0.0
    n_since_log = 0
    stopped = "steps done"
    sec_per_step = None
    try:
        while step < total:
            if end_by is not None and sec_per_step is not None and \
                    time.time() + sec_per_step + timing["eval_s"] + post_seconds() > end_by:
                stopped = "time limit"
                log("time is up for training")
                break
            for _ in range(accum):
                loss_sum += forward_backward(prefetch.get(), scale=lambda x: scaler.scale(x / accum))
                loss_n += 1
            lr = lr_at(step + 1, float(cfg["lr"]), warmup, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            n_since_log += 1
            now = time.time()
            if now - t_log >= 60 or step == total or step == first_eval:
                mean_loss = (loss_sum / max(loss_n, 1)).item()
                if mean_loss != mean_loss or mean_loss in (float("inf"), float("-inf")):
                    raise SystemExit(f"loss is {mean_loss} at step {step}")
                now = time.time()
                wait_pct = 100 * (prefetch.wait_s - wait_mark) / max(now - t_log, 1e-6)
                row = [step, round(step / steps_per_epoch, 3), round((now - t_train0) / 60, 2), f"{lr:.3e}",
                       round(mean_loss, 4), round(float(gnorm), 3), round(n_since_log * bs * accum / (now - t_log), 1),
                       round(wait_pct, 1), gpu_utilization(), round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       scaler.get_scale()]
                tlog_writer.writerow(row)
                tlog.flush()
                log(f"step {step}/{total} epoch {row[1]} loss {row[4]} lr {row[3]} {row[6]} clips/s, waited for data "
                    f"{row[7]}% of the time, GPU {row[8]}% busy")
                loss_sum.zero_()
                loss_n, n_since_log, t_log, wait_mark = 0, 0, time.time(), prefetch.wait_s
            if step == first_eval:
                dev_eval(step)
                snapshot(step)
                t_snapshot = time.time()
                info["first_check"] = {"step": step, "minutes_since_start": round((time.time() - t_start) / 60, 1)}
                log(f"fail-early check done {info['first_check']['minutes_since_start']} min after colab_train.py "
                    f"started: a training step, a dev transcription and a snapshot")
                save_info()
                torch.cuda.synchronize()
                t_measure = time.time()
            elif step in eval_points:
                dev_eval(step)
                if sec_per_step is not None:
                    total = project(step, sec_per_step, time.time(), "after a dev transcription")
                    eval_points = sorted({p for p in eval_points if p < total} | {total})
                    plan.update({"total_steps": total, "eval_points": eval_points})
            if step == measure_to and t_measure is not None and step > first_eval:
                torch.cuda.synchronize()
                sec_per_step = max((time.time() - t_measure) / (measure_to - first_eval), 1e-4)
                total = project(step, sec_per_step, time.time(), "speed measured")
                eval_points = sorted({p for p in eval_points if p < total} | {total})
                plan.update({"total_steps": total, "eval_points": eval_points,
                             "epochs_planned": round(total / steps_per_epoch, 2)})
                save_info()
            if t_snapshot is not None and step < total and \
                    time.time() - t_snapshot >= float(cfg["snapshot_every_minutes"]) * 60:
                snapshot(step)
                t_snapshot = time.time()
        if not info["evals"] or info["evals"][-1]["step"] != step:
            dev_eval(step)
    finally:
        prefetch.close()
        tlog.close()
        dev_file.close()
    plan.update({"steps_done": step, "stopped": stopped, "train_minutes": round((time.time() - t_train0) / 60, 1),
                 "epochs_done": round(step / steps_per_epoch, 2),
                 "data_wait_pct": round(100 * prefetch.wait_s / max(time.time() - t_train0, 1e-6), 1)})
    save_info()
    log(f"training ended after {step} steps, {plan['epochs_done']} epochs ({stopped}); best dev mean WER "
        f"{best['wer']:.4f} at step {best['step']}")
    # The kept weights leave the machine now, not only after the test sets: as a snapshot, which the job copies within
    # minutes. A snapshot taken at the kept step holds these very weights (it follows that step's dev transcription).
    same = [parts for parts in snapshot_files if parts[0][1].startswith(f"snapshot-{best['step']:06d}.")]
    if same:
        write_sha256_list(out_dir / "snapshot.sha256", same[-1])
        log(f"the snapshot of step {best['step']} holds the kept weights: listed again in snapshot.sha256")
    else:
        snapshot(best["step"], best_state)

    # -- 8. the kept weights as a model folder, checked by loading it back
    del optimizer, prefetch
    model.to("cpu")
    torch.cuda.empty_cache()
    model_dir = work_dir / "model" / cfg["label"]
    export(best_state, model_dir)
    loaded, loading = WhisperForConditionalGeneration.from_pretrained(str(model_dir), output_loading_info=True)
    missing = set(loading.get("missing_keys", [])) - {TIED_KEY}
    problems = {k: v for k, v in loading.items() if k != "missing_keys" and v}
    if missing or problems:
        raise SystemExit(f"the saved model does not load cleanly: missing {sorted(missing)[:5]}, {problems}")
    state = loaded.state_dict()
    differ = [k for k, v in best_state.items() if not torch.equal(state[k].to(torch.float16), v)]
    if differ:
        raise SystemExit(f"the saved model differs from the kept weights in {differ[:5]}")
    # The prompt from the saved generation config alone, as anyone who loads the model gets it. If it is wrong, the
    # model is still packed and scored (with the prompt set explicitly), and the run ends as not done.
    failed = []
    loaded.half().to(device)
    try:
        info["export_prompt_check"] = check_prompt(loaded, check_rows, torch.float16)
    except (Exception, SystemExit) as e:
        info["export_prompt_check"] = f"FAILED: {type(e).__name__}: {e}"
        failed.append("export prompt check")
        log(f"the saved generation config does not give the trained prompt: {e}")
    del loaded, state
    torch.cuda.empty_cache()
    pack_folder(model_dir, out_dir / "model.tar")
    model_parts = split_into_parts(out_dir / "model.tar")
    outputs = list(model_parts)
    for name in ("train_log.csv", "dev_predictions.csv", "train_items.csv.gz"):
        outputs.append((sha256_of(out_dir / name), name))
    if (out_dir / "dev_fleurs.csv").is_file():
        outputs.append((sha256_of(out_dir / "dev_fleurs.csv"), "dev_fleurs.csv"))
    write_sha256_list(out_dir / "outputs.sha256", outputs)
    info["outputs"] = [name for _sha, name in outputs]
    info["model"] = {"folder": model_dir.name, "parts": len(model_parts), "best": best}
    save_info()
    log(f"saved the weights of step {best['step']} as {model_dir.name}: {len(model_parts)} parts, loads cleanly, "
        f"prompt {info['export_prompt_check']}")
    del model, best_state

    # -- 9. test sets: our model on each, then the baselines on each
    info["tests"], info["baseline_runs"] = {}, {}

    def add_output(name):
        outputs.append((sha256_of(out_dir / name), name))
        write_sha256_list(out_dir / "outputs.sha256", outputs)
        info["outputs"] = [n for _sha, n in outputs]

    def run_models(subset, models, tag, out_name, max_new_tokens, batch_size):
        """colab_infer.transcribe on the extracted test set; its predictions go to out_name and predictions.csv."""
        wdir = Path("/content/odia/eval") / subset
        out = wdir / f"out-{tag}"
        eval_cfg = {"work_dir": str(wdir), "out_dir": str(out), "batch_size": batch_size,
                    "max_new_tokens": max_new_tokens, "models": models}
        cfg_path = wdir / f"eval_config-{tag}.json"
        cfg_path.write_text(json.dumps(eval_cfg, indent=1), encoding="utf-8")
        saved_env = os.environ.get("ODIA_INFER_CONFIG")
        os.environ["ODIA_INFER_CONFIG"] = str(cfg_path)
        error = None
        try:
            ci.transcribe()
        except SystemExit as e:  # a model failed: keep what the others wrote, then report it
            error = e
        finally:
            if saved_env is None:
                os.environ.pop("ODIA_INFER_CONFIG", None)
            else:
                os.environ["ODIA_INFER_CONFIG"] = saved_env
        rows = []
        if (out / "predictions.csv").exists():
            shutil.copyfile(out / "predictions.csv", out_dir / out_name)
            with open(out / "predictions.csv", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))[1:]
            with open(out_dir / "predictions.csv", "a", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
            add_output(out_name)
        if error is not None:
            raise error
        sub_info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
        fetch_spec = wdir / "fetch.json"
        if fetch_spec.exists():  # the clips are here now: the next model on this set need not fetch them again
            fetch_spec.rename(wdir / "fetch.done.json")
        return sub_info, len(rows)

    ours = [{"label": cfg["label"], "name": str(model_dir),
             "generation_config": {"forced_decoder_ids": FORCED_DECODER_IDS, "task": None, "language": None},
             "generate": {"use_cache": True, "num_beams": 1}}]
    for subset in bundle.get("tests", []):
        t0 = time.time()
        record = {}
        info["tests"][subset] = record
        try:
            wdir = Path("/content/odia/eval") / subset
            if wdir.exists():
                shutil.rmtree(wdir)
            wdir.mkdir(parents=True)
            with tarfile.open(work_dir / "tests" / f"{subset}.tar") as tar:
                tar.extractall(wdir, filter="data")
            with open(wdir / "clips.csv", encoding="utf-8", newline="") as f:
                clips = list(csv.DictReader(f))
            if cfg["test_limit"] is not None:
                clips = clips[:int(cfg["test_limit"])]
                with open(wdir / "clips.csv", "w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["clip", "duration_s"], lineterminator="\n",
                                            extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(clips)
                fetch_path = wdir / "fetch.json"
                if fetch_path.exists():
                    spec = json.loads(fetch_path.read_text(encoding="utf-8"))
                    if spec["kind"] == "zip":
                        names = {r["clip"] for r in clips}
                        spec["files"] = [f for f in spec["files"] if f[1] in names]
                        fetch_path.write_text(json.dumps(spec), encoding="utf-8")
            record["clips"] = len(clips)
            log(f"{subset}: transcribing {len(clips)} clips with {cfg['label']}")
            sub_info, n_rows = run_models(subset, ours, "ours", f"predictions-{subset}.csv",
                                          int(cfg["max_new_tokens"]), test_bs)
            record.update({k: v for k, v in sub_info["models"][0].items() if k in ("infer_s", "real_time_factor",
                                                                                   "peak_gpu_mem_gb", "load_s")})
            record["rows"] = n_rows
        except (Exception, SystemExit) as e:
            record["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            failed.append(subset)
            log(f"{subset}: FAILED: {e}")
        record["seconds"] = round(time.time() - t0, 1)
        save_info()

    baselines = []
    for spec in cfg["baselines"]:
        spec = dict(spec)
        spec.pop("speed_factor", None)
        if "zip" in spec:  # fetch a checkpoint that is not on the Hub once, for all test sets
            dest = Path("/content/odia/models") / spec["label"]
            try:
                log(f"{spec['label']}: fetching the checkpoint once for all test sets")
                info["baseline_runs"][spec["label"] + " fetch"] = ci.fetch_zip_files(spec.pop("zip"), dest, log)
                spec["name"] = str(dest)
            except (Exception, SystemExit) as e:
                info["baseline_runs"][spec["label"] + " fetch"] = {"error": f"{type(e).__name__}: {e}"}
                failed.append(f"{spec['label']} fetch")
                log(f"{spec['label']}: FAILED to fetch: {e}")
                continue
        baselines.append(spec)
    if baselines:
        top_tokens = min(int(s["generate"]["max_new_tokens"]) for s in baselines)
        factors = sum(float(s.get("speed_factor", 1.0)) for s in cfg["baselines"])
        for subset in bundle.get("tests", []):
            if subset in failed:
                continue
            need = timing["rate"] * test_audio[subset] * factors * float(cfg["post_margin"]) + 60 * len(baselines)
            if end_by is not None and time.time() + need > end_by:
                info["baseline_runs"][subset] = {"skipped": f"not enough time left (needs about {need / 60:.0f} min)"}
                failed.append(f"baselines on {subset} (time)")
                log(f"baselines on {subset}: skipped, about {need / 60:.0f} min needed and not left")
                save_info()
                continue
            t0 = time.time()
            try:
                log(f"{subset}: transcribing with {', '.join(s['label'] for s in baselines)}")
                sub_info, n_rows = run_models(subset, baselines, "baselines", f"predictions-baselines-{subset}.csv",
                                              top_tokens, test_bs)
                info["baseline_runs"][subset] = {
                    "rows": n_rows, "seconds": round(time.time() - t0, 1),
                    "models": [{k: v for k, v in m.items() if k in ("label", "generate", "infer_s", "real_time_factor",
                                                                     "load_s", "error")}
                               for m in sub_info["models"]]}
            except (Exception, SystemExit) as e:
                info["baseline_runs"][subset] = {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                                                 "seconds": round(time.time() - t0, 1)}
                failed.append(f"baselines on {subset}")
                log(f"baselines on {subset}: FAILED: {e}")
            save_info()
    info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    info["minutes"] = round((time.time() - t_start) / 60, 1)
    save_info()
    if failed:
        raise SystemExit(f"not done: {', '.join(failed)} (the model and the other results are saved)")
    log(f"all done; outputs in {out_dir}")


if __name__ == "__main__":
    main()
