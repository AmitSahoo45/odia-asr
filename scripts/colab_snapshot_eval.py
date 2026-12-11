"""Score saved training snapshots on the dev set and on the test sets. Runs on the Colab GPU machine as notebook cells;
scripts/colab_snapshot_eval_job.sh sends it with colab exec, once with ODIA_SNAP_MODE=prep, then once per snapshot.

ODIA_SNAP_MODE=prep: unpacks /content/odia/snapeval/upload.tar (scripts/snapshot_eval.py pack makes it). Test sets:
  extracts each into /content/odia/eval/SUBSET and fetches its clips, as colab_train.py's test phase does before its
  first model (fetch.json then becomes fetch.done.json). Dev set: fetches the SPRING-INX validation parquet files that
  spring.json pins (sha256 checked), checks that colab_train.py's rules choose exactly the SPRING-INX clips of dev.csv,
  in its order and with its texts, and decodes the 150 Common Voice and 150 SPRING-INX dev clips as colab_train.py did
  (16-bit samples). Writes prep.json (ok true or false), prep_log.txt and dev_audio.npz in /content/odia/snapeval.
ODIA_SNAP_MODE=score, ODIA_SNAP_STEP=N, ODIA_SNAP_LABEL=LABEL: checks the parts in parts/step-N against the
  snapshot's own sha256 list (snapshot.sha256, uploaded with them) and unpacks the model folder LABEL-stepN.
  Dev set: as colab_train.py's dev_eval (float32 weights, log-mel features made on the GPU and checked against
  WhisperFeatureExtractor, bf16 autocast on GPUs of compute capability 8 or more and fp16 autocast below, greedy,
  use_cache, max_new_tokens 445, batch 64 on GPUs with 40 GB or more and 32 below, each set sorted by length); the mean
  of the Common Voice and SPRING-INX WERs chooses the snapshot. Test sets: colab_infer.transcribe with the model folder,
  as colab_train.py's test phase does with its saved model (float16 weights, the forced prompt
  <|startoftranscript|><|transcribe|><|notimestamps|>, greedy, max_new_tokens 445, the same batch size). The
  predictions are labelled LABEL-stepN. Writes in /content/odia/out/snapeval/step-N: dev_predictions.csv,
  dev_scores.json, predictions-SUBSET.csv, run_info.json, log.txt and, last, outputs.sha256 (sha256sum format, every
  other file there); prints odia-snapshot-done N, or odia-snapshot-failed N after writing what it has. The parts are
  deleted only after a step is done, so that the step can run again; the model folder is deleted in either case.
The weights are the snapshot's float16 copy; during training the dev set was transcribed from the float32 weights.
If $ODIA_MAX_SECONDS is set, the kernel ends itself with exit code 124 after that many seconds.
As colab_train.py, this file is sent as one notebook cell: no "from __future__" import, no __file__, ASCII only.
"""

import csv
import gc
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

BASE = Path("/content/odia/snapeval")
DATA = BASE / "data"
PARTS = BASE / "parts"
MODELS = BASE / "models"
EVAL = Path("/content/odia/eval")  # where colab_train.py's test phase extracts the test sets
OUT_ROOT = Path("/content/odia/out/snapeval")
SAMPLE_RATE = 16000
SEED = 0  # colab_train.py's defaults, which run B's config kept: seed, dev_spring_clips, max_audio_s
DEV_SPRING_CLIPS = 150
MAX_AUDIO_S = 30.0
PART_LINE = re.compile(r"([0-9a-f]{64})  (snapshot-([0-9]{6})\.tar\.part([0-9]{3}))")
# what colab_train.py's export writes under transformers 5.24.1 (the feature extractor's settings are in
# processor_config.json: there is no preprocessor_config.json)
MODEL_FILES = ("model.safetensors", "config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
               "tokenizer_config.json")


def start_time_limit():
    """Ends this process (the kernel) with exit code 124 after $ODIA_MAX_SECONDS seconds. Returns the timer or None."""
    limit = os.environ.get("ODIA_MAX_SECONDS")
    if not limit:
        return None
    timer = threading.Timer(float(limit), os._exit, (124,))
    timer.daemon = True
    timer.start()
    return timer


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def modules():
    """colab_train.py (for its helpers and constants), colab_infer.py and normalize, from the unpacked code/ folder."""
    code = DATA / "code"
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import colab_infer as ci
    from odia_asr.normalize import normalize

    spec = importlib.util.spec_from_file_location("colab_train_helpers", code / "colab_train.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)  # defines functions and constants only: its main() runs only as __main__
    return ct, ci, normalize


def read_dev():
    """dev.csv as (Common Voice rows, SPRING-INX rows), each a list of {"set", "clip", "reference"} in file order."""
    with open(DATA / "dev.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    cv = [r for r in rows if r["set"] == "cv"]
    spring = [r for r in rows if r["set"] == "spring"]
    if rows != cv + spring or not cv or not spring:
        raise SystemExit("dev.csv must hold the Common Voice rows first, then the SPRING-INX rows")
    return cv, spring


# ---- prep ----

def prep() -> None:
    t0 = time.time()
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "prep.json").unlink(missing_ok=True)
    log = Log(BASE / "prep_log.txt")
    info = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "tests": {}}
    try:
        if DATA.exists():
            shutil.rmtree(DATA)
        DATA.mkdir(parents=True)
        with tarfile.open(BASE / "upload.tar") as tar:
            tar.extractall(DATA, filter="data")
        log(f"unpacked {BASE / 'upload.tar'} into {DATA}")
        ct, ci, normalize = modules()
        prep_tests(ci, log, info)
        prep_dev(ct, ci, normalize, log, info)
    except (Exception, SystemExit) as e:
        info["ok"] = False
        info["error"] = traceback.format_exc()
        write_json(BASE / "prep.json", info)
        log(f"prep FAILED: {type(e).__name__}: {e}\n{info['error']}")
        raise SystemExit(f"prep failed: {e}") from None
    info["ok"] = True
    info["seconds"] = round(time.time() - t0, 1)
    write_json(BASE / "prep.json", info)
    log(f"prep done in {info['seconds']} s")
    print("odia-prep-done", flush=True)


def prep_tests(ci, log, info) -> None:
    """Each test set extracted into EVAL/SUBSET with its clips fetched, as colab_train.py's test phase leaves it after
    its first model."""
    bundle = json.loads((DATA / "bundle.json").read_text(encoding="utf-8"))
    for subset in bundle["tests"]:
        t0 = time.time()
        wdir = EVAL / subset
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True)
        with tarfile.open(DATA / "tests" / f"{subset}.tar") as tar:
            tar.extractall(wdir, filter="data")
        with open(wdir / "clips.csv", encoding="utf-8", newline="") as f:
            clips = list(csv.DictReader(f))
        fetched = ci.fetch_clips(wdir, clips, log)
        if fetched is not None:
            (wdir / "fetch.json").rename(wdir / "fetch.done.json")
        missing = [r["clip"] for r in clips if not (wdir / "clips" / r["clip"]).is_file()]
        if missing:
            raise SystemExit(f"{subset}: {len(missing)} clips are missing, e.g. {missing[:3]}")
        info["tests"][subset] = {"clips": len(clips), "fetch": fetched, "seconds": round(time.time() - t0, 1)}
        log(f"{subset}: {len(clips)} clips ready in {info['tests'][subset]['seconds']} s")


def prep_dev(ct, ci, normalize, log, info) -> None:
    """The dev clips' 16-bit audio, decoded as colab_train.py decoded it, after checking that its rules choose
    exactly dev.csv's SPRING-INX clips."""
    import librosa
    import numpy as np
    import pyarrow.parquet as pq

    spring = json.loads((DATA / "spring.json").read_text(encoding="utf-8"))
    dev_cv, dev_spring = read_dev()
    # SPRING-INX validation clips that colab_train.py keeps: not in spring.json's exclusions, at most max_audio_s, text
    # that normalises to something (its token limit leaves out only clips that the exclusions already hold), in the
    # order of the parquet files
    excluded = spring.get("exclude_validation", {})
    max_samples = int(MAX_AUDIO_S * SAMPLE_RATE)
    wanted = {r["clip"] for r in dev_spring}
    valid, kept, other_format = [], {}, 0
    folder = BASE / "parquet"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    columns = [spring["id_column"], spring["text_column"], spring["audio_column"]]
    for f in spring["validation"]:
        dest = folder / f["url"].rsplit("/", 1)[-1]
        ci.download(f["url"], dest, int(f["size"]), f["sha256"])
        log(f"downloaded {dest.name} ({int(f['size']) / 1e6:.0f} MB, sha256 checked)")
        for batch in pq.ParquetFile(dest).iter_batches(columns=columns, batch_size=128):
            ids = batch.column(spring["id_column"]).to_pylist()
            texts = batch.column(spring["text_column"]).to_pylist()
            audio = batch.column(spring["audio_column"]).field("bytes").to_pylist()
            for uid, text, data in zip(ids, texts, audio, strict=True):
                text = text or ""
                samples = ct.wav_int16(data)
                if samples is None:  # not 16-bit mono 16 kHz: decoded as colab_train.py does
                    other_format += 1
                    y, _sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
                    samples = ct.to_int16(y)
                if uid in excluded or len(samples) > max_samples or not normalize(text):
                    continue
                valid.append(uid)
                if uid in wanted:
                    kept.setdefault(uid, []).append((text, samples))
        dest.unlink()
    chosen = set(ct.hash_order(valid, SEED)[:DEV_SPRING_CLIPS])
    order = [uid for uid in valid if uid in chosen]
    if order != [r["clip"] for r in dev_spring]:
        raise SystemExit(f"colab_train.py's rules choose other SPRING-INX dev clips than dev.csv: "
                         f"{len(order)} chosen, {len(set(order) & wanted)} of them in dev.csv")
    spring_audio = []
    for r in dev_spring:
        (text, samples), = kept[r["clip"]]  # exactly one row with this id, or the order check above failed
        if text != r["reference"]:
            raise SystemExit(f"{r['clip']}: its text in the parquet files is not dev.csv's reference")
        spring_audio.append(samples)
    log(f"SPRING-INX validation: {len(valid)} clips kept by colab_train.py's rules; the {len(order)} it chooses are "
        f"dev.csv's, in order, with the same texts ({time.time() - t0:.0f} s)")

    cv_audio = []
    for r in dev_cv:  # as colab_train.py: librosa at 16 kHz, mono, then 16-bit
        y, _sr = librosa.load(str(DATA / "dev" / "cv" / r["clip"]), sr=SAMPLE_RATE, mono=True)
        cv_audio.append(ct.to_int16(y))
    arrays = {f"cv{i}": a for i, a in enumerate(cv_audio)}
    arrays.update({f"spring{i}": a for i, a in enumerate(spring_audio)})
    np.savez(BASE / "dev_audio.npz", **arrays)
    seconds = sum(len(a) for a in cv_audio + spring_audio) / SAMPLE_RATE
    info["dev"] = {"cv": len(cv_audio), "spring": len(spring_audio), "spring_validation_kept": len(valid),
                   "spring_other_format": other_format, "hours": round(seconds / 3600, 3)}
    log(f"dev audio: {len(cv_audio)} Common Voice and {len(spring_audio)} SPRING-INX clips, {seconds / 60:.1f} min")


# ---- score ----

def score(step: int, label: str) -> None:
    t_start = time.time()
    out_dir = OUT_ROOT / f"step-{step}"
    if (out_dir / "outputs.sha256").exists():
        raise SystemExit(f"{out_dir} holds the outputs of an earlier call: not scoring step {step} again")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    log = Log(out_dir / "log.txt")
    info = {"step": step, "label": f"{label}-step{step}", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "tests": {}}
    failed = []
    try:
        prep_info = json.loads((BASE / "prep.json").read_text(encoding="utf-8"))
        if not prep_info.get("ok"):
            raise SystemExit("the prep cell did not finish: nothing to score with")
        ct, ci, normalize = modules()
        folder = unpack_snapshot(step, label, log, info)
        dev_eval(ct, ci, normalize, folder, step, out_dir, log, info)
        failed = run_tests(ct, ci, folder, step, label, out_dir, log, info)
    except (Exception, SystemExit) as e:
        info["error"] = traceback.format_exc()
        failed.append("error")
        log(f"step {step}: FAILED: {type(e).__name__}: {e}\n{info['error']}")
    finally:
        shutil.rmtree(MODELS / f"step-{step}", ignore_errors=True)
        gc.collect()
    info["minutes"] = round((time.time() - t_start) / 60, 1)
    info["status"] = "done" if not failed else "failed: " + ", ".join(failed)
    write_json(out_dir / "run_info.json", info)
    if not failed:
        shutil.rmtree(PARTS / f"step-{step}", ignore_errors=True)  # the parts are on the laptop
        log(f"step {step}: all done in {info['minutes']} min; outputs listed in outputs.sha256")
    else:
        log(f"step {step}: not done ({info['status']}); what there is is listed in outputs.sha256")
    names = sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.name != "outputs.sha256")
    entries = []
    for name in names:
        digest = hashlib.sha256()
        with open(out_dir / name, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        entries.append(f"{digest.hexdigest()}  {name}\n")
    tmp = out_dir / "outputs.sha256.tmp"
    tmp.write_text("".join(entries), encoding="utf-8")
    os.replace(tmp, out_dir / "outputs.sha256")
    if failed:
        print(f"odia-snapshot-failed {step}", flush=True)
        raise SystemExit(f"step {step}: {info['status']}")
    print(f"odia-snapshot-done {step}", flush=True)


def unpack_snapshot(step: int, label: str, log, info) -> Path:
    """Checks every part in PARTS/step-N against snapshot.sha256, joins them and unpacks the model folder."""
    t0 = time.time()
    pdir = PARTS / f"step-{step}"
    entries = []
    for n, line in enumerate((pdir / "snapshot.sha256").read_text(encoding="utf-8").splitlines()):
        m = PART_LINE.fullmatch(line)
        if not m or int(m.group(3)) != step or int(m.group(4)) != n:
            raise SystemExit(f"snapshot.sha256 of step {step}: line {n + 1} is not part {n:03d} of "
                             f"snapshot-{step:06d}.tar")
        entries.append((m.group(1), m.group(2)))
    if not entries:
        raise SystemExit(f"snapshot.sha256 of step {step} lists no parts")
    tar_path = BASE / f"snapshot-{step:06d}.tar"
    with open(tar_path, "wb") as out:
        for sha, name in entries:
            data = (pdir / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise SystemExit(f"{name}: its sha256 is not the one snapshot.sha256 lists")
            out.write(data)
    root = MODELS / f"step-{step}"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    with tarfile.open(tar_path) as tar:
        tar.extractall(root, filter="data")
    tar_path.unlink()
    folder = root / f"{label}-step{step}"
    lacking = [n for n in MODEL_FILES if not (folder / n).is_file()]
    if lacking:
        raise SystemExit(f"the snapshot of step {step} has no {', '.join(lacking)} in {folder.name}")
    info["snapshot"] = {"parts": len(entries), "files": sorted(p.name for p in folder.iterdir()),
                        "seconds": round(time.time() - t0, 1)}
    log(f"step {step}: {len(entries)} parts checked against snapshot.sha256 and unpacked "
        f"({info['snapshot']['seconds']} s)")
    return folder


def dev_eval(ct, ci, normalize, folder: Path, step: int, out_dir: Path, log, info) -> None:
    """The dev set, transcribed as colab_train.py's dev_eval transcribes it during training."""
    import numpy as np
    import torch
    import transformers
    from transformers import LogitsProcessor, LogitsProcessorList, WhisperForConditionalGeneration, WhisperProcessor

    t0 = time.time()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True  # as in training: the log-mel features use float32 matmuls
    torch.backends.cudnn.allow_tf32 = True
    capability = torch.cuda.get_device_capability(0)
    bf16_reported = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if capability[0] >= 8 and bf16_reported else torch.float16
    gpu_mem = torch.cuda.get_device_properties(0).total_memory
    eval_bs = 64 if gpu_mem >= 40e9 else 32
    max_new_tokens = int(ct.MAX_TEXT_TOKENS)
    info["machine"] = {"device": torch.cuda.get_device_name(0), "gpu_mem_gb": round(gpu_mem / 1e9, 1),
                       "compute_capability": f"{capability[0]}.{capability[1]}", "torch": torch.__version__,
                       "transformers": transformers.__version__,
                       "dev_precision": "bf16 autocast" if amp_dtype == torch.bfloat16 else "fp16 autocast",
                       "eval_batch_size": eval_bs, "test_batch_size": eval_bs, "max_new_tokens": max_new_tokens}
    log(f"step {step}: {info['machine']}")

    audio = np.load(BASE / "dev_audio.npz")
    rows_cv, rows_spring = read_dev()
    dev_cv = [{"id": r["clip"], "text": r["reference"], "audio": audio[f"cv{i}"]} for i, r in enumerate(rows_cv)]
    dev_spring = [{"id": r["clip"], "text": r["reference"], "audio": audio[f"spring{i}"]}
                  for i, r in enumerate(rows_spring)]

    processor = WhisperProcessor.from_pretrained(str(folder))
    tok = processor.tokenizer
    for token, want in (("<|startoftranscript|>", ct.SOT), ("<|transcribe|>", ct.TRANSCRIBE),
                        ("<|notimestamps|>", ct.NOTIMESTAMPS), ("<|endoftext|>", ct.EOT)):
        if tok.convert_tokens_to_ids(token) != want:
            raise SystemExit(f"{token} is {tok.convert_tokens_to_ids(token)} in this tokenizer, not {want}")
    model, loading = WhisperForConditionalGeneration.from_pretrained(str(folder), output_loading_info=True)
    missing = set(loading.get("missing_keys", [])) - {ct.TIED_KEY}
    problems = {k: v for k, v in loading.items() if k != "missing_keys" and v}
    if missing or problems:
        raise SystemExit(f"the snapshot does not load cleanly: missing {sorted(missing)[:5]}, {problems}")
    model.float()  # float32 weights, as the training loop held them
    if getattr(model.config, "forced_decoder_ids", None) is not None:
        model.config.forced_decoder_ids = None
    gcfg = model.generation_config
    gcfg.forced_decoder_ids, gcfg.task, gcfg.language = ct.FORCED_DECODER_IDS, None, None
    model.to(device)
    model.eval()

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
        """colab_train.py's log_mel: log-mel features on the GPU from padded 16-bit audio, in float32."""
        with torch.autocast("cuda", enabled=False):
            spec = torch.stft(x.float() / 32768.0, fe.n_fft, fe.hop_length, window=window, return_complex=True)
            mel = torch.clamp(mel_filters.T @ (spec[..., :-1].abs() ** 2), min=1e-10).log10()
            mel = torch.maximum(mel, mel.amax(dim=(1, 2), keepdim=True) - 8.0)
            return (mel + 4.0) / 4.0

    def features(rows, dtype=torch.float32):
        return log_mel(pad_int16(rows).to(device)).to(dtype)

    sample = (dev_cv[:2] + dev_spring[:2])[:4]
    reference = fe([it["audio"].astype(np.float32) / 32768.0 for it in sample], sampling_rate=SAMPLE_RATE,
                   return_tensors="pt").input_features
    feature_diff = float((features(sample).cpu() - reference).abs().max())
    if not feature_diff < 1e-3:
        raise SystemExit(f"GPU features differ from WhisperFeatureExtractor's by {feature_diff}")
    probe = FirstInput()
    with torch.inference_mode():
        model.generate(input_features=features(dev_cv[:1]), max_new_tokens=2, num_beams=1, use_cache=True,
                       logits_processor=LogitsProcessorList([probe]))
    if probe.ids != ct.PROMPT:
        raise SystemExit(f"generate starts with {probe.ids}, not {ct.PROMPT}: the prompt is not the trained one")
    log(f"step {step}: GPU features match WhisperFeatureExtractor's (max difference {feature_diff:.2e}); "
        f"generate starts with {probe.ids}")

    def transcribe_rows(rows):
        """colab_train.py's transcribe_rows: greedy transcriptions of rows (in their order)."""
        model.eval()
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["audio"]))
        hyps = [None] * len(rows)
        for i in range(0, len(order), eval_bs):
            idx = order[i:i + eval_bs]
            with torch.inference_mode():
                feats = features([rows[j] for j in idx])  # float32, as in training
                with torch.autocast("cuda", dtype=amp_dtype):
                    ids = model.generate(input_features=feats, num_beams=1, use_cache=True,
                                         max_new_tokens=max_new_tokens)
            for j, text in zip(idx, processor.batch_decode(ids, skip_special_tokens=True), strict=True):
                hyps[j] = ci.strip_control_tokens(text)[0]
        return hyps

    result ={"step": step, "feature_check_max_diff": feature_diff, "prompt_check": probe.ids}
    with open(out_dir / "dev_predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "set", "clip", "reference", "hypothesis"])
        for name, rows in (("cv", dev_cv), ("spring", dev_spring)):
            hyps = transcribe_rows(rows)
            result[name] = ct.word_error_rate([(it["text"], h) for it, h in zip(rows, hyps)], normalize)
            writer.writerows([step, name, it["id"], it["text"], h] for it, h in zip(rows, hyps))
    wers = [result[s]["wer"] for s in ("cv", "spring") if result[s]["wer"] is not None]
    if not wers:
        raise SystemExit("no dev clips with words")
    result["mean_wer"] = sum(wers) / len(wers)
    result["seconds"] = round(time.time() - t0, 1)
    write_json(out_dir / "dev_scores.json", result)
    info["dev"] = result
    log(f"dev at step {step}: cv WER {result['cv']['wer']:.4f}, spring WER {result['spring']['wer']:.4f}; mean "
        f"{result['mean_wer']:.4f}; {result['seconds']:.0f} s")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def run_tests(ct, ci, folder: Path, step: int, label: str, out_dir: Path, log, info) -> list:
    """Each test set, transcribed by colab_infer.transcribe as colab_train.py's test phase does. Returns the sets that
    failed."""
    import torch

    bundle = json.loads((DATA / "bundle.json").read_text(encoding="utf-8"))
    test_bs = int(info["machine"]["test_batch_size"])
    ours = [{"label": f"{label}-step{step}", "name": str(folder),
             "generation_config": {"forced_decoder_ids": ct.FORCED_DECODER_IDS, "task": None, "language": None},
             "generate": {"use_cache": True, "num_beams": 1}}]
    failed = []
    for subset in bundle["tests"]:
        t0 = time.time()
        record = info["tests"].setdefault(subset, {})
        try:
            wdir = EVAL / subset
            if (wdir / "fetch.json").exists() or not (wdir / "clips.csv").exists():
                raise SystemExit(f"{subset} was not prepared: run the prep cell first")
            out = wdir / f"out-step{step}"
            if out.exists():
                shutil.rmtree(out)
            eval_cfg = {"work_dir": str(wdir), "out_dir": str(out), "batch_size": test_bs,
                        "max_new_tokens": int(ct.MAX_TEXT_TOKENS), "models": ours}
            cfg_path = wdir / f"eval_config-step{step}.json"
            cfg_path.write_text(json.dumps(eval_cfg, indent=1), encoding="utf-8")
            saved_env = os.environ.get("ODIA_INFER_CONFIG")
            os.environ["ODIA_INFER_CONFIG"] = str(cfg_path)
            log(f"step {step}: {subset}: transcribing with {ours[0]['label']}")
            try:
                ci.transcribe()
            finally:
                if saved_env is None:
                    os.environ.pop("ODIA_INFER_CONFIG", None)
                else:
                    os.environ["ODIA_INFER_CONFIG"] = saved_env
            shutil.copyfile(out / "predictions.csv", out_dir / f"predictions-{subset}.csv")
            with open(out / "predictions.csv", encoding="utf-8", newline="") as f:
                record["rows"] = len(list(csv.reader(f))) - 1
            sub_info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
            model_info = sub_info["models"][0]
            record.update({k: model_info[k] for k in ("load_s", "infer_s", "real_time_factor", "peak_gpu_mem_gb",
                                                      "control_tokens_removed", "generation_config")
                           if k in model_info})
            record["audio_minutes"] = sub_info.get("audio_minutes")
        except (Exception, SystemExit) as e:
            record["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            failed.append(subset)
            log(f"step {step}: {subset}: FAILED: {e}")
        record["seconds"] = round(time.time() - t0, 1)
        log(f"step {step}: {subset}: {record.get('rows', 0)} predictions in {record['seconds']:.0f} s")
        gc.collect()
        torch.cuda.empty_cache()
    return failed


def main() -> None:
    timer = start_time_limit()
    try:
        mode = os.environ.get("ODIA_SNAP_MODE", "")
        if mode == "prep":
            prep()
        elif mode == "score":
            score(int(os.environ["ODIA_SNAP_STEP"]), os.environ.get("ODIA_SNAP_LABEL", "indicwhisper-odia-b1"))
        else:
            raise SystemExit(f"ODIA_SNAP_MODE must be prep or score, not {mode!r}")
    finally:
        if timer is not None:
            timer.cancel()


if __name__ == "__main__":
    main()
