import ast
import csv
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from odia_asr.cv import has_odia_letter, pick, read_durations, read_split, read_tsv, with_odia_text

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HEADER = "\t".join([
    "client_id", "path", "sentence_id", "sentence", "sentence_domain", "up_votes", "down_votes",
    "age", "gender", "accents", "variant", "locale", "segment",
])
QUOTED = '"ସେ" କହିଲା ।'
LOST = "???? ????? |"  # how Common Voice 27.0 shows the 22 clips whose text was lost


def make_cv(tmp_path: Path) -> Path:
    d = tmp_path / "or"
    (d / "clips").mkdir(parents=True)
    rows = [
        ["spk1", "common_voice_or_1.mp3", "s1", QUOTED, "", "2", "0", "", "", "", "", "or", ""],
        ["spk2", "common_voice_or_2.mp3", "s2", "କ ଖ", "", "2", "0", "", "", "", "", "or", ""],
        ["spk3", "common_voice_or_3.mp3", "s3", LOST, "", "0", "0", "", "", "", "", "or", ""],
    ]
    (d / "test.tsv").write_text(HEADER + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    (d / "clip_durations.tsv").write_text(
        "clip\tduration[ms]\n"
        "common_voice_or_1.mp3\t2520\ncommon_voice_or_2.mp3\t9648\ncommon_voice_or_3.mp3\t3000\n",
        encoding="utf-8",
    )
    for r in rows:
        (d / "clips" / r[1]).write_bytes(b"not really mp3")
    return d


def run_script(name: str, argv: list[str], monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [name, *argv])
    runpy.run_path(str(SCRIPTS / name), run_name="__main__")


def test_sentence_starting_with_a_quote_keeps_its_fields(tmp_path):
    rows = read_split(make_cv(tmp_path), "test")
    assert rows[0]["sentence"] == QUOTED
    assert rows[0]["up_votes"] == "2"
    assert rows[1]["path"] == "common_voice_or_2.mp3"


def test_crlf_lines_are_read(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_bytes("a\tb\r\n1\t2\r\n".encode("utf-8"))
    assert read_tsv(p) == [{"a": "1", "b": "2"}]


def test_wrong_field_count_is_an_error(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_text("a\tb\n1\t2\t3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_tsv(p)


def test_durations_are_seconds(tmp_path):
    assert read_durations(make_cv(tmp_path))["common_voice_or_2.mp3"] == 9.648


def test_rows_without_odia_letters_are_dropped():
    assert has_odia_letter("କ ଖ")
    assert not has_odia_letter(LOST)
    assert not has_odia_letter("୧୨ ।")  # Odia digits and the danda are not letters
    kept, dropped = with_odia_text([{"sentence": "କ ଖ"}, {"sentence": LOST}])
    assert kept == [{"sentence": "କ ଖ"}]
    assert dropped == [{"sentence": LOST}]


def test_pick_is_reproducible_and_ignores_input_order():
    rows = [{"path": f"c{i}.mp3"} for i in range(100)]
    first = pick(rows, 10, seed=0)
    assert len(first) == 10
    assert first == pick(list(reversed(rows)), 10, seed=0)
    assert first != pick(rows, 10, seed=1)
    with pytest.raises(ValueError):
        pick(rows, 101)


def test_make_subset_writes_manifest_and_upload_tar(tmp_path, monkeypatch):
    cv = make_cv(tmp_path)
    out_root = tmp_path / "subsets"
    argv = ["--cv-dir", str(cv), "--split", "test", "--n", "2", "--name", "t2", "--out-root", str(out_root)]
    run_script("make_subset.py", argv, monkeypatch)
    with open(out_root / "t2" / "manifest.csv", encoding="utf-8", newline="") as f:
        manifest = {r["clip"]: r for r in csv.DictReader(f)}
    assert set(manifest) == {"common_voice_or_1.mp3", "common_voice_or_2.mp3"}  # the lost-text clip is left out
    assert manifest["common_voice_or_1.mp3"]["sentence"] == QUOTED
    assert manifest["common_voice_or_2.mp3"]["duration_s"] == "9.648"
    first_bytes = (out_root / "t2" / "upload.tar").read_bytes()
    with tarfile.open(out_root / "t2" / "upload.tar") as tar:
        assert set(tar.getnames()) == {"clips.csv", "clips/common_voice_or_1.mp3", "clips/common_voice_or_2.mp3"}
        assert {m.mtime for m in tar.getmembers()} == {0}
        clips_csv = tar.extractfile("clips.csv").read().decode("utf-8")
    assert clips_csv.splitlines()[0] == "clip,duration_s"
    assert QUOTED not in clips_csv  # only names and durations go to Colab
    run_script("make_subset.py", argv, monkeypatch)
    assert (out_root / "t2" / "upload.tar").read_bytes() == first_bytes


def write_csv(path: Path, rows: list[list[str]]) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return path


@pytest.fixture
def manifest(tmp_path):
    return write_csv(tmp_path / "manifest.csv", [
        ["clip", "sentence", "duration_s", "client_id", "split"],
        ["a.mp3", "କ ଖ ଗ ।", "1.0", "spk1", "test"],
        ["b.mp3", QUOTED, "2.0", "spk2", "test"],
    ])


def score(tmp_path, manifest, rows, monkeypatch, *extra):
    predictions = write_csv(tmp_path / "predictions.csv", [["model", "clip", "hypothesis", "detected_language"], *rows])
    argv = ["--manifest", str(manifest), "--predictions", str(predictions), "--out", str(tmp_path / "out"),
            "--resamples", "50", *extra]
    run_script("score.py", argv, monkeypatch)
    return tmp_path / "out"


def test_score_writes_per_clip_rows_and_summary(tmp_path, manifest, monkeypatch):
    out = score(tmp_path, manifest, [
        ["m1", "a.mp3", "କ ଖ ଗ", "or"],
        ["m1", "b.mp3", "ସେ କହିଲା", "or"],
        ["m2", "a.mp3", "", "hi"],
        ["m2", "b.mp3", "ସେ, କହିଲା", "hi"],
    ], monkeypatch, "--expect-models", "m1,m2")
    with open(out / "scores.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {"basic_ref_words", "basic_word_errors"} <= set(rows[0])
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "WER % after Whisper's BasicTextNormalizer |" in summary
    assert "| m1 | 2 | 0.0 | 0.0-0.0 | 0.0 | 0.0-0.0 | 0.0 |" in summary
    assert "| m2 | 2 | 60.0 |" in summary  # 3 deletions of 5 reference words


@pytest.mark.parametrize("rows, extra, message", [
    ([["m1", "a.mp3", "କ", ""], ["m1", "a.mp3", "କ", ""], ["m1", "b.mp3", "କ", ""]], [], "two predictions"),
    ([["m1", "a.mp3", "କ", ""], ["m1", "b.mp3", "କ", ""], ["m1", "c.mp3", "କ", ""]], [], "not in the manifest"),
    ([["m1", "a.mp3", "କ", ""]], [], "no prediction for 1 clips"),
    ([], [], "no predictions in"),
    ([["m1", "a.mp3", "କ", ""], ["m1", "b.mp3", "କ", ""]], ["--expect-models", "m1,m2"], "no predictions for: m2"),
])
def test_score_refuses_bad_predictions_and_writes_nothing(tmp_path, manifest, monkeypatch, rows, extra, message):
    with pytest.raises(SystemExit, match=message):
        score(tmp_path, manifest, rows, monkeypatch, *extra)
    assert not (tmp_path / "out").exists()


def test_colab_infer_survives_colab_exec_env_prelude():
    # colab exec -f sends the file as one notebook cell and puts "import os" plus one line per --env value in front
    # of it (google-colab-cli 0.8.1, commands/execution.py). The cell has no __file__, and the CLI reads the file
    # with the locale's encoding.
    raw = (SCRIPTS / "colab_infer.py").read_bytes()
    assert raw.isascii()
    source = raw.decode("ascii")
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert "__file__" not in names
    prelude = "import os\nos.environ['ODIA_INFER_CONFIG'] = '/content/odia/infer_config.json'\n"
    compile(prelude + source, "<colab exec cell>", "exec")  # a "from __future__" import fails here


@pytest.mark.parametrize("limit, body, code", [
    ("0.5", "time.sleep(2)", 124),                     # main() starts the limit before the run
    ("0.5", "pass", 0),                                # and cancels it when the run returns
    ("0.5", "raise SystemExit('models failed')", 0),   # or fails: a notebook kernel lives on after SystemExit
    ("", "time.sleep(2)", 0),                          # no limit unless ODIA_MAX_SECONDS is set
])
def test_colab_infer_ends_itself_after_odia_max_seconds(limit, body, code):
    # colab_infer_job.sh passes ODIA_MAX_SECONDS so that a run cannot outlive a job script that died. runpy.run_path
    # returns a copy of the globals, so the stub run goes into main()'s own __globals__; torch is never imported.
    program = (
        "import runpy, time\n"
        f"g = runpy.run_path({str(SCRIPTS / 'colab_infer.py')!r})\n"
        "def transcribe():\n"
        f"    {body}\n"
        "g['main'].__globals__['transcribe'] = transcribe\n"
        "try:\n"
        "    g['main']()\n"
        "except SystemExit:\n"
        "    pass\n"
        "time.sleep(2)\n"
    )
    env = {**os.environ, "ODIA_MAX_SECONDS": limit}
    result = subprocess.run([sys.executable, "-c", program], env=env, timeout=30)
    assert result.returncode == code


def test_colab_infer_strips_control_tokens_the_tokenizer_keeps():
    # auro/whisper-cli-small-or's tokenizer does not mark <|notimestamps|> as special, so skip_special_tokens kept it
    # at the start of every hypothesis, and scoring counted it as an extra word.
    strip = runpy.run_path(str(SCRIPTS / "colab_infer.py"))["strip_control_tokens"]
    assert strip("<|notimestamps|>ଆଜି ଭଲ ।") == ("ଆଜି ଭଲ ।", 1)
    assert strip("<|or|><|transcribe|>ଆଜି<|notimestamps|>ଭଲ") == ("ଆଜି ଭଲ", 3)
    assert strip(" ଆଜି  ଭଲ ") == ("ଆଜି  ଭଲ", 0)
    assert strip("a < b | c > d <||>") == ("a < b | c > d", 1)


def test_every_colab_config_has_a_run_folder_unique_labels_and_num_beams():
    # The job scripts download from out_dir into results/<run>/, score.py matches models by label, and every model
    # must decode the same way, so each config pins num_beams. Inference configs list "models"; training configs
    # (colab_train.py) name their own model "label" and list "baselines", each with max_new_tokens of its own: 448
    # decoder positions minus its prompt (at most 447, for a prompt of <|startoftranscript|> alone).
    configs = sorted((SCRIPTS.parent / "configs").glob("*.json"))
    assert configs
    prefix = "/content/odia/out/"
    for path in configs:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert cfg["out_dir"].startswith(prefix) and len(cfg["out_dir"]) > len(prefix), path
        if "models" in cfg:
            models, labels = cfg["models"], []
        else:
            models, labels = cfg.get("baselines", []), [cfg["label"]]
            assert cfg.get("max_new_tokens", 445) <= 445, path
            for m in models:
                assert 0 < m["generate"]["max_new_tokens"] <= 447, (path, m["label"])
        labels += [m["label"] for m in models]
        assert len(labels) == len(set(labels)), path
        for m in models:
            assert m["name"], (path, m["label"])
            assert "num_beams" in m.get("generate", {}), (path, m["label"])


JOB = SCRIPTS / "colab_infer_job.sh"
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash (run the tests in WSL)")


@needs_bash
def test_colab_job_script_has_lf_endings_and_parses():
    assert b"\r" not in JOB.read_bytes()
    subprocess.run(["bash", "-n", str(JOB)], check=True)


@needs_bash
@pytest.mark.parametrize("args, code, message", [
    ([], 2, "bash -l scripts/colab_infer_job.sh SUBSET CONFIG [GPU] [SESSION] [MAX_MINUTES]"),
    (["cv27-test-50", "configs/zero-shot-cv27-test-50.json", "H100"], 2, "GPU must be T4, L4, G4 or A100"),
    (["cv27-test-50", "configs/zero-shot-cv27-test-50.json", "T4", "bad name"], 2, "SESSION must be"),
    (["cv27-test-50", "configs/zero-shot-cv27-test-50.json", "T4", "odia-eval1", "4"], 2, "MAX_MINUTES must be"),
    (["../x", "configs/zero-shot-cv27-test-50.json"], 2, "SUBSET must be a folder name"),
    (["no-such-subset", "configs/zero-shot-cv27-test-50.json"], 1, "run scripts/make_subset.py first"),
])
def test_colab_job_refuses_bad_arguments_before_any_colab_call(tmp_path, args, code, message):
    # HOME is an empty folder, so no colab or uv can be found there; the lock file under HOME/.cache comes after
    # every check that these cases fail, and before the first colab call.
    env = {**os.environ, "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    result = subprocess.run(["bash", str(JOB), *args], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == code, result.stderr
    assert message in result.stderr
    assert not (tmp_path / ".cache").exists()


@needs_bash
@pytest.mark.parametrize("floor", ["ten", "-5", "50.123", "1e3"])
def test_colab_job_refuses_a_bad_balance_floor(tmp_path, floor):
    env = {**os.environ, "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "ODIA_MIN_BALANCE": floor}
    args = ["cv27-test-50", "configs/zero-shot-cv27-test-50.json"]
    result = subprocess.run(["bash", str(JOB), *args], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 2, result.stderr
    assert "ODIA_MIN_BALANCE must be a number" in result.stderr
    assert not (tmp_path / ".cache").exists()


# ---- scripts/colab_train.py and scripts/colab_train_job.sh ----

TRAIN = SCRIPTS / "colab_train.py"
TRAIN_JOB = SCRIPTS / "colab_train_job.sh"


def train_module() -> dict:
    # __name__ is not "__main__" under runpy.run_path, so main() does not run; torch is only imported inside the run.
    return runpy.run_path(str(TRAIN))


def test_colab_train_survives_colab_exec_env_prelude():
    raw = TRAIN.read_bytes()
    assert raw.isascii()
    source = raw.decode("ascii")
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert "__file__" not in names
    prelude = ("import os\nos.environ['ODIA_INFER_CONFIG'] = '/content/odia/infer_config.json'\n"
               "os.environ['ODIA_MAX_SECONDS'] = '600'\n")
    compile(prelude + source, "<colab exec cell>", "exec")


def test_colab_snapshot_eval_survives_colab_exec_env_prelude():
    # scripts/colab_snapshot_eval_job.sh sends colab_snapshot_eval.py with colab exec -f, as the train job does
    raw = (SCRIPTS / "colab_snapshot_eval.py").read_bytes()
    assert raw.isascii()
    source = raw.decode("ascii")
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert "__file__" not in names
    prelude = ("import os\nos.environ['ODIA_MAX_SECONDS'] = '600'\nos.environ['ODIA_SNAP_MODE'] = 'score'\n"
               "os.environ['ODIA_SNAP_STEP'] = '7578'\n")
    compile(prelude + source, "<colab exec cell>", "exec")


def test_colab_train_labels_fill_at_most_the_448_decoder_positions_and_are_never_cut():
    label_ids = train_module()["label_ids"]
    dec, tgt = label_ids([7, 8])
    assert dec == [50258, 50359, 50363, 7, 8]  # <|startoftranscript|><|transcribe|><|notimestamps|> text
    assert tgt == [-100, -100, 7, 8, 50257]    # no loss on the prompt; the text, then <|endoftext|>
    dec, tgt = label_ids(list(range(445)))
    assert len(dec) == len(tgt) == 448
    with pytest.raises(ValueError, match="does not fit"):
        label_ids(list(range(446)))


def test_colab_train_and_make_train_set_make_the_same_label_text():
    # make_train_set.py counts the tokens of the text that colab_train.py trains on: the two must agree
    ours = train_module()["label_text"]
    theirs = runpy.run_path(str(SCRIPTS / "make_train_set.py"))["label_text"]
    for text in ["  ଆଜି  ଭଲ \n", "ଡ଼ି", "a\tb\r\nc", QUOTED, ""]:
        assert ours(text) == theirs(text)
    assert ours(" ଆଜି \t ଭଲ ") == "ଆଜି ଭଲ"


def test_colab_train_learning_rate_warms_up_then_decays_to_zero():
    lr_at = train_module()["lr_at"]
    assert lr_at(1, 1e-5, 10, 100) == pytest.approx(1e-6)
    assert lr_at(10, 1e-5, 10, 100) == pytest.approx(1e-5)
    assert lr_at(55, 1e-5, 10, 100) == pytest.approx(5e-6)
    assert lr_at(100, 1e-5, 10, 100) == 0.0
    assert lr_at(1, 1e-5, 0, 100) == pytest.approx(1e-5 * 99 / 100)


def test_colab_train_edit_distance_and_word_error_rate():
    g = train_module()
    assert g["edit_distance"]("kitten", "sitting") == 3
    assert g["edit_distance"]([], ["a"]) == 1
    result = g["word_error_rate"]([("a b c", "a x c"), ("d", "")], lambda s: s)
    assert result == {"wer": 0.5, "ref_words": 4, "word_errors": 2, "clips": 2}


def test_colab_train_picks_the_smallest_batch_near_the_fastest_that_fits_in_memory():
    choose = train_module()["choose_batch"]
    sweep = [{"batch": 16, "clips_per_s": 50.0, "mem_share": 0.3}, {"batch": 32, "clips_per_s": 58.0, "mem_share": 0.5},
             {"batch": 64, "clips_per_s": 60.0, "mem_share": 0.9}, {"batch": 96, "error": "out of memory"}]
    assert choose(sweep, 0.9, 0.85) == 32  # 16 is under 90 % of the fastest; 64 is fastest but over 85 % of memory
    assert choose(sweep, 0.8, 0.85) == 16
    assert choose(sweep[3:], 0.9, 0.85) is None


def test_colab_train_accumulates_batches_up_to_the_effective_batch():
    accumulation = train_module()["accumulation"]
    assert [accumulation(b, 16, 1) for b in (2, 4, 8, 16)] == [8, 4, 2, 1]
    assert accumulation(32, None, 1) == 1 and accumulation(8, None, 3) == 3  # without effective_batch: grad_accum
    for batch in (3, 32, 0):
        with pytest.raises(ValueError):
            accumulation(batch, 16, 1)


def test_colab_train_dev_evaluations_and_steps_that_fit():
    g = train_module()
    assert g["eval_points_for"](100, 500, 0.5, 10) == [10, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
    assert g["eval_points_for"](3, 4, 0.5, 10) == [2, 4]
    assert g["steps_that_fit"](1000, 1.0, 0.0, 100, 0.0, 1800) == 1000
    assert g["steps_that_fit"](1000, 1.0, 20.0, 20, 0.0, 1800) == 490  # each step also carries 1 s of dev transcription
    assert g["steps_that_fit"](100, 1.0, 200.0, 100, 0.0, 1800) == 0


def test_colab_train_splits_a_file_into_parts_listed_with_their_sha256(tmp_path):
    g = train_module()
    data = os.urandom(2500)
    path = tmp_path / "model.tar"
    path.write_bytes(data)
    parts = g["split_into_parts"](path, 1000)
    assert [name for _, name in parts] == ["model.tar.part000", "model.tar.part001", "model.tar.part002"]
    assert not path.exists()
    assert b"".join((tmp_path / name).read_bytes() for _, name in parts) == data
    g["write_sha256_list"](tmp_path / "outputs.sha256", parts)
    for line in (tmp_path / "outputs.sha256").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ")
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == sha
    assert not (tmp_path / "outputs.sha256.tmp").exists()


@needs_bash
def test_colab_train_job_script_has_lf_endings_and_parses():
    assert b"\r" not in TRAIN_JOB.read_bytes()
    subprocess.run(["bash", "-n", str(TRAIN_JOB)], check=True)


@needs_bash
@pytest.mark.parametrize("args, env, code, message", [
    ([], {}, 2, "bash -l scripts/colab_train_job.sh BUNDLE CONFIG GPUS SESSION [MAX_MINUTES]"),
    (["train-a1", "configs/train-a1.json", "H100", "odia-train"], {}, 2, "GPUS must be a comma-separated list"),
    (["train-a1", "configs/train-a1.json", "odia-train", "G4"], {}, 2, "GPUS must be a comma-separated list"),
    (["train-a1", "configs/train-a1.json", "G4,,L4", "odia-train"], {}, 2, "GPUS must be a comma-separated list"),
    (["train-a1", "configs/train-a1.json", "G4", "bad name"], {}, 2, "SESSION must be"),
    (["train-a1", "configs/train-a1.json", "G4", "odia-train", "4"], {}, 2, "MAX_MINUTES must be"),
    (["../x", "configs/train-a1.json", "G4", "odia-train"], {}, 2, "BUNDLE must be a folder name"),
    (["train-a1", "configs/train-a1.json", "G4", "odia-train"], {"ODIA_TRIES": "0"}, 2, "ODIA_TRIES must be"),
    (["train-a1", "configs/train-a1.json", "G4", "odia-train"], {"ODIA_MIN_BALANCE": "ten"}, 2,
     "ODIA_MIN_BALANCE must be a number"),
    (["train-a1", "configs/train-a1.json", "G4", "odia-train"], {"ODIA_TEST_SELF_RELEASE": "yes"}, 2,
     "ODIA_TEST_SELF_RELEASE must be 0 or 1"),
    (["no-such-bundle", "configs/train-a1.json", "G4", "odia-train"], {}, 1, "run scripts/make_train_set.py first"),
])
def test_colab_train_job_refuses_bad_arguments_before_any_colab_call(tmp_path, args, env, code, message):
    # as for colab_infer_job.sh: HOME is an empty folder, and the lock file under HOME/.cache comes after every check
    env = {**os.environ, "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", **env}
    result = subprocess.run(["bash", str(TRAIN_JOB), *args], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == code, result.stderr
    assert message in result.stderr
    assert not (tmp_path / ".cache").exists()


# ---- scripts/colab_snapshot_eval.py, snapshot_eval.py and colab_snapshot_eval_job.sh (mix mode) ----

SNAP_JOB = SCRIPTS / "colab_snapshot_eval_job.sh"


def test_fleurs_drop_reason_filters_digits_latin_length_and_tokens():
    g = runpy.run_path(str(SCRIPTS / "colab_snapshot_eval.py"))
    from odia_asr.normalize import normalize
    reason = g["fleurs_drop_reason"]
    assert reason("ଓଡ଼ିଆ ଭାଷା ସୁନ୍ଦର ।", 160000, 100, normalize) is None
    assert reason("୨୦୨୬ ସାଲ", 160000, 50, normalize) == "has digit"
    assert reason("2026 ସାଲ", 160000, 50, normalize) == "has digit"
    assert reason("ଆଜି ଭଲ I", 160000, 50, normalize) == "has Latin letter"
    assert reason("AIରେ ଗବେଷଣା", 160000, 50, normalize) == "has Latin letter"
    assert reason("ଓଡ଼ିଆ ଭାଷା", 30 * 16000 + 1, 50, normalize) == "over 30 s"
    assert reason("ଓଡ଼ିଆ ଭାଷା", 160000, 446, normalize) == "label over 445 text tokens"
    assert reason("। , -", 160000, 10, normalize) == "no text after normalisation"


def test_mix_selection_rules_tie_breaking_and_beam_threshold():
    from fractions import Fraction
    g = runpy.run_path(str(SCRIPTS / "snapshot_eval.py"))
    choose_mix, choose_beams, exact_mean_wer = g["choose_mix"], g["choose_beams"], g["exact_mean_wer"]
    assert g["mix_label"]("b1", 7578, 100, 1) == "b1-step7578"
    assert g["mix_label"]("b1", 7578, 85, 1) == "b1-step7578-mix85"
    assert g["mix_label"]("b1", 7578, 100, 5) == "b1-step7578-beam5"
    assert g["mix_label"]("b1", 7578, 70, 5) == "b1-step7578-mix70-beam5"

    # Lowest mean wins; exact tie goes to higher run B share
    assert choose_mix({100: Fraction(35, 100), 85: Fraction(34, 100), 70: Fraction(36, 100), 50: Fraction(38, 100)}) == 85
    assert choose_mix({100: Fraction(35, 100), 85: Fraction(35, 100), 70: Fraction(36, 100)}) == 100
    assert choose_mix({100: Fraction(36, 100), 85: Fraction(34, 100), 70: Fraction(34, 100)}) == 85

    # Beam search kept strictly when improvement > 0.5 points (1/200)
    assert choose_beams(Fraction(350, 1000), Fraction(345, 1000)) == 1       # exact 0.5 pts -> keep greedy
    assert choose_beams(Fraction(3500, 10000), Fraction(3449, 10000)) == 5   # 0.51 pts -> keep beam 5
    assert choose_beams(Fraction(350, 1000), Fraction(351, 1000)) == 1       # worse -> keep greedy
    assert choose_beams(0.3500, 0.3450) == 1                                 # float IEEE-754 edge case!
    assert choose_beams(0.3500, 0.3449) == 5

    scores = {"cv": {"word_errors": 30, "ref_words": 100},
              "spring": {"word_errors": 40, "ref_words": 100},
              "fleurs": {"word_errors": 20, "ref_words": 100}}
    assert exact_mean_wer(scores) == Fraction(3, 10)


@needs_bash
def test_colab_snapshot_eval_job_script_has_lf_endings_and_parses():
    assert b"\r" not in SNAP_JOB.read_bytes()
    subprocess.run(["bash", "-n", str(SNAP_JOB)], check=True)


@needs_bash
@pytest.mark.parametrize("steps, mix, message", [
    ("7578", "85,70,50", "must include 100"),
    ("7578", "100,85,85", "lists a weight twice"),
    ("7578", "100,0", "comma-separated list of percentages"),
    ("7578,6477", "100,85", "requires exactly one step"),
])
def test_colab_snapshot_eval_job_refuses_bad_mix_weights(tmp_path, steps, mix, message):
    env = {**os.environ, "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "ODIA_MIX_WEIGHTS": mix}
    args = ["results/b1-kept-snapshots", steps, "L4,T4", "odia-b1mix", "results/b1-weight-mix"]
    result = subprocess.run(["bash", str(SNAP_JOB), *args], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert not (tmp_path / ".cache").exists()


# ---- Run C: Kathbath tar header check, MP4 duration, and speaker-balanced sampler ----

def test_colab_train_tar_header_verification_and_corruption_rejection():
    import io
    g = train_module()
    verify = g["verify_tar_header"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("kb_data_clean_m4a/odia/train/8444-12-f.m4a")
        payload = b"hello world"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    hdr = buf.getvalue()[:512]
    assert verify(hdr) == ("kb_data_clean_m4a/odia/train/8444-12-f.m4a", len(payload), "0")
    # Flip one byte in the header -> checksum must fail
    corrupted = bytearray(hdr)
    corrupted[5] ^= 0x01
    assert verify(bytes(corrupted)) is None
    assert verify(b"\x00" * 512) is None
    assert g["kathbath_speaker"]("844424930358289-770-f.m4a") == "kathbath-770"
    assert g["kathbath_speaker"]("844424930358289-770-m.wav") == "kathbath-770"
    assert g["kathbath_speaker"]("weird.m4a") == ""


def test_colab_train_mp4_duration_parser():
    import struct
    g = train_module()
    # Version 0 mvhd: timescale=16000, duration=80000 -> 5.0 s
    mvhd_v0 = bytes([0, 0, 0, 0]) + b"\x00" * 8 + struct.pack(">II", 16000, 80000) + b"\x00" * 80
    mvhd_box = struct.pack(">I", 8 + len(mvhd_v0)) + b"mvhd" + mvhd_v0
    moov_box = struct.pack(">I", 8 + len(mvhd_box)) + b"moov" + mvhd_box
    ftyp_box = struct.pack(">I", 12) + b"ftyp" + b"M4A "
    assert g["mp4_duration_s"](ftyp_box + moov_box) == pytest.approx(5.0)
    # Version 1 mvhd: timescale=48000, duration=480000 -> 10.0 s
    mvhd_v1 = bytes([1, 0, 0, 0]) + b"\x00" * 16 + struct.pack(">IQ", 48000, 480000) + b"\x00" * 80
    mvhd_box1 = struct.pack(">I", 8 + len(mvhd_v1)) + b"mvhd" + mvhd_v1
    moov_box1 = struct.pack(">I", 8 + len(mvhd_box1)) + b"moov" + mvhd_box1
    assert g["mp4_duration_s"](ftyp_box + moov_box1) == pytest.approx(10.0)
    assert g["mp4_duration_s"](b"not an mp4") is None


def test_colab_train_balanced_speaker_sampling_waterfills_deterministically():
    g = train_module()
    sample = g["sample_balanced_by_speaker"]
    # Speaker A has 0.5 h (180 clips x 10 s), B has 5 h (1800 clips x 10 s), C has 5 h (1800 clips x 10 s)
    # Target 3.0 h -> A contributes all 0.5 h; B and C split remaining 2.5 h -> 1.25 h each
    by_spk = {
        "spkA": [{"id": f"a-{i}", "speaker": "spkA", "duration_s": 10.0} for i in range(180)],
        "spkB": [{"id": f"b-{i}", "speaker": "spkB", "duration_s": 10.0} for i in range(1800)],
        "spkC": [{"id": f"c-{i}", "speaker": "spkC", "duration_s": 10.0} for i in range(1800)],
    }
    picked = sample(by_spk, target_hours=3.0, seed=0)
    assert picked == sample(by_spk, target_hours=3.0, seed=0)  # deterministic
    stats = g["speaker_hour_stats"](picked)
    assert stats["speakers"] == 3
    assert stats["min"] == pytest.approx(0.5, abs=0.01)
    assert stats["median"] == pytest.approx(1.25, abs=0.01)
    assert stats["max"] == pytest.approx(1.25, abs=0.01)
    total_h = sum(it["duration_s"] for it in picked) / 3600.0
    assert 2.99 <= total_h <= 3.02
