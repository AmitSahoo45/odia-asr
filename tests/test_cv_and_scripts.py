import ast
import csv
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
    # colab_infer_job.sh downloads from out_dir into results/<run>/, score.py matches models by label, and every model
    # must decode the same way, so each config pins num_beams.
    configs = sorted((SCRIPTS.parent / "configs").glob("*.json"))
    assert configs
    prefix = "/content/odia/out/"
    for path in configs:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert cfg["out_dir"].startswith(prefix) and len(cfg["out_dir"]) > len(prefix), path
        labels = [m["label"] for m in cfg["models"]]
        assert len(labels) == len(set(labels)), path
        for m in cfg["models"]:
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
    (["cv27-test-50", "configs/zero-shot-cv27-test-50.json", "H100"], 2, "GPU must be T4, L4 or A100"),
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
