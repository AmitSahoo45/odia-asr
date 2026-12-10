"""Fetching test sets and checkpoints on the Colab machine (scripts/colab_infer.py) and making such test sets on the
laptop (scripts/make_fetch_subset.py), against a local HTTP server that answers Range requests like the real hosts."""
import csv
import hashlib
import http.server
import io
import json
import re
import runpy
import tarfile
import threading
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MFS = runpy.run_path(str(SCRIPTS / "make_fetch_subset.py"))


def QUIET(message: str) -> None:  # the log function colab_infer.py passes around
    pass


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        data = self.server.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        self.server.requests.append((self.path, rng))
        if rng and self.server.ranges:
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups())
            last = min(last, len(data) - 1)
            body = data[first:last + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # a client that stops reading early (a refused 200 answer) is expected


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    srv = Server(("127.0.0.1", 0), Handler)
    srv.files, srv.requests, srv.ranges = {}, [], True
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="module")
def ci():
    module = MFS["colab_infer"]()  # the module the laptop script uses: the same code as on the machine
    module.RETRY_WAIT_S = 0
    return module


def make_wav(frames: int, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, (name, data) in enumerate(members.items()):
            z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED if n % 2 else zipfile.ZIP_STORED)
    return buf.getvalue()


def make_parquet(rows: list[tuple[str, str, bytes]]) -> bytes:
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({
        "utterance_id": [r[0] for r in rows],
        "text": [r[1] for r in rows],
        "audio": pa.array([{"bytes": r[2], "path": r[0] + ".wav"} for r in rows], type=audio_type),
    })
    sink = io.BytesIO()
    pq.write_table(table, sink, row_group_size=2)
    return sink.getvalue()


def serve(server, path: str, data: bytes) -> tuple[str, int, str]:
    server.files[path] = data
    return server.url + path, len(data), hashlib.sha256(data).hexdigest()


def unpack_and_fetch(ci, upload_tar: Path, work_dir: Path) -> list[dict]:
    """What colab_infer.py does on the machine before it loads any audio."""
    with tarfile.open(upload_tar) as tar:
        tar.extractall(work_dir, filter="data")
    with open(work_dir / "clips.csv", encoding="utf-8", newline="") as f:
        clips = list(csv.DictReader(f))
    ci.fetch_clips(work_dir, clips, QUIET)
    return clips


def test_range_file_reads_any_slice_and_shares_requests(server, ci):
    data = bytes(range(256)) * 4000
    url, _, _ = serve(server, "/blob", data)
    f = ci.HttpRangeFile(url, read_ahead=100_000)
    assert f.size == len(data)
    for start, n in [(0, 10), (5, 100), (999_990, 100), (500_000, 300_000), (len(data) - 3, 10)]:
        f.seek(start)
        assert f.read(n) == data[start:start + n]
    f.seek(-5, 2)
    assert f.read() == data[-5:]
    before = f.requests
    f.seek(0)
    assert b"".join(f.read(10_000) for _ in range(10)) == data[:100_000]
    assert f.requests == before + 1  # one read-ahead block serves ten reads


def test_a_server_that_ignores_range_requests_is_refused_at_once(server, ci):
    server.ranges = False
    url, _, _ = serve(server, "/blob", b"x" * 1000)
    with pytest.raises(ValueError, match="does not answer Range requests"):
        ci.HttpRangeFile(url)
    assert len(server.requests) == 1  # not retried, and the whole file was never read


def test_fetch_zip_files_copies_members_and_checks_the_pins(tmp_path, server, ci):
    members = {"set/a.wav": b"A" * 5000, "other/x.bin": bytes(range(256)) * 900, "set/b.wav": b"B" * 7000}
    data = make_zip(members)
    url, size, _ = serve(server, "/z.zip", data)
    crc = {i.filename: i.CRC for i in zipfile.ZipFile(io.BytesIO(data)).infolist()}
    spec = {"url": url, "size": size,
            "files": [["set/b.wav", "b.wav", crc["set/b.wav"]], ["set/a.wav", "sub/a.wav", crc["set/a.wav"]]]}
    info = ci.fetch_zip_files(spec, tmp_path / "out", QUIET)
    assert (tmp_path / "out" / "b.wav").read_bytes() == members["set/b.wav"]
    assert (tmp_path / "out" / "sub" / "a.wav").read_bytes() == members["set/a.wav"]
    assert info["files"] == 2 and not (tmp_path / "out" / "x.bin").exists()
    for change, message in [
        ({"size": size + 1}, "changed on the server"),
        ({"files": [["set/a.wav", "a.wav", crc["set/a.wav"] ^ 1]]}, "CRC-32"),
        ({"files": [["set/c.wav", "c.wav", 0]]}, "lacks 1 of the files"),
        ({"files": [["set/a.wav", "../a.wav", crc["set/a.wav"]]]}, "must stay inside"),
    ]:
        with pytest.raises(SystemExit, match=message):
            ci.fetch_zip_files({**spec, **change}, tmp_path / "bad", QUIET)


def test_fetch_clips_from_parquet_writes_only_the_clips_named(tmp_path, server, ci):
    rows = [(f"u{i}", "ଆଜି", make_wav(100 * i)) for i in range(1, 6)]
    url, size, sha = serve(server, "/t.parquet", make_parquet(rows))
    spec = {"kind": "parquet", "files": [{"url": url, "size": size, "sha256": sha}],
            "id_column": "utterance_id", "audio_column": "audio", "suffix": ".wav"}
    work = tmp_path / "w"
    work.mkdir()
    (work / "fetch.json").write_text(json.dumps(spec), encoding="utf-8")
    assert ci.fetch_clips(work, [{"clip": "u2.wav"}, {"clip": "u5.wav"}], QUIET)["kind"] == "parquet"
    assert sorted(p.name for p in (work / "clips").iterdir()) == ["u2.wav", "u5.wav"]
    assert (work / "clips" / "u5.wav").read_bytes() == rows[4][2]
    with pytest.raises(SystemExit, match="1 clips of clips.csv were not fetched"):
        ci.fetch_clips(work, [{"clip": "u1.wav"}, {"clip": "u9.wav"}], QUIET)
    (work / "fetch.json").write_text(json.dumps({**spec, "files": [{"url": url, "size": size, "sha256": "0" * 64}]}),
                                     encoding="utf-8")
    with pytest.raises(SystemExit, match="changed on the server"):
        ci.fetch_clips(work, [{"clip": "u1.wav"}], QUIET)
    (work / "fetch.json").write_text(json.dumps({**spec, "files": [{"url": url, "size": size + 1, "sha256": sha}]}),
                                     encoding="utf-8")
    with pytest.raises(OSError, match="got"):  # a short download is tried again, then given up
        ci.fetch_clips(work, [{"clip": "u1.wav"}], QUIET)
    (work / "fetch.json").unlink()
    assert ci.fetch_clips(work, [{"clip": "u1.wav"}], QUIET) is None  # Common Voice: the clips came in upload.tar


def test_forced_language_tells_a_language_slot_from_a_task_token(ci):
    tokens = {50302: "<|bn|>", 50359: "<|transcribe|>", 50363: "<|notimestamps|>"}
    processor = SimpleNamespace(tokenizer=SimpleNamespace(convert_ids_to_tokens=tokens.__getitem__))

    def model(forced, **config):
        return SimpleNamespace(generation_config=SimpleNamespace(forced_decoder_ids=forced, **config))

    assert ci.forced_language(model([[1, 50302], [2, 50359]]), processor, {}) == "bn"
    assert ci.forced_language(model([[1, 50359], [2, 50363]]), processor, {}) == ""  # IndicWhisper: no language slot
    assert ci.forced_language(model([[1, None], [2, 50359]]), processor, {}) is None  # Whisper detects the language
    assert ci.forced_language(model(None), processor, {}) is None
    # transformers ignores forced_decoder_ids once task or language is set, in generate's arguments or in the config
    assert ci.forced_language(model([[1, 50302]]), processor, {"task": "transcribe"}) is None
    assert ci.forced_language(model([[1, 50302]], language="hi"), processor, {}) is None


def test_kathbath_subset_end_to_end(tmp_path, server, ci):
    odia = {"kathbath/odia/wavs/1-1-f.wav": make_wav(16000), "kathbath/odia/wavs/2-7-m.wav": make_wav(8000)}
    manifest = "".join(json.dumps({"audio_filepath": p, "duration": d, "text": t}, ensure_ascii=False) + "\n"
                       for p, d, t in [("kathbath/odia/wavs/1-1-f.wav", 1.0, "ଆଜି ଭଲ ।"),
                                       ("kathbath/odia/wavs/2-7-m.wav", 0.5, "କ ଖ")])
    members = {"kathbath/hindi/manifest.json": b"{}\n", "kathbath/odia/manifest.json": manifest.encode("utf-8"),
               **odia, "kathbath/tamil/wavs/9.wav": make_wav(10)}
    url, size, _ = serve(server, "/kathbath.zip", make_zip(members))
    rows, fetch = MFS["kathbath"](ci, url)
    assert [(r["clip"], r["sentence"], r["duration_s"], r["client_id"], r["split"]) for r in rows] == [
        ("1-1-f.wav", "ଆଜି ଭଲ ।", "1.000", "kathbath-1", "test-unknown"),
        ("2-7-m.wav", "କ ଖ", "0.500", "kathbath-7", "test-unknown")]
    assert [MFS["kathbath_speaker"](c) for c in ("844424931537866-594-f.wav", "x.wav", "1-2.wav", "1-2-f.m4a")] == [
        "kathbath-594", "", "", ""]
    assert fetch["size"] == size and [f[:2] for f in fetch["files"]] == [
        ["kathbath/odia/wavs/1-1-f.wav", "1-1-f.wav"], ["kathbath/odia/wavs/2-7-m.wav", "2-7-m.wav"]]
    out = tmp_path / "subsets" / "kb"
    MFS["write_subset"](out, rows, fetch)
    with open(out / "manifest.csv", encoding="utf-8", newline="") as f:
        assert [(r["sentence"], r["client_id"]) for r in csv.DictReader(f)] == [
            ("ଆଜି ଭଲ ।", "kathbath-1"), ("କ ଖ", "kathbath-7")]
    clips = unpack_and_fetch(ci, out / "upload.tar", tmp_path / "machine")
    assert [(c["clip"], c["duration_s"]) for c in clips] == [("1-1-f.wav", "1.000"), ("2-7-m.wav", "0.500")]
    for member, data in odia.items():
        assert (tmp_path / "machine" / "clips" / member.rsplit("/", 1)[-1]).read_bytes() == data
    broken = manifest.replace("2-7-m", "3-3-m")
    serve(server, "/kathbath.zip", make_zip({**members, "kathbath/odia/manifest.json": broken.encode("utf-8")}))
    with pytest.raises(SystemExit, match="3-3-m.wav, which is not in the zip"):
        MFS["kathbath"](ci, url)


def test_spring_subset_end_to_end(tmp_path, server, ci):
    shards = [[("KaInDe_utt1", "school ଯିବା", make_wav(24000)), ("KaInDe_utt2", "ଭଲ", make_wav(4000))],
              [("XyZ_utt3", "ନମସ୍କାର", make_wav(16000, rate=8000))]]
    files = [serve(server, f"/data/test-{n:05d}.parquet", make_parquet(s)) for n, s in enumerate(shards)]
    data_dir = tmp_path / "spring"
    rows, fetch = MFS["spring"](ci, data_dir, files)
    assert [(r["clip"], r["sentence"], r["duration_s"], r["split"]) for r in rows] == [
        ("KaInDe_utt1.wav", "school ଯିବା", "1.500", "test"), ("KaInDe_utt2.wav", "ଭଲ", "0.250", "test"),
        ("XyZ_utt3.wav", "ନମସ୍କାର", "2.000", "test")]
    downloads = len(server.requests)
    assert MFS["spring"](ci, data_dir, files)[0] == rows
    assert len(server.requests) == downloads  # checked copies on disk are not downloaded again
    out = tmp_path / "subsets" / "sp"
    MFS["write_subset"](out, rows, fetch)
    unpack_and_fetch(ci, out / "upload.tar", tmp_path / "machine")
    for shard in shards:
        for uid, _, wav in shard:
            assert (tmp_path / "machine" / "clips" / f"{uid}.wav").read_bytes() == wav


def test_wav_seconds_reads_the_data_chunk_after_other_chunks():
    wav = make_wav(32000)  # 2 s
    with_list = wav[:36] + b"LIST" + (3).to_bytes(4, "little") + b"abc\x00" + wav[36:]  # odd size, padded
    with_list = with_list[:4] + (len(with_list) - 8).to_bytes(4, "little") + with_list[8:]
    assert MFS["wav_seconds"](wav) == MFS["wav_seconds"](with_list) == 2.0
    with pytest.raises(ValueError, match="not a WAV file"):
        MFS["wav_seconds"](b"fLaC" + bytes(40))


@pytest.mark.parametrize("clips, message", [
    (["a.wav", "a.wav"], "not unique"),
    ([], "no clips"),
    (["../a.wav"], "not plain file names"),
    (["a b.wav"], "not plain file names"),
])
def test_write_subset_refuses_bad_clip_names(tmp_path, clips, message):
    rows = [{"clip": c, "sentence": "x", "duration_s": "1.000", "client_id": "", "split": "test"} for c in clips]
    with pytest.raises(SystemExit, match=message):
        MFS["write_subset"](tmp_path / "out", rows, {"kind": "zip"})
    assert not (tmp_path / "out").exists()
