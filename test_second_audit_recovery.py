"""Synthetic Ollama contracts, checkpoint recovery, exports and People transactions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
import base64
import csv
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter
import pytest
import requests

import archive_run
import archive_store
import batch
import extractor
import raw_recovery
import vision
from archive_store import ArchiveStore
from batch import BatchCuller
from cli import write_csv
from config import Config
from eye_focus import EYE_FOCUS_SCHEMA, geometry_signature, read_geometry
from models import CullResult, ImageMetrics
from people import Catalogue, unit
from provenance import source_fingerprint
from test_eye_focus import row as landmark


def judgment(**changes):
    return dict(subject="left subject", subject_box=[100, 100, 900, 900], detail_boxes=[],
                orientation="upright", subject_sharpness="sharp", exposure="good", framing="fine",
                technical_issues=[], verdict="keep", verdict_reason="Well exposed.") | changes


def sample(path, size=(1000, 800)):
    width, height = size
    stripe = np.where(np.arange(width) % 12 < 6, 55, 195).astype(np.uint8)
    Image.fromarray(np.tile(stripe, (height, 1))).convert("RGB").save(path, format="JPEG")
    return path


@pytest.fixture
def service(monkeypatch):
    state = SimpleNamespace(counts=Counter(), tag_digest="synthetic", server_version="fixture",
                            failure={}, overview=judgment(), response=None, before_reply=None, sessions=[])

    def request(session, method, url, *, json: dict, **kwargs):
        assert not session.trust_env and kwargs["stream"] and not kwargs["allow_redirects"]
        state.sessions.append(session)
        endpoint = url.rsplit("/", 1)[-1]
        status = 200
        if endpoint == "tags":
            body = {"models": [{"name": "mock:latest", "digest": state.tag_digest}]}
        elif endpoint == "version":
            body = {"version": state.server_version}
        else:
            assert method == "POST"
            stage = vision._stage_name(json["format"], len(json["images"]))
            state.counts[stage] += 1
            if stage in state.failure:
                failure = state.failure[stage]
                if isinstance(failure, Exception):
                    raise failure
                status = failure
            if stage == "overview":
                reply = state.overview
            elif stage == "eye_focus":
                reply = {
                    "context_focus": "sharp", "context_reason": "Visible facial detail",
                    "patches": [{"patch": i, "focus": "sharp", "detail": "eye", "reason": "Eyelashes"}
                                for i in range(1, len(json["images"]))],
                }
            elif stage == "metadata":
                reply = {"description": "A synthetic portrait.", "keywords": ["portrait"]}
            elif stage.startswith("orientation"):
                reply = {"best": 1, "reason": "Upright edges"}
            elif stage == "canary":
                reply = {"colour": "red", "shape": "circle"}
            else:
                reply = {"subject_sharpness": "sharp", "reason": "Defined edges"}
            body = {"model": "mock:latest", "done": True, "done_reason": "stop", "response": JSON.dumps(reply)}
            if state.before_reply is not None:
                state.before_reply(stage)
            if state.response is not None:
                body = state.response
        encoded = body if isinstance(body, bytes) else JSON.dumps(body).encode()
        return nullcontext(SimpleNamespace(status_code=status, iter_content=lambda **_: [encoded]))

    JSON = json
    monkeypatch.setattr(vision.requests.Session, "request", request)
    monkeypatch.setattr(batch, "RETRY_DELAY_SECONDS", 0)
    return state


@pytest.mark.parametrize(("envelope", "failure"), [
    ([], vision.BackendUnavailable),
    ({"model": "mock:latest", "done": True, "done_reason": "stop", "response": []}, vision.BackendUnavailable),
    ({"done": True, "done_reason": "stop", "response": "{}"}, vision.BackendUnavailable),
    ({"model": "another:latest", "done": True, "done_reason": "stop", "response": "{}"}, vision.ModelChanged),
    ({"model": "mock", "done": True, "done_reason": "stop", "response": "{}", "model_digest": "wrong"}, vision.ModelChanged),
    ({"model": "mock", "done": True, "response": "{}"}, vision.BackendUnavailable),
    ({"model": "mock", "done": True, "done_reason": "length",
      "response": '{"subject_sharpness":"sharp","reason":"parseable"}'}, vision.InvalidModelOutput),
    ({"model": "mock", "done": False, "done_reason": "stop", "response": "{}"}, vision.InvalidModelOutput),
    (b'{"model":"wrong","model":"mock","done":true,"done_reason":"stop","response":"{}"}', vision.BackendUnavailable),
    ({"model": "mock", "done": True, "done_reason": "stop",
      "response": '{"subject_sharpness":"soft","subject_sharpness":"sharp","reason":"duplicate"}'}, vision.InvalidModelOutput),
    ({"model": "mock", "done": True, "done_reason": "stop",
      "response": '{"subject_sharpness":"soft","reason":"\\ud800"}'}, vision.InvalidModelOutput),
    ({"model": "mock", "done": True, "done_reason": "stop",
      "response": json.dumps({"subject_sharpness": "sharp", "reason": "x" * 8193})}, vision.InvalidModelOutput),
    ({"model": "mock", "done": True, "done_reason": "stop",
      "response": "x" * (vision.MAX_REPLY_BYTES + 1)}, vision.InvalidModelOutput),
    (b"x" * (vision.MAX_ENVELOPE_BYTES + 1), vision.BackendUnavailable),
])
def test_generation_contract_uses_actual_response_envelope(service, envelope, failure):
    analyzer = vision.OllamaVisionAnalyzer(model="mock", verify_vision=False)
    assert analyzer.model == "mock:latest"
    service.response = envelope
    with pytest.raises(failure):
        analyzer._generate_json("fixture", ["synthetic"], vision.FOCUS_SCHEMA)


def test_control_plane_session_reuse_and_between_stage_model_check(service):
    analyzer = vision.OllamaVisionAnalyzer(model="mock", verify_vision=False)
    assert analyzer._generate_json("fixture", ["synthetic"], vision.FOCUS_SCHEMA)["subject_sharpness"] == "sharp"
    assert len({id(session) for session in service.sessions}) == 1

    def changed(stage):
        service.tag_digest = "changed"

    service.before_reply = changed
    with pytest.raises(vision.ModelChanged):
        analyzer._generate_json("fixture", ["synthetic"], vision.FOCUS_SCHEMA)
    service.tag_digest = "synthetic"  # The job-level check alone would miss this change.
    analyzer.check_model()


def test_stage_checkpoint_survives_failed_focus_and_resumes_only_failed_stage(tmp_path, service):
    photo = sample(tmp_path / "frame.jpg")
    path = tmp_path / "analysis.sqlite3"
    service.failure["focus"] = requests.Timeout("fixture focus stall")
    first = BatchCuller(ollama_model="mock", with_tags=False, verify_vision=False)
    identity = {"analysis": first.analysis_identity}
    store = ArchiveStore(path, identity)
    store.register([photo])
    first.stage_store = store
    result = first.process_image(photo)
    assert result.decision == "Failed" and result.failure_kind == "backend"
    assert service.counts == {"overview": 1, "focus": 2}
    assert store.put(result)
    assert store.db.execute("SELECT stage FROM model_stages").fetchall() == [("overview",)]
    store.close()

    service.failure.clear()
    second = BatchCuller(ollama_model="mock:latest", with_tags=False, verify_vision=False)
    store = ArchiveStore(path, identity)
    store.register([photo])
    second.stage_store = store
    assert list(store.pending()) == [photo]
    result = second.process_image(photo)
    assert result.decision == "Keep" and store.put(result)
    assert service.counts == {"overview": 1, "focus": 3}
    assert sorted(stage for stage, in store.db.execute("SELECT stage FROM model_stages")) == ["focus", "overview"]

    # Syntactically valid but schema-invalid stage data must be re-generated.
    with store.db:
        store.db.execute("UPDATE model_stages SET reply='{}' WHERE stage='overview'")
    assert second.process_image(photo).decision == "Keep"
    assert service.counts == {"overview": 2, "focus": 3}
    store.close()


def test_stage_wal_is_recoverable_after_process_exit_without_close(tmp_path):
    photo = sample(tmp_path / "frame.jpg", (64, 64))
    path = tmp_path / "analysis.sqlite3"
    script = """
import os
import sys
from pathlib import Path
from archive_store import ArchiveStore
from provenance import source_fingerprint

database, photo = map(Path, sys.argv[1:])
store = ArchiveStore(database, {"fixture": True})
store.register([photo])
store.save_stage(photo, source_fingerprint(photo), "overview", "key", '{"synthetic":true}')
os._exit(17)
"""
    child = subprocess.run([sys.executable, "-c", script, str(path), str(photo)], timeout=15)
    assert child.returncode == 17
    assert path.with_name(path.name + "-wal").is_file()
    resumed = ArchiveStore(path, {"fixture": True})
    assert resumed.load_stage(photo, source_fingerprint(photo), "overview", "key") == '{"synthetic":true}'
    assert list(resumed.pending()) == [photo]
    resumed.close()


def test_archive_tag_retry_stops_on_generation_outage_with_healthy_discovery(tmp_path, service, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(4):
        sample(photos / f"{i}.jpg", (100, 100))
    output = tmp_path / "exports"
    service.failure["metadata"] = requests.Timeout("only generation route stalled")
    monkeypatch.setattr(archive_run, "scan", lambda *_, **__: 0)
    monkeypatch.setattr(archive_run, "check_space", lambda *_, **__: None)
    monkeypatch.setattr(archive_run.signal, "signal", lambda *_, **__: None)
    monkeypatch.setattr(archive_run.Config, "load", lambda: Config(cache_dir=str(tmp_path / "cache")))
    monkeypatch.setattr(vision.random, "choice", lambda entries: entries[0])
    monkeypatch.setattr(sys, "argv", ["archive_run.py", str(photos), "--output", str(output),
                                      "--db", str(tmp_path / "people.sqlite3"), "--model", "mock"])
    assert archive_run.main() == 1
    assert service.counts == {"canary": 1, "overview": 4, "focus": 4, "metadata": 1}
    before = json.loads(sorted(output.glob("quality_*.json"))[-1].read_text())
    assert before["counts"] == {"Keep": 4, "Tags pending": 4}
    checkpoint, = output.glob("*.sqlite3")
    with sqlite3.connect(checkpoint) as db:
        quality = db.execute("SELECT path,decision FROM jobs ORDER BY path").fetchall()

    assert archive_run.main() == 1
    assert service.counts == {"canary": 2, "overview": 4, "focus": 4, "metadata": 2}
    service.failure.clear()
    assert archive_run.main() == 0
    assert service.counts == {"canary": 3, "overview": 4, "focus": 4, "metadata": 6}
    with sqlite3.connect(checkpoint) as db:
        assert db.execute("SELECT path,decision FROM jobs ORDER BY path").fetchall() == quality
        assert db.execute("SELECT SUM(tags_pending) FROM jobs").fetchone()[0] == 0


def test_eye_refresh_only_requests_focus_and_preserves_a_prior_review(tmp_path, service, monkeypatch):
    path = sample(tmp_path / "frame.jpg")
    service.overview = judgment(orientation="rotate_cw", verdict="keep")
    culler = BatchCuller(ollama_model="mock", verify_vision=False, eye_focus=True)
    identity = {"analysis": culler.analysis_identity}
    database = tmp_path / "analysis.sqlite3"
    store = ArchiveStore(database, identity)
    store.register([path])
    culler.stage_store = store
    monkeypatch.setattr(culler.eye_geometry, "get", lambda *args: (None, None))
    result = culler.process_image(path)
    assert result.decision == "Review" and result.metrics.orientation == "rotate_cw"
    assert result.metrics.description == "A synthetic portrait."
    assert store.put(result)
    calls = service.counts.copy()
    # Simulate the prior user-facing Review with an independent, still-relevant issue.
    # A fresh focus would otherwise permit a Keep.
    result.metrics.orientation = "upright"
    result.metrics.raw_recovery = {"status": "inconclusive", "reason": "Synthetic prior evidence"}
    assert store.put(result)
    monkeypatch.setattr(culler.eye_geometry, "get", lambda *args: ([landmark()], "catalogue"))
    service.failure["eye_focus"] = requests.Timeout("fixture")
    with pytest.raises(vision.BackendUnavailable):
        culler.retry_eye(result)
    assert store.counts()["Eye geometry pending"] == 1
    assert list(store.pending_eyes(float("inf")))[0].metrics.focus_reason == result.metrics.focus_reason

    service.failure.clear()
    updated = culler.retry_eye(result)
    assert culler.decider.decide(updated.metrics)[0] == "Keep"
    assert updated.decision == "Review" and updated.metrics.eye_geometry["signature"] == geometry_signature([landmark()])
    assert updated.metrics.prior_focus["decision"] == "Review"
    assert updated.metrics.prior_focus["focus_reason"] == result.metrics.focus_reason
    for field in ("overview", "exposure", "orientation", "raw_recovery", "description", "keywords", "capture_settings"):
        assert getattr(updated.metrics, field) == getattr(result.metrics, field)
    assert service.counts - calls == {"eye_focus": 2}
    assert store.put(updated) and "Eye geometry pending" not in store.counts()
    store.close()


def test_disjoint_focus_never_encodes_incidental_subject_and_preserves_original_box(tmp_path, service, monkeypatch):
    box = [0, 0, 480, 950]
    service.overview = judgment(subject_box=box, detail_boxes=[[650, 200, 980, 800], [150, 200, 350, 800]])
    original = Image.new("RGB", (1100, 800), "red")
    original.paste("blue", (560, 0, 1100, 800))
    analyzer = vision.OllamaVisionAnalyzer(model="mock", verify_vision=False)
    sent = []
    encode = analyzer._encode

    def record(image, edge):
        jpeg = encode(image, edge)
        sent.append((image.size, jpeg))
        return jpeg

    monkeypatch.setattr(analyzer, "_encode", record)
    metrics = analyzer.triage(original)
    assert metrics.subject_box == metrics.focus_context_box == box
    assert metrics.focus_detail_boxes == [[150, 200, 350, 800]]
    assert len(sent) == 3  # Overview, subject context and accepted detail.
    for _, contents in sent[1:]:
        image = Image.open(io.BytesIO(base64.b64decode(contents)))
        assert image.getpixel((image.width//2, image.height//2))[2] < 5
    service.overview = judgment(subject_box=[0, 0, 1000, 950],
                                detail_boxes=[[25, 100, 200, 450], [760, 150, 950, 570]])
    assert len(analyzer.triage(original).focus_detail_boxes) == 2  # A wide group is retained.


def test_raw_recovery_abstains_for_mirrored_preview_and_distinguishes_failure(monkeypatch):
    preview = Image.new("RGB", (100, 80), "black")
    preview.paste("white", (65, 0, 100, 80))
    mirrored = preview.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert mirrored.size == preview.size and mirrored.tobytes() != preview.tobytes()
    calls = []

    def render(_, ev):
        calls.append(ev)
        return mirrored

    analyzer = SimpleNamespace(assess_recovery=lambda *_: pytest.fail("unregistered comparison reached model"))
    monkeypatch.setattr(raw_recovery, "render", render)
    metrics = ImageMetrics.from_triage(judgment(exposure="badly_under"))
    path = Path("synthetic.NEF")
    raw_recovery.evaluate(path, preview, metrics, analyzer, geometry="embedded_preview")
    assert not calls and metrics.raw_recovery["status"] == "inconclusive"
    assert "recoverable" not in metrics.raw_recovery
    monkeypatch.setattr(raw_recovery, "render", lambda *_: mirrored.crop((0, 0, 90, 80)))
    raw_recovery.evaluate(path, preview, metrics, analyzer, geometry="libraw_half")
    assert metrics.raw_recovery["status"] == "inconclusive"

    def unreadable(*_):
        raise OSError("fixture decode failed")

    monkeypatch.setattr(raw_recovery, "render", unreadable)
    raw_recovery.evaluate(path, preview, metrics, analyzer, geometry="libraw_half")
    assert metrics.raw_recovery["status"] == "failed" and "recoverable" not in metrics.raw_recovery


def test_malformed_and_wrong_identity_cache_and_archive_rows_are_isolated(tmp_path):
    p, q = (sample(tmp_path / f"{name}.jpg", (64, 64)) for name in ("left", "right"))
    culler = BatchCuller(cache_dir=tmp_path / "cache", mode="fast")
    a, b = [culler.process_image(path) for path in (p, q)]
    cache_file = culler._get_cache_path(p)
    correct = json.loads(cache_file.read_text())
    for bad in ([], {**correct, "metrics": {**correct["metrics"], "eye_geometry": []}},
                {**correct, "filepath": str(q)}, {**correct, "metrics": {**correct["metrics"], "blur_score": "high"}}):
        cache_file.write_text(json.dumps(bad))
        assert culler._load_cached_result(p) is None
        assert culler._load_cached_result(q) is not None

    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    store.register([p, q])
    a.tags_pending = True
    assert store.put(a) and store.put(b)
    with store.db:
        store.db.execute("UPDATE jobs SET result=? WHERE path=?", (json.dumps({"decision": "Keep"}), str(p)))
    assert not list(store.pending_tags(float("inf")))
    assert [r.filepath for r in store.export_results()] == [q]
    assert store.counts()["Pending"] == 1 and list(store.pending()) == [p]
    store.close()


def burst_result(path, sharpness):
    metrics = ImageMetrics.from_triage(judgment(subject_sharpness="acceptable"), cv_sharpness=sharpness)
    metrics.subject_box = [0, 0, 1000, 1000]
    return CullResult(path, "Keep", .9, metrics, source_fingerprint=source_fingerprint(path),
                      capture_time=datetime(2024, 1, 1), capture_time_source="capture", phash="0123456789abcdef")


def burst_photos(tmp_path):
    banded = Image.fromarray(np.tile(np.repeat([40, 210] * 16, 8), (256, 1)).astype(np.uint8))
    soft = tmp_path / "soft.png"
    sharp = tmp_path / "sharp.png"
    banded.filter(ImageFilter.GaussianBlur(1.2)).save(soft)
    banded.save(sharp)
    return soft, sharp


def test_export_abstains_when_burst_winner_is_changed_during_decode(tmp_path, monkeypatch):
    soft, sharp = burst_photos(tmp_path)
    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    store.register([soft, sharp])
    assert store.put(burst_result(soft, .85)) and store.put(burst_result(sharp, .55))
    real_decode = extractor.RawThumbnailExtractor.extract

    def replacing(self, path):
        im = real_decode(self, path)
        if path == sharp:
            Image.new("L", (256, 256)).save(path)
        return im

    monkeypatch.setattr(extractor.RawThumbnailExtractor, "extract", replacing)
    path = tmp_path / "export.csv"
    assert write_csv(path, store.export_results()) == 1
    with path.open() as handle:
        item, = csv.DictReader(handle)
    assert item["filepath"] == str(soft) and item["decision"] == "Keep"
    assert not item["duplicate_of_path"] and item["source_fingerprint"] == source_fingerprint(soft)
    assert store.archive_summary(1)["omitted_active"] == 1
    assert list(store.pending()) == [sharp]
    store.close()


def test_burst_repeat_skips_both_decodes_only_for_same_source_region_and_membership(tmp_path, monkeypatch):
    soft, sharp = burst_photos(tmp_path)
    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    store.register([soft, sharp])
    assert store.put(burst_result(soft, .85)) and store.put(burst_result(sharp, .55))
    reads = []
    real_decode = extractor.RawThumbnailExtractor.extract

    def track(self, path):
        reads.append(path)
        return real_decode(self, path)

    monkeypatch.setattr(extractor.RawThumbnailExtractor, "extract", track)
    cold = list(store.export_results())
    assert len(reads) == 2
    warm = list(store.export_results())
    assert len(reads) == 2 and cold == warm
    assert {row.duplicate_of_path for row in warm if row.duplicate_of} == {str(sharp)}
    changed = burst_result(soft, .85)
    changed.metrics.subject_box = [30, 0, 990, 1000]
    store.put(changed)
    list(store.export_results())
    assert len(reads) == 4
    store.close()


def test_inventory_permission_failure_rolls_back_active_set_and_symlinks_are_excluded(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    p, q = (sample(folder / f"{name}.jpg", (64, 64)) for name in ("left", "right"))
    outside = tmp_path / "other"
    outside.mkdir()
    other = sample(outside / "unselected.jpg", (64, 64))
    (folder / "link.jpg").symlink_to(other)
    (folder / "dir-link").symlink_to(outside, target_is_directory=True)
    assert set(archive_run.image_paths(folder, [".jpg"], tmp_path / "out")) == {p, q}
    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    store.register([p, q])
    store.put(burst_result(q, .8))

    def permission(path):
        if path == p:
            raise PermissionError("fixture permission denied")
        return source_fingerprint(path)

    monkeypatch.setattr(archive_store, "source_fingerprint", permission)
    with pytest.raises(PermissionError):
        store.register([p])
    assert set(store.active_paths()) == {p, q}
    assert store.counts() == {"Keep": 1, "Pending": 1}
    store.close()


def synthetic_face(vector):
    geometry = landmark()
    return dict(feature=unit(vector), box=geometry[:4], landmarks=geometry[4:14],
                score=geometry[-1], eye_detail=1.0, thumb=b"fixture")


def test_people_centroids_are_exact_across_reload_and_replacement(tmp_path):
    centres = [np.eye(128, dtype=np.float32)[i] for i in range(2)]
    vectors = [centres[0] + weight * centres[1] for weight in (0, .3, -.4, .45, -.25)]
    paths = [tmp_path / f"{i}.jpg" for i in range(len(vectors))]
    for path in paths:
        path.touch()
    first, second = tmp_path / "one.sqlite3", tmp_path / "two.sqlite3"
    continuous = Catalogue(first)
    for path, vector in zip(paths, vectors):
        restart = Catalogue(second)
        for cat in (continuous, restart):
            assert cat.add_photo(path, [synthetic_face(vector)], fingerprint=source_fingerprint(path))
        restart.db.close()
    restart = Catalogue(second)
    assert len(continuous.ids) == len(restart.ids) == 1
    assert np.array_equal(continuous._sums[0], restart._sums[0])
    assert np.array_equal(continuous._matrix[0], restart._matrix[0])

    paths[1].write_bytes(b"synthetic replacement")
    continuous.add_photo(paths[1], [synthetic_face(centres[0])], fingerprint=source_fingerprint(paths[1]))
    expected = continuous._sums[0].copy()
    continuous.reload()
    assert np.array_equal(continuous._sums[0], expected)
    continuous.db.close()
    restart.db.close()


def test_people_merge_validation_waits_for_current_writer_snapshot(tmp_path):
    dbpath = tmp_path / "people.sqlite3"
    catalogue = Catalogue(dbpath)
    paths = [tmp_path / f"{i}.jpg" for i in range(2)]
    for i, path in enumerate(paths):
        path.touch()
        catalogue.add_photo(path, [synthetic_face(np.eye(128)[i])], fingerprint=source_fingerprint(path))
    source, target = catalogue.ids
    conflict, merge_waiting = threading.Event(), threading.Event()

    def merge():
        reader = Catalogue(dbpath)
        conflict.set()
        reader.db.set_trace_callback(lambda command: merge_waiting.set() if command == "BEGIN IMMEDIATE" else None)
        assert writer_changed.wait(3)
        try:
            with pytest.raises(ValueError, match="separate faces"):
                reader.merge(source, target)
        finally:
            reader.db.close()

    writer_changed = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(merge)
        assert conflict.wait(3)
        with catalogue.db:
            catalogue.db.execute("BEGIN IMMEDIATE")
            catalogue.db.execute("""INSERT INTO faces(photo_id,group_id,box,score,feature,thumb)
                SELECT photo_id,?,box,score,feature,thumb FROM faces WHERE group_id=?""", (target, source))
            writer_changed.set()
            assert merge_waiting.wait(3)
        future.result(timeout=3)
    assert catalogue.face_count(source) == 1 and catalogue.face_count(target) == 2
    catalogue.db.close()


def test_stale_named_face_is_retained_and_current_geometry_available(tmp_path):
    path = sample(tmp_path / "frame.jpg", (64, 64))
    db = tmp_path / "people.sqlite3"
    catalogue = Catalogue(db)
    face = synthetic_face(np.eye(128)[0])
    previous = source_fingerprint(path)
    catalogue.add_photo(path, [face], fingerprint=previous)
    gid = catalogue.ids[0]
    old = catalogue.faces(gid)[0]
    catalogue.name_faces([old[0]], "Synthetic Person")
    Image.new("RGB", (80, 80), "blue").save(path)
    current = source_fingerprint(path)
    assert catalogue.stale_named(path, current) and not catalogue.already_scanned(path, current)
    assert not catalogue.add_photo(path, [], fingerprint=current)
    assert catalogue.already_scanned(path, current)
    assert catalogue.faces(gid)[0][0:3] == (old[0], b"fixture", "Synthetic Person")
    assert read_geometry(db, path, current) == []
    catalogue.db.close()


def test_burst_cache_io_failure_leaves_exact_winner_unchanged(tmp_path, monkeypatch):
    soft, sharp = burst_photos(tmp_path)
    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    store.register([soft, sharp])
    store.put(burst_result(soft, .8))
    store.put(burst_result(sharp, .5))

    def fail(*_):
        raise sqlite3.OperationalError("fixture cache write failure")

    monkeypatch.setattr(store, "save_burst_measurements", fail)
    results = list(store.export_results())
    winner, = [result for result in results if result.is_best_of_group]
    assert winner.filepath == sharp
    store.close()


def test_inventory_rejects_source_that_became_out_of_root_symlink(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    expected = sample(folder / "frame.jpg", (64, 64))
    outside = sample(tmp_path / "unselected.jpg", (64, 64))
    store = ArchiveStore(tmp_path / "analysis.sqlite3", {})
    paths = archive_run.image_paths(folder, [".jpg"], tmp_path / "output")
    selected = next(paths)
    paths.close()
    expected.unlink()
    expected.symlink_to(outside)
    with pytest.raises(ValueError, match="resolves outside"):
        store.register([selected], root=folder)
    assert not list(store.active_paths())
    store.close()


@pytest.mark.parametrize("http_status", [429, 500, 503])
def test_generation_http_failures_are_shared_backend_errors_with_healthy_discovery(service, http_status):
    analyzer = vision.OllamaVisionAnalyzer(model="mock", verify_vision=False)
    service.failure["focus"] = http_status
    with pytest.raises(vision.BackendUnavailable, match=str(http_status)):
        analyzer._generate_json("fixture", ["synthetic"], vision.FOCUS_SCHEMA)
    analyzer.check_model()
