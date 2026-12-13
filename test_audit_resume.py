"""Regression tests for source identity, resumability and catalogue scale."""
import csv
from datetime import datetime
from pathlib import Path
import os
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import pytest

import archive_run
import batch
import people
from archive_store import ArchiveStore
from batch import BatchCuller
from config import Config
from eye_focus import EyeGeometry, geometry_signature
from focus_audit import enrich_store
from grouping import annotate_results
from models import CullResult, ImageMetrics
from people import Catalogue
from provenance import SourceChanged, source_fingerprint
from vision import BackendUnavailable, ModelChanged


def photo(path, color="gray"):
    Image.new("RGB", (100, 100), color).save(path)
    return path


def row(path, decision="Keep", **kwargs):
    return CullResult(path, decision, .9, ImageMetrics(.9, .9, .9, .9),
                      source_fingerprint=source_fingerprint(path), **kwargs)


def face(x=.1):
    return dict(box=[x, .1, .2, .2], score=.98, landmarks=[.15, .16] * 5,
                feature=np.ones(128, dtype=np.float32), eye_detail=1.0, thumb=b"synthetic")


class FakeAnalyzer:
    digest = "test-digest"
    use_detail_crop = True

    def __init__(self, *, host, model, **kwargs):
        self.host = host
        self.model = model or "mock:latest"
        self.fingerprint = {"digest": self.digest, "server_version": "test-version"}

    def check_model(self):
        if self.fingerprint["digest"] != self.digest:
            raise ModelChanged("digest changed")

    def prepare_visual(self, image, *, gray=None):
        return None

    def analyze(self, image, **kwargs):
        overview = dict(subject="test", subject_box=[0, 0, 1000, 1000], detail_boxes=[],
                        orientation="upright", technical_issues=[], verdict_reason="", verdict="keep",
                        subject_sharpness="sharp", exposure="good", framing="fine")
        metrics = ImageMetrics.from_triage(overview)
        metrics.overview = overview
        return metrics

    def refresh_focus(self, image, metrics, geometry):
        metrics.focus_reason = "Synthetic focus refresh"

    def describe(self, image):
        return "", []


def test_archive_per_file_failures_do_not_stall_and_tags_retry_without_quality(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    output = tmp_path / "exports"
    good = photo(folder / "zz-good.jpg")
    for i in range(12):
        (folder / f"{i:02}.jpg").write_bytes(b"permanently unreadable")
    jobs = []
    tag_calls = []

    class Analyzer(FakeAnalyzer):
        def analyze(self, image, **kwargs):
            jobs.append(image.size)
            return super().analyze(image, **kwargs)

        def describe(self, image):
            tag_calls.append(image.size)
            if len(tag_calls) == 1:
                return "", []
            return "A valid synthetic caption", ["synthetic"]

    monkeypatch.setattr(batch, "OllamaVisionAnalyzer", Analyzer)
    monkeypatch.setattr(archive_run.Config, "load", lambda: Config(cache_dir=str(tmp_path / "cache")))
    monkeypatch.setattr(archive_run, "scan", lambda *args, **kwargs: 0)
    monkeypatch.setattr(archive_run, "check_space", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["archive_run.py", str(folder), "--output", str(output),
                                      "--db", str(tmp_path / "people.sqlite3"), "--model", "mock:latest"])
    monkeypatch.setattr(archive_run.signal, "signal", lambda *args: None)
    assert archive_run.main() == 1  # Quality committed even without its tags.
    checkpoint = next(output.glob("*.sqlite3"))
    with sqlite3.connect(checkpoint) as db:
        assert db.execute("SELECT decision,tags_pending FROM jobs WHERE path=?", (str(good),)).fetchone() == ("Keep", 1)
        assert db.execute("SELECT COUNT(*) FROM jobs WHERE decision='Failed'").fetchone()[0] == 12
    assert archive_run.main() == 1  # Unreadable files remain visible in the exit status.
    assert jobs == [(100, 100)]
    assert tag_calls == [(100, 100), (100, 100)]
    with sorted(output.glob("*.csv"))[-1].open() as handle:
        rows = list(csv.DictReader(handle))
    assert next(item for item in rows if item["filename"] == good.name)["description"] == "A valid synthetic caption"


def test_resume_schedules_untouched_before_previous_failures(tmp_path):
    photos = [photo(tmp_path / f"{i:02}.jpg") for i in range(13)]
    store = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    store.register(photos)
    for path in photos[:-1]:
        assert store.put(row(path, "Failed"))
    assert next(store.pending()) == photos[-1]
    store.close()


def test_folder_continues_cpu_failures_but_stops_for_shared_backend(tmp_path, monkeypatch):
    for i in range(12):
        (tmp_path / f"{i:02}.jpg").write_bytes(b"bad")
    good = photo(tmp_path / "zz.jpg")
    fast = BatchCuller(mode="fast", max_workers=1)
    results = fast.cull_folder(tmp_path, group_bursts=False)
    assert len(results) == 13 and results[-1].filepath == good and results[-1].decision != "Failed"
    assert fast.aborted_reason is None

    monkeypatch.setattr(batch, "OllamaVisionAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(batch, "CONSECUTIVE_FAILURE_LIMIT", 2)
    for i in range(4):
        photo(tmp_path / f"valid{i}.jpg")
    accurate = BatchCuller(max_workers=1)

    def offline():
        raise BackendUnavailable("offline")

    monkeypatch.setattr(accurate.analyzer, "check_model", offline)
    results = accurate.cull_folder(tmp_path, group_bursts=False, image_files=sorted(tmp_path.glob("valid*.jpg")))
    assert len(results) == 2 and all(r.failure_kind == "backend" for r in results)
    assert accurate.aborted_reason


def replace_preserving_size_and_mtime(path):
    entry = path.stat()
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(path.read_bytes())
    os.utime(replacement, ns=(entry.st_atime_ns, entry.st_mtime_ns))
    replacement.replace(path)


def test_prepared_pixels_cannot_be_cached_or_committed_after_replacement(tmp_path):
    path = photo(tmp_path / "photo.jpg")
    culler = BatchCuller(tmp_path / "cache", mode="fast")
    store = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    store.register([path])
    prepared = culler.prepare_image(path)
    replace_preserving_size_and_mtime(path)
    analyzed = culler.analyze_prepared(path, prepared)
    assert analyzed.decision == "Failed" and analyzed.failure_kind == "source"
    assert not list((tmp_path / "cache").glob("*.json"))
    assert not store.put(analyzed)
    assert store.counts() == {"Pending": 1}

    store.register([path])
    analyzed = culler.process_image(path)
    replace_preserving_size_and_mtime(path)
    assert not store.put(analyzed)
    assert list(store.export_results()) == []
    assert list(store.pending()) == [path]
    assert culler._load_cached_result(path) is None
    store.close()


def test_cache_key_includes_context_host_and_digest_and_binds_current_path(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "OllamaVisionAnalyzer", FakeAnalyzer)
    path = photo(tmp_path / "photo.jpg")
    cache = tmp_path / "cache"
    base = BatchCuller(cache, with_tags=False, ollama_host="http://127.0.0.1:11434")
    other_context = BatchCuller(cache, with_tags=False, context_tokens=4096, ollama_host=base.ollama_host)
    other_host = BatchCuller(cache, with_tags=False, ollama_host="http://127.0.0.1:2234")
    monkeypatch.chdir(tmp_path)
    assert base.process_image(Path(path.name)).filepath.name == path.name
    assert base._load_cached_result(path).filepath == path
    assert other_context._load_cached_result(path) is None
    assert other_host._load_cached_result(path) is None
    identity = {"analysis": base.analysis_identity}
    checkpoint = tmp_path / "archive.sqlite3"
    store = ArchiveStore(checkpoint, identity)
    store.close()

    monkeypatch.setattr(FakeAnalyzer, "digest", "replaced-tag")
    changed = BatchCuller(cache, with_tags=False, ollama_host=base.ollama_host)
    assert changed._load_cached_result(path) is None
    assert base.process_image(path).failure_kind == "model"
    with pytest.raises(ValueError, match="provenance"):
        ArchiveStore(checkpoint, {"analysis": changed.analysis_identity})


def test_legacy_cache_and_checkpoints_are_not_reused(tmp_path):
    path = photo(tmp_path / "photo.jpg")
    culler = BatchCuller(tmp_path / "cache", mode="fast")
    cache = culler._get_cache_path(path)
    cache.write_text('{"decision":"Keep","metrics":{}}')
    assert culler._load_cached_result(path) is None
    legacy = tmp_path / "legacy.sqlite3"
    store = ArchiveStore(legacy, {"version": "7", "model": "mutable"})
    store.close()
    original = legacy.read_bytes()
    with pytest.raises(ValueError, match="unverified"):
        ArchiveStore(legacy, {"analysis": culler.analysis_identity})
    assert legacy.read_bytes() == original


def test_face_scan_rejects_replaced_source_and_retries(tmp_path, monkeypatch):
    path = photo(tmp_path / "photo.jpg")
    db_path = tmp_path / "people.sqlite3"

    class ReplacingAnalyzer:
        def analyze(self, image):
            replace_preserving_size_and_mtime(path)
            return [face()]

    monkeypatch.setattr(people, "FaceAnalyzer", ReplacingAnalyzer)
    assert people.scan(tmp_path, db_path, paths=[path], total=1) == 1
    catalogue = Catalogue(db_path)
    assert not catalogue.already_scanned(path)
    assert catalogue.summary()["faces"] == 0
    catalogue.db.close()

    monkeypatch.setattr(people, "FaceAnalyzer", lambda: type("Detector", (), {"analyze": lambda self, image: [face()]})())
    assert people.scan(tmp_path, db_path, paths=[path], total=1) == 0
    catalogue = Catalogue(db_path)
    assert catalogue.already_scanned(path) and catalogue.summary()["faces"] == 1
    catalogue.db.close()


def test_face_rescan_rolls_back_replacement_and_index_on_interrupt(tmp_path):
    path = photo(tmp_path / "photo.jpg")
    catalogue = Catalogue(tmp_path / "people.sqlite3")
    old_fp = source_fingerprint(path)
    assert catalogue.add_photo(path, [face()], fingerprint=old_fp)
    old_groups = catalogue.groups()
    old_faces = catalogue.faces(old_groups[0][0])
    replace_preserving_size_and_mtime(path)

    def interrupted():
        yield face(.6)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        catalogue.add_photo(path, interrupted(), fingerprint=source_fingerprint(path))
    assert catalogue.groups() == old_groups
    assert catalogue.faces(old_groups[0][0]) == old_faces
    assert catalogue.ids == [old_groups[0][0]] and catalogue.counts == [1]
    assert catalogue.db.execute("SELECT source_fingerprint FROM photos").fetchone() == (old_fp,)
    catalogue.db.close()


def test_rescan_serializes_with_reviewer_and_never_reuses_stale_face_id(tmp_path, monkeypatch):
    path = photo(tmp_path / "photo.jpg")
    db_path = tmp_path / "people.sqlite3"
    catalogue = Catalogue(db_path)
    assert catalogue.add_photo(path, [face()], fingerprint=source_fingerprint(path))
    old_id = catalogue.db.execute("SELECT id FROM faces").fetchone()[0]
    replace_preserving_size_and_mtime(path)
    at_write = threading.Event()
    entered = threading.Event()
    original_suggest = catalogue._suggest

    def suggest(vector, used):
        at_write.set()
        assert entered.wait(5)
        return original_suggest(vector, used)

    reviewer_ready = threading.Event()

    def connect_and_review():
        reviewer = Catalogue(db_path)
        reviewer_ready.set()
        try:
            assert at_write.wait(5)
            entered.set()
            with pytest.raises(ValueError, match="changed"):
                reviewer.name_faces([old_id], "Synthetic")
        finally:
            reviewer.db.close()

    monkeypatch.setattr(catalogue, "_suggest", suggest)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(connect_and_review)
        assert reviewer_ready.wait(5)
        assert catalogue.add_photo(path, [face()], fingerprint=source_fingerprint(path))
        future.result()
    new_id, label = catalogue.db.execute("SELECT id,confirmed_name FROM faces").fetchone()
    assert new_id != old_id and label is None
    second = Catalogue(db_path)
    second.name_faces([new_id], "Reviewer confirmed")
    second.db.close()
    replace_preserving_size_and_mtime(path)
    assert not catalogue.add_photo(path, [face()], fingerprint=source_fingerprint(path))
    assert catalogue.db.execute("SELECT confirmed_name FROM faces").fetchone()[0] == "Reviewer confirmed"
    catalogue.db.close()


def test_geometry_recovery_refreshes_only_dependent_results(tmp_path, monkeypatch):
    db_path = tmp_path / "people.sqlite3"
    p = photo(tmp_path / "a.jpg")
    q = photo(tmp_path / "b.jpg")
    store = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    store.register([p, q])
    for path in (p, q):
        result = row(path)
        result.metrics.subject_box = [0, 0, 1000, 1000]
        store.put(result)
    assert enrich_store(store, db_path) == 2
    assert enrich_store(store, db_path) == 0

    catalogue = Catalogue(db_path)
    assert catalogue.add_photo(p, [], fingerprint=source_fingerprint(p))
    assert enrich_store(store, db_path) == 1
    assert catalogue.add_photo(q, [face()], fingerprint=source_fingerprint(q))
    assert enrich_store(store, db_path) == 1
    assert enrich_store(store, db_path) == 0
    current = list(store.export_results(grouping=False))
    assert [r.metrics.focus_audit["geometry"]["status"] for r in current] == ["no_faces", "faces"]
    catalogue.db.close()
    store.close()


def test_eye_detector_failure_stays_provisional_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "OllamaVisionAnalyzer", FakeAnalyzer)
    path = photo(tmp_path / "photo.jpg")
    db_path = tmp_path / "people.sqlite3"
    culler = BatchCuller(tmp_path / "cache", eye_focus=True, people_db=db_path, with_tags=False)
    real_get = EyeGeometry.get

    def failed_geometry(*args):
        raise RuntimeError("detector offline")

    monkeypatch.setattr(EyeGeometry, "get", failed_geometry)
    first = culler.process_image(path)
    assert first.decision == "Keep" and first.metrics.eye_geometry["status"] == "unavailable"
    assert culler._load_cached_result(path) is None
    archive = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    archive.register([path])
    archive.put(first)
    assert archive.counts()["Eye geometry pending"] == 1
    assert culler.retry_eye(first) is None

    monkeypatch.setattr(EyeGeometry, "get", real_get)
    people_db = Catalogue(db_path)
    assert people_db.add_photo(path, [], fingerprint=source_fingerprint(path))
    archive.refresh_eye_jobs(culler.eye_geometry)
    assert [r.filepath for r in archive.pending_eyes(float("inf"))] == [path]
    updated = culler.retry_eye(first)
    assert updated.metrics.eye_geometry["status"] == "no_faces"
    assert updated.metrics.eye_geometry["signature"] == geometry_signature([])
    archive.put(updated)
    archive.refresh_eye_jobs(culler.eye_geometry)
    assert list(archive.pending_eyes(float("inf"))) == []
    assert archive.counts() == {"Keep": 1}
    archive.close()
    people_db.db.close()


def test_progress_aggregates_inventory_once_and_export_splits_long_burst(tmp_path):
    photos = [tmp_path / f"{i:04}.jpg" for i in range(257)]
    for path in photos:
        path.touch()
    store = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    store.register(photos)
    statements = []
    store.db.set_trace_callback(statements.append)
    for i, path in enumerate(photos, 1):
        frame = row(path, capture_time=datetime(2026, 1, 1), capture_time_source="capture", phash="0123")
        frame.metrics.cv_sharpness = i / len(photos)
        assert store.put(frame)
        assert store.counts().get("Keep") == i
    aggregates = [sql for sql in statements if "COUNT(*)" in sql.upper()]
    assert len(aggregates) == 1
    exported = list(store.export_results(use_peaking=False))
    assert [(r.filepath, r.group_size) for r in exported if r.is_best_of_group] == [
        (photos[255], 256), (photos[256], 1),
    ]
    assert store.counts() == {"Keep": 257}
    store.close()


def test_people_thumbnail_pages_are_bounded_in_sql(tmp_path):
    catalogue = Catalogue(tmp_path / "people.sqlite3")
    for i in range(27):
        path = tmp_path / f"{i}.jpg"
        path.touch()
        catalogue.add_photo(path, [face()], fingerprint=source_fingerprint(path))
    gid = catalogue.groups()[0][0]
    statements = []
    catalogue.db.set_trace_callback(statements.append)
    first = catalogue.faces(gid, limit=20)
    last = catalogue.faces(gid, limit=20, offset=20)
    assert catalogue.face_count(gid) == 27
    assert len(first) == 20 and len(last) == 7
    assert first[-1][0] < last[0][0]
    assert "LIMIT 20 OFFSET 20" in next(sql for sql in statements if "OFFSET 20" in sql)
    catalogue.db.close()


def test_import_mtime_and_perceptual_hash_collision_are_not_burst_evidence(tmp_path):
    p = photo(tmp_path / "black.jpg", "black")
    q = photo(tmp_path / "white.jpg", "white")
    r = photo(tmp_path / "another-black.jpg", "black")
    for path in (p, q, r):
        os.utime(path, (1_800_000_000, 1_800_000_000))
    culler = BatchCuller(mode="fast")
    results = [culler.process_image(path) for path in (p, q, r)]
    assert {item.capture_time_source for item in results} == {"mtime"}
    for item in results:
        item.decision = "Keep"
        item.phash = "0000000000000000"  # Exercise a perceptual-hash collision.
    assert results[0].visual_digest == results[2].visual_digest != results[1].visual_digest
    annotate_results(results, use_peaking=False)
    assert results[1].decision == "Keep" and results[1].group_size == 1
    assert sorted(result.group_size for result in results) == [1, 2, 2]


def test_archive_treats_retargeted_job_as_pending_without_rebinding_its_match(tmp_path):
    path = photo(tmp_path / "old.jpg")
    other = photo(tmp_path / "other.jpg")
    store = ArchiveStore(tmp_path / "archive.sqlite3", {"test": True})
    store.register([path, other])
    ready = row(path)
    path.rename(path.with_suffix(".before"))
    path.symlink_to(other)
    assert not store.put(ready)
    assert store.counts() == {"Pending": 2}
    store.close()


def test_legacy_people_migration_preserves_confirmed_names_but_excludes_geometry(tmp_path):
    path = photo(tmp_path / "photo.jpg")
    db_path = tmp_path / "people.sqlite3"
    entry = path.stat()
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE photos(id INTEGER PRIMARY KEY,path TEXT UNIQUE NOT NULL,
                mtime INTEGER NOT NULL,size INTEGER NOT NULL,version TEXT NOT NULL);
            CREATE TABLE groups(id INTEGER PRIMARY KEY,label TEXT);
            CREATE TABLE faces(id INTEGER PRIMARY KEY,photo_id INTEGER,group_id INTEGER,
                box TEXT,score REAL,feature BLOB,thumb BLOB,eye_detail REAL,confirmed_name TEXT);
            INSERT INTO groups VALUES (1,'Confirmed legacy name');
        """)
        db.execute("INSERT INTO photos VALUES (1,?,?,?,'yunet2023-sface2021-v2')",
                   (str(path), entry.st_mtime_ns, entry.st_size))
        db.execute("INSERT INTO faces VALUES (7,1,1,'[0.1,0.1,0.2,0.2]',.98,?,?,1,'Confirmed legacy name')",
                   (face()["feature"].tobytes(), b"legacy synthetic thumbnail"))
    catalogue = Catalogue(db_path)
    assert catalogue.groups() == [(1, "Confirmed legacy name", 1, 1)]
    assert EyeGeometry(db_path).read(path, source_fingerprint(path)) is None
    assert not catalogue.add_photo(path, [face()], fingerprint=source_fingerprint(path))
    assert catalogue.faces(1)[0][:3] == (7, b"legacy synthetic thumbnail", "Confirmed legacy name")
    catalogue.db.close()
