"""Synthetic publication, metadata, resolver and GUI regressions."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import plistlib
import sqlite3
import sys
import threading
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from click.testing import CliRunner
from PIL import Image
import pytest

import ab_eval
import archive_run
import safe_output
from archive_store import ArchiveStore
from culler_universal import cull_universal
from database_output import distinct_databases
from models import CullResult, ImageMetrics
from on1_plugin import app, install, review
from on1_plugin.resolve import ResolvedPhoto, resolve_paths
from people import Catalogue
from provenance import source_fingerprint
from sidecars import (DC, NEW_XMP, RDF, XML, XMP, XMP_NAMESPACE, WriteOptions, plan_sidecars,
                      read_existing_xmp, write_on1_sidecar, write_xmp_sidecar)


def row(path, decision="Keep", caption="", tags=(), pending=False):
    return CullResult(path, decision, .85, ImageMetrics(.9, .9, .9, .9,
                      description=caption, keywords=list(tags)), tags_pending=pending,
                      source_fingerprint=source_fingerprint(path))


def on1(path, metadata=None):
    target = path.with_suffix(".on1")
    target.write_text(json.dumps({"photos": {"1": {"name": path.name, "metadata": metadata or {}}}}))
    return target


def png(path):
    Image.new("RGB", (72, 72), "orange").save(path, format="PNG")
    return path


@pytest.mark.parametrize("names", [("Frame.NEF", "Frame.JPG"), ("frame.NEF", "FRAME.JPG")])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_xmp_ownership_is_rejected_before_writing(tmp_path, names, reverse):
    photos = [tmp_path / name for name in names]
    for photo in photos:
        photo.touch()
    shared = photos[0].with_suffix(".xmp")
    shared.write_text(NEW_XMP)
    old = shared.read_bytes()
    if reverse:
        photos.reverse()
    destinations, errors = plan_sidecars(photos, "xmp", qualified=True)
    assert not destinations and set(errors) == set(photos)
    assert not write_xmp_sidecar(row(photos[0], "Review"))
    assert not write_xmp_sidecar(row(photos[1], "Delete"))
    assert shared.read_bytes() == old
    assert len(list(tmp_path.glob("*.xmp"))) == 1


def test_qualified_xmp_plan_and_competing_conventions(tmp_path):
    photos = [tmp_path / f"Frame.{ext}" for ext in ("NEF", "JPG")]
    for photo in photos:
        photo.touch()
    assert not plan_sidecars(photos, "xmp")[0]
    plan, errors = plan_sidecars(photos, "xmp", qualified=True)
    assert not errors and len(set(plan.values())) == 2
    for photo, verdict in zip(photos, ("Keep", "Review")):
        assert write_xmp_sidecar(row(photo, verdict), destination=plan[photo])
        assert f"PhotoCuller:{verdict}" in plan[photo].read_text()
    shared = photos[0].with_suffix(".xmp")
    shared.write_text(NEW_XMP)
    baseline = {path: path.read_bytes() for path in [shared, *plan.values()]}
    assert not plan_sidecars(photos, "xmp")[0]
    assert not write_xmp_sidecar(row(photos[0], "Delete"), destination=plan[photos[0]])
    assert all(path.read_bytes() == original for path, original in baseline.items())


def test_same_sidecar_application_writers_read_and_merge_in_lock_order(tmp_path, monkeypatch):
    photo = png(tmp_path / "frame.png")
    destination = photo.with_suffix(".xmp")
    assert write_xmp_sidecar(row(photo, tags=["initial"]))
    entered, finish, second_started = threading.Event(), threading.Event(), threading.Event()
    exchange = safe_output._exchange
    first = True

    def gated_exchange(*args):
        nonlocal first
        if first:
            first = False
            entered.set()
            assert finish.wait(3)
        return exchange(*args)

    def second_write():
        second_started.set()
        return write_xmp_sidecar(row(photo, "Review", tags=["second"]))

    monkeypatch.setattr(safe_output, "_exchange", gated_exchange)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(write_xmp_sidecar, row(photo, tags=["first"]))
        assert entered.wait(3)
        b = pool.submit(second_write)
        assert second_started.wait(3)
        assert not b.done()
        finish.set()
        assert a.result(timeout=3) and b.result(timeout=3)
    assert read_existing_xmp(destination)["keywords"] == ["initial", "first", "second"]
    assert "PhotoCuller:Review" in destination.read_text()


def test_late_external_rename_recovers_displaced_version(tmp_path, monkeypatch, caplog):
    photo = png(tmp_path / "frame.png")
    sidecar = photo.with_suffix(".xmp")
    assert write_xmp_sidecar(row(photo))
    external = tmp_path / "editor-scratch"
    external.write_bytes(b"editor version after the final check")
    exchange = safe_output._exchange

    def late(directory, temporary, name):
        external.replace(sidecar)
        assert exchange(directory, temporary, name), "fixture filesystem needs atomic exchange"
        return True

    monkeypatch.setattr(safe_output, "_exchange", late)
    assert not write_xmp_sidecar(row(photo, "Review"))
    assert "displaced during publication" in caplog.text
    recovery, = tmp_path.glob(".photoculler-displaced-*")
    assert recovery.read_bytes() == b"editor version after the final check"
    assert "PhotoCuller:Review" in sidecar.read_text()


def test_exclusive_create_will_not_replace_new_external_sidecar(tmp_path, monkeypatch):
    photo = png(tmp_path / "frame.png")
    target = photo.with_suffix(".xmp")
    link = safe_output.os.link

    def late(*args, **kwargs):
        target.write_bytes(b"external creation")
        return link(*args, **kwargs)

    monkeypatch.setattr(safe_output.os, "link", late)
    assert not write_xmp_sidecar(row(photo))
    assert target.read_bytes() == b"external creation"
    assert not list(tmp_path.glob(".photoculler-*"))


def test_portable_recovery_snapshot_survives_interrupted_publish(tmp_path, monkeypatch):
    photo = png(tmp_path / "frame.png")
    target = photo.with_suffix(".xmp")
    assert write_xmp_sidecar(row(photo))
    before = target.read_bytes()
    monkeypatch.setattr(safe_output, "_exchange", lambda *_: False)

    def stop(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(safe_output.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        write_xmp_sidecar(row(photo, "Review"))
    backup, = tmp_path.glob(".photoculler-recovery-*")
    assert target.read_bytes() == backup.read_bytes() == before


@pytest.mark.skipif(sys.platform != "darwin", reason="tests Darwin fcopyfile metadata preservation")
def test_exchange_preserves_xattr_and_mode(tmp_path):
    photo = png(tmp_path / "frame.png")
    target = photo.with_suffix(".xmp")
    assert write_xmp_sidecar(row(photo))
    target.chmod(0o640)
    libc = ctypes.CDLL(None, use_errno=True)
    name = b"user.photoculler.audit"
    value = b"synthetic xattr"
    assert libc.setxattr(os.fsencode(target), name, value, len(value), 0, 0) == 0
    assert write_xmp_sidecar(row(photo, "Review"))
    output = ctypes.create_string_buffer(64)
    size = libc.getxattr(os.fsencode(target), name, output, len(output), 0, 0)
    assert output.raw[:size] == value and target.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("has_user_metadata", [False, True])
def test_pending_tags_preserve_both_formats_and_resume_can_fill_caption(tmp_path, override, has_user_metadata):
    photo = png(tmp_path / "frame.png")
    caption = "User caption" if has_user_metadata else ""
    tags = ["User keyword"] if has_user_metadata else []
    target = on1(photo, {"Description": caption, "Keywords": tags})
    if has_user_metadata:
        assert write_xmp_sidecar(row(photo, caption=caption, tags=tags))
    options = WriteOptions(force_description=True, clear_keywords=True, clear_description=True)
    provisional = row(photo, "Review", pending=True)
    assert write_on1_sidecar(provisional, override, options=options)
    assert write_xmp_sidecar(provisional, override, options=options)
    xmp = photo.with_suffix(".xmp")
    on1_metadata = json.loads(target.read_text())["photos"]["1"]["metadata"]
    assert on1_metadata["Description"] == caption
    assert [kw for kw in on1_metadata["Keywords"] if not kw.startswith(("PhotoCuller:", "Culler"))] == tags
    assert read_existing_xmp(xmp)["description"] == caption
    assert read_existing_xmp(xmp)["keywords"] == tags
    final = row(photo, caption="Completed caption", tags=["New keyword"])
    assert write_on1_sidecar(final, override)
    assert write_xmp_sidecar(final, override)
    expected = caption if has_user_metadata and not override else "Completed caption"
    assert json.loads(target.read_text())["photos"]["1"]["metadata"]["Description"] == expected
    assert read_existing_xmp(xmp)["description"] == expected


def document(inner):
    return f'<r:RDF xmlns:r="{RDF}" xmlns:d="{DC}" xmlns:a="{XMP}" xmlns:pc="{XMP_NAMESPACE}">{inner}</r:RDF>'


def test_legacy_caption_repair_requires_corroborating_photoculler_metadata(tmp_path):
    photo = png(tmp_path / "frame.png")
    xmp = photo.with_suffix(".xmp")
    for marker, expected in (("", "PhotoCuller: Review"), (' pc:decision="Review"', "New caption")):
        xmp.write_text(document(f'<r:Description r:about="" d:description="PhotoCuller: Review"{marker} />'))
        assert write_xmp_sidecar(row(photo, caption="New caption"))
        assert read_existing_xmp(xmp)["description"] == expected


def test_rdf_resource_selection_and_qualified_properties(tmp_path):
    photo = png(tmp_path / "frame.png")
    xmp = photo.with_suffix(".xmp")
    xmp.write_text(document("""
        <r:Description r:nodeID="blank" d:description="Blank caption" />
        <r:Description r:about="another" a:Rating="2" />
        <r:Description r:about="">
          <a:Rating r:parseType="Resource"><r:value>3</r:value><a:Other>qualifier</a:Other></a:Rating>
          <a:ModifyDate>2020-01-01T10:00:00-03:00</a:ModifyDate>
          <d:description><r:Alt>
            <r:li xml:lang="x-default" r:parseType="Resource"><r:value>Caption</r:value></r:li>
            <r:li xml:lang="es">Pie original</r:li>
          </r:Alt></d:description>
        </r:Description>
    """))
    assert write_xmp_sidecar(row(photo, caption="Replacement"),
                             options=WriteOptions(rating=5, force_rating=True, force_description=True))
    blank, other, primary = ET.parse(xmp).getroot()
    assert blank.attrib == {f"{{{RDF}}}nodeID": "blank", f"{{{DC}}}description": "Blank caption"}
    assert other.get(f"{{{XMP}}}Rating") == "2"
    assert primary.findtext(f"{{{XMP}}}Rating/{{{RDF}}}value") == "3"
    assert primary.findtext(f".//{{{RDF}}}li/{{{RDF}}}value") == "Caption"
    assert primary.find(f".//{{{RDF}}}li[@{{{XML}}}lang='es']").text == "Pie original"
    assert primary.get(f"{{{XMP}}}ModifyDate") is None
    from datetime import datetime
    assert datetime.fromisoformat(primary.findtext(f"{{{XMP}}}ModifyDate")).tzinfo is not None

    xmp.write_text(document('<r:Description r:about="" d:description="first"><d:description>second</d:description></r:Description>'))
    assert write_xmp_sidecar(row(photo, caption="Replacement"), override=True)
    primary = ET.parse(xmp).getroot()[0]
    assert primary.get(f"{{{DC}}}description") == "first"
    assert primary.findtext(f"{{{DC}}}description") == "second"


def test_duplicate_on1_entries_never_select_first_match(tmp_path):
    photo = png(tmp_path / "frame.png")
    target = photo.with_suffix(".on1")
    target.write_text(json.dumps({"photos": {str(i): {"name": photo.name} for i in range(2)}}))
    previous = target.read_bytes()
    assert not write_on1_sidecar(row(photo))
    assert target.read_bytes() == previous


def test_database_role_aliases_and_unrelated_and_symlink_companions_are_untouched(tmp_path):
    unrelated = tmp_path / "unrelated.sqlite3"
    with sqlite3.connect(unrelated) as connection:
        connection.execute("CREATE TABLE unrelated (contents TEXT)")
        connection.execute("INSERT INTO unrelated VALUES ('retain')")
    original = unrelated.read_bytes()
    with pytest.raises(ValueError, match="Unrecognized archive"):
        ArchiveStore(unrelated, {})
    with pytest.raises(ValueError, match="Unrecognized people"):
        Catalogue(unrelated)
    assert unrelated.read_bytes() == original

    path = tmp_path / "archive.sqlite3"
    store = ArchiveStore(path, {})
    with pytest.raises(ValueError, match="already in use"):
        ArchiveStore(path, {})
    store.close()
    with pytest.raises(ValueError, match="distinct"):
        distinct_databases(path, path)
    with pytest.raises(ValueError, match="Unrecognized people"):
        Catalogue(path)
    companion = path.with_name(path.name + "-wal")
    companion.symlink_to(unrelated)
    with pytest.raises(ValueError, match="regular file"):
        ArchiveStore(path, {})
    assert unrelated.read_bytes() == original and companion.is_symlink()


def test_archive_log_never_appends_through_legacy_alias(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    original = png(photos / "frame.jpg")
    content = original.read_bytes()
    output = tmp_path / "output"
    output.mkdir()
    legacy_log = output / "archive.log"
    legacy_log.symlink_to(original)
    monkeypatch.setattr(archive_run, "scan", lambda *_, **__: 0)
    monkeypatch.setattr(archive_run, "check_space", lambda *_, **__: None)
    monkeypatch.setattr(archive_run.signal, "signal", lambda *_, **__: None)
    from test_audit_resume import FakeAnalyzer
    import batch
    monkeypatch.setattr(batch, "OllamaVisionAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(sys, "argv", ["archive_run.py", str(photos), "--output", str(output),
                                      "--db", str(tmp_path / "people.sqlite3"), "--no-result-cache",
                                      "--model", "mock:latest"])
    assert archive_run.main() == 1  # Synthetic quality is complete, synthetic tags are pending.
    assert original.read_bytes() == content and legacy_log.is_symlink()
    assert len(list(output.glob("archive_*.log"))) == 1


def test_eval_output_alias_rejected_before_culler_initialization(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.csv"
    selected = tmp_path / "selected.csv"
    baseline.write_text(f"filename,filepath\nselected.csv,{selected}\n")
    selected.write_bytes(b"selected bytes")
    monkeypatch.setattr(ab_eval, "BatchCuller", lambda **_: pytest.fail("culler started"))
    for output in (baseline, selected):
        monkeypatch.setattr(sys, "argv", ["ab_eval.py", str(baseline), str(output), "--files", "selected.csv"])
        with pytest.raises(ValueError, match="aliases"):
            ab_eval.main()
    assert selected.read_bytes() == b"selected bytes" and baseline.read_text().startswith("filename")


def test_installer_uses_unique_stage_and_keeps_old_bundle_on_failed_compile(tmp_path, monkeypatch):
    scratch = tmp_path / "PhotoCuller.applescript"
    scratch.write_bytes(b"not installer data")
    monkeypatch.setattr(install, "needs_snapshot", lambda: False)
    monkeypatch.setattr(install, "register_with_launch_services", lambda _: None)

    def compile_fixture(command, **_):
        bundle, source = map(Path, command[-2:])
        assert source.parent == bundle.parent and source != scratch
        (bundle / "Contents" / "Resources").mkdir(parents=True)
        with (bundle / "Contents" / "Info.plist").open("xb") as handle:
            plistlib.dump({"CFBundleIdentifier": install.BUNDLE_ID}, handle)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(install.subprocess, "run", compile_fixture)
    bundle, _ = install.build(tmp_path, "/fixture/python", False)
    before = (bundle / "Contents" / "Info.plist").read_bytes()
    monkeypatch.setattr(install.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=1, stderr="fixture"))
    with pytest.raises(SystemExit, match="osacompile failed"):
        install.build(tmp_path, "/fixture/python", True)
    assert (bundle / "Contents" / "Info.plist").read_bytes() == before
    assert scratch.read_bytes() == b"not installer data"


def test_case_distinct_on1_selection_jpeg_and_ambiguous_render(tmp_path):
    names = ("frame.NEF", "frame.DNG", "frame.JPG", "frame-2.tif")
    for name in names:
        (tmp_path / name).touch()
    selected = resolve_paths([str(tmp_path / "frame.JPG"), str(tmp_path / "frame-2.tif")])
    assert {item.photo.name for item in selected} == {"frame.JPG", "frame-2.tif"}
    offers = []

    def choose(_, candidates):
        offers.extend(item.name for item in candidates)
        return next(item for item in candidates if item.suffix == ".DNG")

    assert resolve_paths([str(tmp_path / "frame-2.tif")], choose=choose)[0].photo.name == "frame.DNG"
    assert set(offers) == {"frame-2.tif", "frame.NEF", "frame.DNG"}
    xmp = tmp_path / "frame.xmp"
    xmp.touch()
    assert not resolve_paths([str(xmp)])
    # APFS may be case-insensitive. Exercise two actual inodes only when supported.
    lower, upper = tmp_path / "case.JPG", tmp_path / "CASE.JPG"
    lower.touch()
    if not upper.exists():
        upper.touch()
        assert len(resolve_paths([str(lower), str(upper)])) == 2


def test_gui_pending_edits_blocked_and_invalid_ratings_and_partial_writes(tmp_path, monkeypatch):
    photo = png(tmp_path / "frame.png")
    entry = review.Entry(ResolvedPhoto(photo, photo))
    window = object.__new__(review.ReviewWindow)
    window.current, window.entries, window.done_count = entry, [entry], 0
    window.progress = {}
    window.status = SimpleNamespace(config=lambda **_: None)
    window._show = lambda *_: None
    window._refresh_row = lambda *_: None
    window.keywords_box = SimpleNamespace(get=lambda *_: pytest.fail("pending widget committed"))
    window._commit_current()
    first = row(photo, caption="Model caption")
    window.on_result(0, first)
    entry.description_text = "User edit"
    window.on_result(0, first)
    assert entry.description_text == "User edit" and window.progress["value"] == 1
    for invalid in ("", "nonsense", "-1", "5.5", "6"):
        with pytest.raises(ValueError, match="rating"):
            review.validated_rating(invalid)
    assert review.validated_rating(" 4 ") == 4

    progress = []
    got = review.publish_selection(["on1", "xmp"], [(first, WriteOptions())], lambda: False,
                                   lambda *state: progress.append(state))
    assert got == (1, ["frame.png"], [], 0) and progress == [(1, 2), (2, 2)]
    got = review.publish_selection(["on1", "xmp"], [(first, WriteOptions())], lambda: True,
                                   lambda *_: pytest.fail("published after cancellation"))
    assert got == (0, [], [], 2)


def test_gui_worker_stops_at_close_and_drop_off_thread_never_calls_tk(tmp_path):
    photo = png(tmp_path / "frame.png")
    owner = object.__new__(app.PluginRun)
    owner.entries = [review.Entry(ResolvedPhoto(photo, photo)) for _ in range(3)]
    owner.cancelled = threading.Event()
    owner.config = SimpleNamespace(grouping_enabled=False)
    owner.window = SimpleNamespace(post=lambda *_: pytest.fail("late GUI delivery"))
    called = []

    def process(path):
        called.append(path)
        owner.cancelled.set()
        return row(path)

    owner._build_culler = lambda *_: SimpleNamespace(process_image=process, extractor=None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(owner._analyse, False).result(timeout=3)
    assert called == [photo]


def test_dry_run_writes_no_cache_reports_or_sidecars_and_excludes_file_symlinks(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    png(folder / "frame.jpg")
    other = png(tmp_path / "outside.png")
    (folder / "link.jpg").symlink_to(other)
    cache = tmp_path / "cache"
    run = CliRunner().invoke(cull_universal, [str(folder), "--fast", "--dry-run", "--report",
                                            "--cache-dir", str(cache)])
    assert run.exit_code == 0, run.output
    assert "1 photos to analyse" in run.output
    assert set(p.name for p in folder.iterdir()) == {"frame.jpg", "link.jpg"}
    assert not cache.exists()


def test_archive_rejects_pair_of_identical_database_roles_before_model_start(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    png(photos / "frame.png")
    same = tmp_path / "both.sqlite3"
    monkeypatch.setattr(archive_run.signal, "signal", lambda *_, **__: None)
    monkeypatch.setattr(archive_run, "check_space", lambda *_, **__: None)
    monkeypatch.setattr(archive_run, "BatchCuller", lambda **_: pytest.fail("culler started"))
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["archive_run.py", str(photos), "--output", str(output),
                                      "--db", str(same), "--run-db", str(same), "--model", "mock"])
    assert archive_run.main() == 2
    assert not same.exists() and not output.exists()


def test_report_does_not_render_a_replacement_as_the_analysed_photo(tmp_path):
    from cli import write_csv
    from report import generate_report

    photo = png(tmp_path / "frame.png")
    csv_path = tmp_path / "report.csv"
    write_csv(csv_path, [row(photo)])
    Image.new("RGB", (81, 81), "red").save(photo)
    html = generate_report(csv_path, thumbnails=True).read_text()
    assert "Source changed or unavailable" in html
    assert photo.as_uri() not in html and "<img" not in html


def test_thumbnail_output_directory_alias_is_rejected(tmp_path):
    from cli import write_csv
    from report import generate_report

    photo = png(tmp_path / "frame.png")
    csv_path = tmp_path / "report.csv"
    write_csv(csv_path, [row(photo)])
    external = tmp_path / "untouched"
    external.mkdir()
    (tmp_path / "report_thumbs").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="Thumbnail output directory is a symlink"):
        generate_report(csv_path, thumbnails=True)
    assert not list(external.iterdir()) and not csv_path.with_suffix(".html").exists()


def test_gui_callers_post_results_from_worker_and_break_on_backend(tmp_path, monkeypatch):
    from queue import Queue

    photo = png(tmp_path / "frame.png")
    window = object.__new__(review.ReviewWindow)
    window.events = Queue()
    window.cancelled = threading.Event()
    window.root = SimpleNamespace(after=lambda *_: pytest.fail("worker called Tk"))
    window.on_result = lambda *_: None
    window.on_analysis_finished = lambda *_: None
    owner = object.__new__(app.PluginRun)
    owner.entries = [review.Entry(ResolvedPhoto(photo, photo)) for _ in range(5)]
    owner.cancelled, owner.window = window.cancelled, window
    owner.config = SimpleNamespace(grouping_enabled=False)
    monkeypatch.setattr(app, "CONSECUTIVE_FAILURE_LIMIT", 2)
    calls = []

    def process(path):
        calls.append(path)
        result = row(path, "Failed")
        result.failure_kind = "backend"
        result.issues = ["Synthetic outage"]
        return result

    owner._build_culler = lambda *_: SimpleNamespace(process_image=process, extractor=None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(owner._analyse, False).result(timeout=3)
    events = [window.events.get_nowait() for _ in range(3)]
    assert calls == [photo, photo]
    assert [callback for callback, _ in events] == [window.on_result, window.on_result, window.on_analysis_finished]
    assert "stopped after 2" in events[-1][1][0]
