from datetime import datetime
import json
from pathlib import Path
import sqlite3

from PIL import Image
import pytest

import capture_settings as cs
from archive_store import ArchiveStore, result_to_json
from extractor import RawThumbnailExtractor
from models import CullResult, ImageMetrics
from provenance import source_fingerprint
from regroup_archive import repair_capture_times, snapshot_archive


def test_capture_time_requires_original_and_preserves_fraction():
    assert cs.original_time_fields({"ModifyDate": "2025:08:03 11:58:15"}) is None
    assert cs.parse_original_time("2025:08:03 11:58:15", "08") == datetime(2025,8,3,11,58,15,80000)
    assert cs.parse_original_time("2025:08:03 11:58:15", "123456789").microsecond == 123456
    assert cs.parse_original_time("2025:02:30 11:58:15") is None
    assert cs.parse_original_time("2025:08:03 11:58:15", "invalid").microsecond == 0


def test_exiftool_original_time_stays_out_of_optical_context(monkeypatch, tmp_path):
    p = tmp_path / "frame.nef"
    def read(args):
        assert "-DateTimeOriginal" in args and "-SubSecTimeOriginal" in args
        return json.dumps([{"SourceFile": str(p), "FNumber": 4,
                            "DateTimeOriginal":"2025:08:03 11:58:15", "SubSecTimeOriginal":"26"}]).encode()
    monkeypatch.setattr(cs, "_read_tool_output", read)
    capture = {}
    assert cs.from_file(p, tool="fake", strict=True, capture_info=capture) == {"aperture":4}
    assert capture == {"capture_time":datetime(2025,8,3,11,58,15,260000),"capture_time_source":"capture"}


def test_pillow_uses_original_subseconds_not_modified(tmp_path):
    im = Image.new("RGB",(32,32))
    exif = im.getexif()
    exif[306] = "2026:01:01 00:00:00"
    exif[34665] = {36867: "2025:08:03 11:58:15", 37521:"08"}
    p = tmp_path/"frame.jpg"
    im.save(p,exif=exif.tobytes())
    _, info = RawThumbnailExtractor(enrich_exif=False).extract_with_info(p)
    assert info["capture_time_source"] == "capture"
    assert info["capture_time"] == datetime(2025,8,3,11,58,15,80000)


def test_batch_repair_rejects_unexpected_exiftool_path(monkeypatch,tmp_path):
    p=tmp_path/"a.nef"
    monkeypatch.setattr(cs,"_read_tool_output",lambda _:json.dumps(
        [{"SourceFile":str(tmp_path/"b.nef"),"DateTimeOriginal":"2025:08:03 11:58:15"}]).encode())
    with pytest.raises(ValueError):
        cs.read_original_times([p],tool="fake")


def test_snapshot_repair_regroups_without_changing_original_quality(tmp_path,monkeypatch):
    folder=tmp_path/"photos"
    folder.mkdir()
    paths=[folder/f"{i}.nef" for i in (1,2,3)]
    for p in paths: p.write_bytes(p.name.encode())
    tool=tmp_path/"exiftool"
    tool.write_text("fixture")
    source=ArchiveStore(tmp_path/"source.sqlite3",{"test":True})
    source.register(paths)
    for p in paths:
        r=CullResult(filepath=p,decision="Keep",confidence=.8,
                     metrics=ImageMetrics(.8,.8,.8,.8,subject_sharpness="sharp"),
                     capture_time=datetime(2025,8,3,11,58,15),capture_time_source="exif_modified",
                     source_fingerprint=source_fingerprint(p),phash="0000000000000000",
                     visual_digest=p.name,processing_ms=42)
        assert source.put(r)
    original=source.db.execute("SELECT result FROM jobs ORDER BY path").fetchall()
    assert all(r.group_size==1 for r in source.export_results(use_peaking=False))
    identity=snapshot_archive(source.path,tmp_path/"copy.sqlite3")
    copy=ArchiveStore(tmp_path/"copy.sqlite3",identity)
    def read(args):
        return json.dumps([{"SourceFile":str(paths[0]),"DateTimeOriginal":"2025:08:03 11:58:15","SubSecTimeOriginal":"08"},
                           {"SourceFile":str(paths[1]),"DateTimeOriginal":"2025:08:03 11:58:15","SubSecTimeOriginal":"26"},
                           {"SourceFile":str(paths[2]),"ModifyDate":"2025:08:03 11:58:15"}]).encode()
    monkeypatch.setattr(cs,"_read_tool_output",read)
    stats=repair_capture_times(copy,tool=tool)
    assert stats["repaired"]==2 and stats["no_original_timestamp"]==1
    assert copy.counts()=={"Keep":3}
    assert source.db.execute("SELECT result FROM jobs ORDER BY path").fetchall()==original
    rows=list(copy.export_results(use_peaking=False))
    assert sorted(r.group_size for r in rows)==[1,2,2]
    assert sum(r.decision=="Review" for r in rows)==1
    assert all(r.processing_ms==42 for r in rows)
    copy.close()
    source.close()


@pytest.mark.parametrize("suffix", [".JPG", ".jpeg", ".HEIC", ".heif"])
def test_rendered_camera_and_phone_files_preserve_original_time(tmp_path, suffix):
    im = Image.new("RGB",(96,64),(92,130,165))
    exif = im.getexif()
    exif[272] = "Apple iPhone" if suffix.lower() in (".heic",".heif") else "GoPro HERO"
    exif[274] = 6
    exif[306] = "2026:01:01 00:00:00"
    exif[34665] = {36867: "2025:08:03 11:58:15", 37521:"26"}
    p = tmp_path / ("phone" + suffix)
    if suffix.lower() in (".heic",".heif"):
        pillow_heif = pytest.importorskip("pillow_heif", reason="Install the optional HEIF decoder to test phone HEIC files")
        pillow_heif.register_heif_opener()
        im.save(p,format="HEIF",exif=exif.tobytes())
    else:
        im.save(p,format="JPEG",exif=exif.tobytes())
    pixels, info = RawThumbnailExtractor(enrich_exif=False).extract_with_info(p)
    assert pixels is not None and pixels.size == (64,96)
    assert info["capture_time_source"] == "capture"
    assert info["capture_time"] == datetime(2025,8,3,11,58,15,260000)


def test_rendered_capture_metadata_fallback_preserves_pixels(monkeypatch,tmp_path):
    p=tmp_path/"phone.jpg"
    Image.new("RGB",(64,64)).save(p)
    tool=tmp_path/"fake-exiftool"
    tool.write_text("fixture")
    import extractor
    monkeypatch.setattr(extractor,"exiftool_path",lambda:tool)
    def read(args):
        assert "StructFormat=JSONQ" in args
        return json.dumps([{"SourceFile":str(p),"DateTimeOriginal":"2025:08:03 11:58:15","SubSecTimeOriginal":"26"}]).encode()
    monkeypatch.setattr(cs,"_read_tool_output",read)
    reader=RawThumbnailExtractor()
    im,info=reader.extract_with_info(p)
    assert im.tobytes()==reader.extract(p).tobytes()
    assert info["capture_time_source"]=="capture"
    assert info["capture_time"].microsecond==260000


def test_repair_mixed_formats_and_existing_second_precision(tmp_path,monkeypatch):
    folder=tmp_path/"photos"
    folder.mkdir()
    paths=[folder/n for n in ("gopro.JPG","phone.HEIC","camera.NEF","export.jpeg")]
    for p in paths: p.write_bytes(p.name.encode())
    tool=tmp_path/"exiftool"
    tool.write_text("fixture")
    db=ArchiveStore(tmp_path/"mixed.sqlite3",{"test":True})
    db.register(paths)
    for i,p in enumerate(paths):
        assert db.put(CullResult(filepath=p,decision="Keep",confidence=.8,
            metrics=ImageMetrics(.8,.8,.8,.8,subject_sharpness="sharp"),
            capture_time=datetime(2025,8,3,11,58,15),
            capture_time_source="capture" if i==0 else "exif_modified",
            source_fingerprint=source_fingerprint(p),phash="0000000000000000",
            visual_digest=p.name))
    def read(args):
        assert "StructFormat=JSONQ" in args
        return json.dumps([{"SourceFile":str(p),"DateTimeOriginal":"2025:08:03 11:58:15",
             "SubSecTimeOriginal":v} for p,v in zip(paths[:3],("26","08","45"))]+
             [{"SourceFile":str(paths[3]),"ModifyDate":"2025:08:03 11:58:15"}]).encode()
    monkeypatch.setattr(cs,"_read_tool_output",read)
    summary=repair_capture_times(db,tool=tool)
    assert summary["repaired"]==3 and summary["no_original_timestamp"]==1
    rows=list(db.export_results(use_peaking=False))
    assert sorted(r.group_size for r in rows)==[1,3,3,3]
    assert {r.capture_time.microsecond for r in rows if r.capture_time_source=="capture"}=={80000,260000,450000}
    db.close()
