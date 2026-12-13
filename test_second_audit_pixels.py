"""Offline pixel, resource-bound and provenance regressions."""
import io
import struct
from types import SimpleNamespace
import zlib

import numpy as np
from PIL import Image, TiffImagePlugin
import pytest

import capture_settings
import extractor
from batch import BatchCuller
from decision import CullDecider
from models import ImageMetrics
from test_second_audit_recovery import judgment


@pytest.fixture
def synthetic_raw(tmp_path, monkeypatch):
    photo = tmp_path / "frame.NEF"
    photo.write_bytes(b"synthetic container")
    tool = tmp_path / "synthetic-exiftool"
    tool.write_bytes(b"synthetic optional metadata reader")
    rgb = np.arange(60 * 40 * 3, dtype=np.uint8).reshape((40, 60, 3))
    image = Image.fromarray(rgb)
    preview = io.BytesIO()
    exif = image.getexif()
    exif[274] = 6  # Rotate 90° clockwise.
    exif[34665] = {33437: TiffImagePlugin.IFDRational(4, 1)}
    image.save(preview, format="JPEG", exif=exif.tobytes())
    state = SimpleNamespace(photos=0, previews=0, develops=0, sensor=0, metadata=0, preview_present=True)
    state.metadata_response = b'[{"FNumber": 5.6}]'

    class RawFixture:
        sizes = SimpleNamespace(raw_width=60, raw_height=40)
        camera_white_level_per_channel = [255] * 4
        white_level = 255
        raw_colors_visible = np.zeros((40, 60), dtype=np.uint8)

        @property
        def raw_image_visible(self):
            state.sensor += 1
            return rgb[:, :, 0]

        def extract_thumb(self):
            state.previews += 1
            if not state.preview_present:
                raise ValueError("No embedded preview")
            return SimpleNamespace(data=preview.getvalue(), format="jpeg")

        def postprocess(self, **kwargs):
            state.develops += 1
            assert kwargs == dict(use_camera_wb=True, half_size=True, no_auto_bright=False, output_bps=8)
            return rgb

    from contextlib import nullcontext

    def open_raw(path):
        assert path == str(photo)
        state.photos += 1
        return nullcontext(RawFixture())

    def metadata(_):
        state.metadata += 1
        return state.metadata_response

    monkeypatch.setattr(extractor, "RAWPY_AVAILABLE", True)
    monkeypatch.setattr(extractor, "rawpy", SimpleNamespace(imread=open_raw, ThumbFormat=SimpleNamespace(JPEG="jpeg"),
                                                         __version__="fixture", libraw_version=(0, 0, 0)))
    monkeypatch.setattr(extractor, "exiftool_path", lambda: tool)
    monkeypatch.setattr(capture_settings, "_read_tool_output", metadata)
    return photo, tool, state


def test_pixel_only_raw_has_equal_oriented_preview_and_fallback_without_sensor_or_exif(synthetic_raw):
    photo, _, state = synthetic_raw
    reader = extractor.RawThumbnailExtractor()
    for preview_present in (True, False):
        state.preview_present = preview_present
        pixels = reader.extract(photo)
        assert state.sensor == state.metadata == (0 if preview_present else 1)
        full, info = reader.extract_with_info(photo)
        assert full.mode == pixels.mode and full.size == pixels.size and full.tobytes() == pixels.tobytes()
        assert pixels.size == ((40, 60) if preview_present else (60, 40))
        assert info["capture_settings"]["aperture"] == 5.6
        assert info["raw_geometry"] == ("embedded_preview" if preview_present else "libraw_half")
    assert (state.photos, state.previews, state.develops, state.sensor, state.metadata) == (4, 4, 2, 2, 2)


def test_malformed_optional_metadata_keeps_pixels_and_invalidates_previous_cache(synthetic_raw, tmp_path):
    photo, tool, state = synthetic_raw
    no_tool = extractor.RawThumbnailExtractor(enrich_exif=False)
    first = BatchCuller(cache_dir=tmp_path / "cache", mode="fast")
    state.metadata_response = b'[{"FNumber": 2.8}]'
    result = first.process_image(photo)
    assert result.metrics.capture_settings["aperture"] == 2.8
    assert first._load_cached_result(photo) is not None
    tool.write_bytes(b"synthetic ExifTool changed")
    second = BatchCuller(cache_dir=tmp_path / "cache", mode="fast")
    assert first.analysis_identity != second.analysis_identity
    assert second._load_cached_result(photo) is None
    for malformed in (b"[null]", b"[[]]", b'{"FNumber":2.8}', b'[{"FNumber":1,"FNumber":2}]'):
        state.metadata_response = malformed
        image, info = second.extractor.extract_with_info(photo)
        baseline = no_tool.extract(photo)
        assert image.tobytes() == baseline.tobytes()
        assert info["metadata_status"] == "failed"
        assert info["capture_settings"]["aperture"] == 4.0  # Surviving embedded EXIF.
    result = second.process_image(photo)
    assert result.decision != "Failed" and second._load_cached_result(photo) is None


def test_oversized_and_corrupt_image_headers_do_not_allocate_pixels(tmp_path, monkeypatch):
    # A real PNG header with no large raster data.
    ihdr = struct.pack(">IIBBBBB", 20001, 20002, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + chunk + struct.pack(">I", zlib.crc32(chunk))
    photo = tmp_path / "oversized.png"
    photo.write_bytes(header)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    reader = extractor.RawThumbnailExtractor(enrich_exif=False)
    monkeypatch.setattr(reader, "_oriented", lambda *_: pytest.fail("pixel decode reached"))
    assert reader.extract(photo) is None and reader.extract(corrupt) is None


def test_normalized_sharp_region_veto_changes_a_would_be_delete():
    metrics = ImageMetrics.from_triage(
        judgment(exposure="badly_over", verdict="delete", technical_issues=["completely white"]),
        cv_sharpness=.1, exposure_stats={"blown_fraction": .999},
    )
    metrics.cv_normalized_sharpness = .9
    assert CullDecider(sharp_evidence_vetoes_delete=False).decide(metrics)[0] == "Delete"
    assert CullDecider(sharp_evidence_vetoes_delete=True).decide(metrics)[0] == "Review"


def test_raw_original_timestamp_uses_existing_metadata_request(synthetic_raw):
    import json
    from datetime import datetime
    photo, _, state = synthetic_raw
    state.metadata_response = json.dumps([{"SourceFile": str(photo), "FNumber": 5.6,
        "DateTimeOriginal": "2025:08:03 11:58:15", "SubSecTimeOriginal": "08"}]).encode()
    _, info = extractor.RawThumbnailExtractor().extract_with_info(photo)
    assert state.metadata == 1
    assert info["capture_time_source"] == "capture"
    assert info["capture_time"] == datetime(2025, 8, 3, 11, 58, 15, 80000)
    assert info["capture_settings"] == {"aperture": 5.6}
