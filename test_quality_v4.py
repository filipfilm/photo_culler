from pathlib import Path
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from vision import OllamaVisionAnalyzer
from blur_detector import BlurDetector
from decision import CullDecider, REVIEW
from models import ImageMetrics, CullResult
from grouping import annotate_results
from extractor import RawThumbnailExtractor
from batch import BatchCuller

def test_subject_crop_coordinates_and_validation():
    im = Image.new("RGB", (2000, 1000))
    im.paste("red", (1400, 100, 1900, 600))
    crop = OllamaVisionAnalyzer.subject_crop(im, [700,100,950,600])
    assert crop.size == (500,500)
    assert crop.getpixel((250,250)) == (255,0,0)
    for box in (None, [1,2], [-1,0,500,500], [500,0,100,900], [0,0,1,1]):
        assert OllamaVisionAnalyzer.subject_crop(im, box) is None

def test_normalized_evidence_can_protect_blur_rejection():
    m = ImageMetrics.from_triage({"verdict":"delete", "subject_sharpness":"unusable", "exposure":"good"}, cv_sharpness=0.1)
    m.cv_normalized_sharpness = .9
    assert CullDecider().decide(m)[0] == REVIEW

def test_uncertain_focus_reviews():
    m = ImageMetrics.from_triage({"verdict":"keep", "subject_sharpness":"uncertain", "exposure":"good"}, cv_sharpness=.9)
    assert CullDecider().decide(m)[0] == REVIEW

def test_exif_orientation(tmp_path):
    im = Image.new("RGB",(80,40))
    exif = im.getexif()
    exif[274] = 6
    f = tmp_path/"rotated.jpg"
    im.save(f,exif=exif)
    assert RawThumbnailExtractor().extract(f).size == (40,80)

def test_no_hash_does_not_demote():
    m = ImageMetrics.from_triage({"subject_sharpness":"sharp","exposure":"good","framing":"fine"})
    rows = [CullResult(Path(str(i)), "Keep", .9, m, capture_time=datetime(2026,1,1)) for i in range(2)]
    annotate_results(rows)
    assert all(r.decision == "Keep" and r.group_size == 1 for r in rows)

def test_report_thumbnails_not_recrawled(tmp_path):
    (tmp_path/"cull_runs").mkdir()
    (tmp_path/"cull_runs"/"preview.jpg").touch()
    (tmp_path/"original.jpg").touch()
    c = BatchCuller(mode="fast")
    assert c.find_image_files(tmp_path, [".jpg"]) == [tmp_path/"original.jpg"]

def test_blur_vs_brightness():
    rng = np.random.default_rng(42)
    im = Image.fromarray(rng.integers(30,220,(600,800),dtype=np.uint8))
    det = BlurDetector()
    assert det.measure(im)["sharpness_score"] > det.measure(im.filter(ImageFilter.GaussianBlur(8)))["sharpness_score"]
    dark = det.measure(ImageEnhance.Brightness(im).enhance(.25))
    assert dark["normalized_sharpness_score"] >= dark["sharpness_score"]

def test_raw_saturation_uses_channel_white_levels():
    from types import SimpleNamespace
    values = np.zeros((6,6), dtype=np.uint16)
    colors = np.zeros((6,6), dtype=np.uint8)
    values[0,0] = 100
    values[0,3] = 100
    colors[0,3] = 1
    r = SimpleNamespace(raw_image_visible=values, raw_colors_visible=colors,
        camera_white_level_per_channel=[100,200,100,100], white_level=200)
    assert RawThumbnailExtractor._raw_saturation(r) == .25

def test_full_frame_and_focus_pass_remain_distinct():
    from vision import TRIAGE_SCHEMA, FOCUS_SCHEMA
    a = object.__new__(OllamaVisionAnalyzer)
    a.use_detail_crop = True
    a.blur_detector = BlurDetector()
    from exposure import ExposureMeter
    a.exposure_meter = ExposureMeter()
    a._encode = lambda im, edge: im.size
    def reply(prompt, views, schema):
        if schema is TRIAGE_SCHEMA:
            assert len(views) == 1
            return dict(subject="person", subject_box=[650,100,950,900], subject_sharpness="soft",
                exposure="badly_under", framing="fine", verdict="review", technical_issues=["camera shake"])
        assert schema is FOCUS_SCHEMA
        assert views[0] == (600,800)
        return dict(subject_sharpness="soft", reason="insufficient detail")
    a._generate_json = reply
    m = a.triage(Image.new("RGB",(2000,1000)))
    assert m.subject_sharpness == "uncertain" and "camera shake" not in m.technical_issues

def test_low_contrast_photo_with_normalized_detail_survives():
    m = ImageMetrics.from_triage({"verdict":"keep", "subject_sharpness":"sharp", "exposure":"good", "framing":"fine"}, cv_sharpness=0)
    m.cv_normalized_sharpness = .75
    assert CullDecider().decide(m)[0] == "Keep"

def test_phash_works_without_scipy():
    from grouping import compute_phash, _hash_distance
    rng = np.random.default_rng(42)
    im = Image.fromarray(rng.integers(30,220,(300,400),dtype=np.uint8))
    a = compute_phash(im)
    assert a and len(a) == 16 and _hash_distance(a,a) == 0
    assert _hash_distance("0000000000000000","ffffffffffffffff") == 64
