import numpy as np
from PIL import Image,ImageFilter
from focus_peaking import measure,prompt_evidence

def test_blur_reduces_edge_acuity():
    im=Image.fromarray(np.tile(np.repeat([40,210]*16,8),(256,1)).astype(np.uint8))
    box=[0,0,1000,1000]
    sharp=measure(im,box)["subject"]
    soft=measure(im.filter(ImageFilter.GaussianBlur(2)),box)["subject"]
    assert sharp["edge_acuity_energy"]>soft["edge_acuity_energy"]
    assert "weak corroboration" in prompt_evidence({"test":1})

def test_textureless_not_blur():
    a=measure(Image.new("L",(256,256),128),[0,0,1000,1000])
    assert a["subject"]["status"]=="insufficient texture or visibility"
    assert a["outside_subject"]["status"]=="too small"

def test_burst_tie_break_only_for_comparable_images(tmp_path):
    from datetime import datetime
    from models import CullResult,ImageMetrics
    from grouping import group_photos,annotate_results
    from sidecars import culler_keywords
    from provenance import source_fingerprint
    def photo(name,img,cv):
        p=tmp_path/name;img.save(p)
        m=ImageMetrics.from_triage(dict(subject_sharpness="acceptable",exposure="good",framing="fine"),cv_sharpness=cv)
        m.subject_box=[0,0,1000,1000]
        return CullResult(p,"Keep",.9,m,capture_time=datetime(2026,1,1),capture_time_source="capture",phash="1234567890abcdef",
                          source_fingerprint=source_fingerprint(p))
    rng=np.random.default_rng(42)
    im=Image.fromarray(np.tile(np.repeat([40,210]*16,8),(256,1)).astype(np.uint8))
    # Mild blur preserves enough textured edge support for comparison.
    a=photo("soft.png",im.filter(ImageFilter.GaussianBlur(1.2)),.9)
    b=photo("sharp.png",im,.6)
    assert group_photos([a,b],use_peaking=False)[0].best is a
    assert group_photos([a,b])[0].best is b
    assert "Best Focus In Burst" in culler_keywords(b)
    assert a.decision==b.decision=="Keep"
    annotate_results([a,b])
    assert b.decision=="Keep" and a.decision=="Review"
    assert b.metrics.subject_sharpness=="acceptable"

def test_burst_abstains_when_exposure_or_subject_not_comparable(tmp_path):
    from focus_peaking import common_box,capture_compatible,choose_burst_focus
    from models import CullResult,ImageMetrics
    assert common_box([[0,0,400,400],[600,600,1000,1000]]) is None
    assert not capture_compatible({"iso":100},{"iso":800})
    a=CullResult(tmp_path/"a.jpg","Keep",.9,ImageMetrics(.9,.9,.9,.9))
    b=CullResult(tmp_path/"b.jpg","Keep",.9,ImageMetrics(.9,.9,.9,.9))
    def fail(_):raise AssertionError("Should not decode missing-box frames")
    assert choose_burst_focus([a,b],a,extract=fail) is a
