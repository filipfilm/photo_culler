from pathlib import Path
from PIL import Image
from models import ImageMetrics,CullResult
from decision import CullDecider
from sidecars import culler_keywords
from raw_recovery import useful_lift,should_try,evaluate
from vision import OllamaVisionAnalyzer

def metrics():
    return ImageMetrics.from_triage(dict(verdict="delete",subject_sharpness="uncertain",exposure="badly_under",framing="fine"))

def test_recoverable_keyword_and_review():
    m=metrics();m.raw_recovery={"recoverable":True}
    verdict,confidence,issues=CullDecider().decide(m)
    assert verdict=="Review"
    r=CullResult(filepath=Path("test.NEF"),decision=verdict,confidence=confidence,metrics=m,issues=issues)
    assert "Recoverable Underexposure" in culler_keywords(r)
    assert should_try(Path("test.NEF"),m,Image.new("RGB",(100,100)))
    assert not should_try(Path("test.jpg"),m,Image.new("RGB",(100,100)))

def test_exposure_lift_gate():
    b=dict(median=.10,blown=0,crushed=.10)
    assert useful_lift(b,dict(median=.25,blown=.01,crushed=.02))
    assert not useful_lift(b,dict(median=.25,blown=.9,crushed=.02))
    assert not useful_lift(b,dict(median=.12,blown=0,crushed=.08))

def test_rotation_keyword():
    m=metrics();m.orientation="rotate_cw"
    d,c,i=CullDecider().decide(m)
    assert d=="Review"
    r=CullResult(filepath=Path("test.jpg"),decision=d,confidence=c,metrics=m,issues=i)
    assert "Needs Rotation" in culler_keywords(r)

def test_rotation_pass():
    a=object.__new__(OllamaVisionAnalyzer)
    a._encode=lambda im,edge:im.size
    def reply(prompt,views,schema):
        assert views in ([(100,200)],[(100,200),(200,100),(200,100),(100,200)])
        return {"best":1,"reason":"upright"}
    a._generate_json=reply
    assert a.check_orientation(Image.new("RGB",(100,200)))=="rotate_cw"

def test_rotation_disagreement_is_unknown():
    a=object.__new__(OllamaVisionAnalyzer)
    a._encode=lambda im,edge:im.size
    replies=iter([{"best":1},{"best":2}])
    a._generate_json=lambda *args:next(replies)
    assert a.check_orientation(Image.new("RGB",(100,200)))=="unknown"
