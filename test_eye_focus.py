from provenance import source_fingerprint
import sqlite3,json
from PIL import Image
import numpy as np
from eye_focus import eye_patches,eye_views,read_geometry,EyeGeometry,MAX_PATCHES,EYE_FOCUS_SCHEMA,resolve_eye_focus
from people import Catalogue,VERSION
from vision import OllamaVisionAnalyzer

def row(x=.3,y=.25,bw=.4,bh=.5,score=.99):
    return [x,y,bw,bh,x+.25*bw,y+.3*bh,x+.75*bw,y+.3*bh,
            x+.5*bw,y+.5*bh,x+.3*bw,y+.8*bh,x+.7*bw,y+.8*bh,score]

def test_native_pixels_and_both_eyes():
    a=np.random.default_rng(42).integers(0,255,(1000,2000,3),dtype=np.uint8)
    im=Image.fromarray(a)
    out=eye_patches(im,[row()],[0,0,1000,1000])
    assert len(out)==2
    for crop,info in out:
        x0,y0,x1,y1=info["bounds"]
        assert np.array_equal(np.asarray(crop),a[y0:y1,x0:x1])
        assert info["size"]==[x1-x0,y1-y0]
    assert out[0][1]["face"]==out[1][1]["face"]
    assert out[1][1]["other_eye"]

def test_group_budget_and_wrong_subject():
    im=Image.new("RGB",(2000,1500),"gray")
    rows=[row(x=x,y=.2,bw=.18,bh=.2) for x in (.05,.28,.51,.75)]
    out=eye_patches(im,rows,[0,0,700,700])
    assert len(out)==MAX_PATCHES
    assert {m["face"] for _,m in out}=={1,2,3}
    assert not eye_patches(im,rows,[0,750,1000,1000])
    assert not eye_patches(im,[row(score=.5)],[0,0,1000,1000])
    assert not eye_patches(im,[row(bw=.001,bh=.002)],[0,0,1000,1000])
    assert not eye_patches(im,[row()[:-1]],[0,0,1000,1000])

def test_views_replace_rather_than_add_model_requests():
    im=Image.new("RGB",(2000,1500),"gray")
    a=object.__new__(OllamaVisionAnalyzer)
    a._encode=lambda im,edge:(im.size,edge)
    views,prompt,metadata=eye_views(a,im,[0,0,1000,1000],"person",[row()])
    assert len(views)<=4
    assert views[0][1]==1536
    assert all(v[1]==0 for v in views[1:])
    assert "iris boundaries" in prompt
    assert all("edge_evidence" in m for m in metadata)
    assert eye_views(a,im,[0,0,1000,1000],"person",[]) is None

def test_catalogue_geometry_read_reuse_and_stale_file(tmp_path):
    p=tmp_path/"a.jpg";p.write_bytes(b"test")
    db=tmp_path/"people.db";c=Catalogue(db)
    r=row()
    face=dict(box=r[:4],landmarks=r[4:14],score=r[-1],
              feature=np.ones(128,dtype=np.float32),thumb=b"thumb",eye_detail=1.)
    assert c.add_photo(p,[face],fingerprint=source_fingerprint(p))
    c.db.close()
    assert read_geometry(db,p)==[r]
    g=EyeGeometry(db)
    assert g.get(Image.new("RGB",(80,80)),p)==([r],"catalogue")
    assert not hasattr(g.local,"detector")
    p.write_bytes(b"changed")
    assert read_geometry(db,p) is None

def test_legacy_rows_are_not_replaced(tmp_path):
    p=tmp_path/"a.jpg";p.touch();db=tmp_path/"people.db";c=Catalogue(db)
    r=row()
    face=dict(box=r[:4],score=r[-1],feature=np.ones(128,dtype=np.float32),thumb=b"thumb",eye_detail=1.)
    assert c.add_photo(p,[face],fingerprint=source_fingerprint(p))
    c.db.execute("UPDATE faces SET confirmed_name='reviewed'")
    c.db.commit();c.db.close()
    assert read_geometry(db,p) is None
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT confirmed_name FROM faces").fetchone()==("reviewed",)

def test_catalogue_no_faces_is_valid_cache(tmp_path):
    p=tmp_path/"a.jpg";p.touch();db=tmp_path/"people.db";c=Catalogue(db)
    assert c.add_photo(p,[],fingerprint=source_fingerprint(p));c.db.close()
    assert read_geometry(db,p)==[]

def test_production_triage_uses_single_focus_request_preserves_exposure():
    from vision import TRIAGE_SCHEMA,FOCUS_SCHEMA
    from blur_detector import BlurDetector
    from exposure import ExposureMeter
    a=object.__new__(OllamaVisionAnalyzer)
    a.use_detail_crop=True
    a.blur_detector=BlurDetector();a.exposure_meter=ExposureMeter()
    a._encode=lambda im,edge:(im.size,edge)
    calls=[]
    def reply(prompt,views,schema):
        calls.append(schema)
        if schema is TRIAGE_SCHEMA:
            return dict(subject="person",subject_box=[0,0,1000,1000],detail_boxes=[],
                        orientation="upright",subject_sharpness="sharp",exposure="good",
                        framing="fine",verdict="keep",technical_issues=[])
        assert schema is EYE_FOCUS_SCHEMA
        assert "iris boundaries" in prompt
        assert all(v[1]==0 for v in views[1:])
        return dict(context_focus="acceptable",context_reason="subject",patches=[dict(patch=i,detail="eye",focus="soft",reason="eye edges smeared") for i in (1,2)])
    a._generate_json=reply
    result=a.triage(Image.new("RGB",(2000,1500),"gray"),eye_geometry=[row()])
    assert calls==[TRIAGE_SCHEMA,EYE_FOCUS_SCHEMA]
    assert result.subject_sharpness=="soft" and result.verdict=="review"
    assert result.exposure=="good" and result.framing=="fine"
    assert len(result.eye_focus)==2

def test_eye_evidence_cannot_create_delete_verdict():
    from vision import TRIAGE_SCHEMA,FOCUS_SCHEMA
    from blur_detector import BlurDetector
    from exposure import ExposureMeter
    from decision import CullDecider
    a=object.__new__(OllamaVisionAnalyzer)
    a.use_detail_crop=True
    a.blur_detector=BlurDetector();a.exposure_meter=ExposureMeter()
    a._encode=lambda im,edge:im.size
    def reply(prompt,views,schema):
        if schema is TRIAGE_SCHEMA:
            return dict(subject="person",subject_box=[0,0,1000,1000],detail_boxes=[],
                        orientation="upright",subject_sharpness="unusable",exposure="good",
                        framing="fine",verdict="delete",technical_issues=[])
        assert schema is EYE_FOCUS_SCHEMA
        return dict(context_focus="unusable",context_reason="blur",patches=[dict(patch=i,detail="eye",focus="unusable",reason="eye edges smeared") for i in (1,2)])
    a._generate_json=reply
    result=a.triage(Image.new("RGB",(2000,1500),"gray"),eye_geometry=[row()])
    assert result.verdict=="review"
    assert CullDecider().decide(result)[0]=="Review"

def test_profile_uses_native_face_detail_not_skin_only_eye_pair():
    im=Image.new("RGB",(4024,6048),"gray")
    r=[.1101,.2114,.1249,.1079,.1956,.2587,.2119,.2601,.2219,.2804,.1847,.2967,.188,.299,.8766]
    out=eye_patches(im,[r],[0,0,1000,1000])
    assert len(out)==1
    assert out[0][1]["kind"]=="face_detail"
    assert out[0][0].width>145 and out[0][0].height>96
    assert max(out[0][0].size)<=768

def test_missing_eye_does_not_prove_blur():
    ev=[{"face":1}]
    r=resolve_eye_focus(dict(context_focus="sharp",context_reason="hair sharp",
        patches=[dict(patch=1,detail="not_assessable",focus="unusable",reason="no eye")]),ev)
    assert r["subject_sharpness"]=="sharp"
    assert ev[0]["observation"]["focus"]=="uncertain"

def test_one_sharp_eye_is_usable():
    ev=[{"face":1},{"face":1}]
    r=resolve_eye_focus(dict(context_focus="acceptable",context_reason="portrait",
        patches=[dict(patch=1,detail="eye",focus="soft",reason="far eye"),
                 dict(patch=2,detail="eye",focus="sharp",reason="near eye")]),ev)
    assert r["subject_sharpness"]=="acceptable"

def test_profile_other_detail_can_support_focus():
    ev=[{"face":1}]
    r=resolve_eye_focus(dict(context_focus="acceptable",context_reason="profile",
        patches=[dict(patch=1,detail="other_subject_detail",focus="sharp",reason="hair strands")]),ev)
    assert r["subject_sharpness"]=="sharp"

def test_missing_duplicate_observations_do_not_create_blur():
    ev=[{"face":1},{"face":1}]
    p=dict(patch=1,detail="eye",focus="unusable",reason="bad")
    r=resolve_eye_focus(dict(context_focus="acceptable",context_reason="usable subject",patches=[p,p]),ev)
    assert r["subject_sharpness"]=="acceptable"
    assert all(m["observation"]["focus"]=="uncertain" for m in ev)

def test_all_visible_eyes_soft_still_flags_missed_focus():
    ev=[{"face":1},{"face":1}]
    r=resolve_eye_focus(dict(context_focus="acceptable",context_reason="reduced view",
        patches=[dict(patch=i,detail="eye",focus="soft",reason="smeared edges") for i in (1,2)]),ev)
    assert r["subject_sharpness"]=="soft"

def test_usable_group_with_one_softer_face():
    ev=[{"face":1},{"face":2}]
    r=resolve_eye_focus(dict(context_focus="acceptable",context_reason="usable group",
        patches=[dict(patch=1,detail="eye",focus="sharp",reason="resolved"),
                 dict(patch=2,detail="eye",focus="soft",reason="softer")]),ev)
    assert r["subject_sharpness"]=="acceptable"

def test_sharp_near_eye_overrides_soft_reduced_portrait():
    ev=[{"face":1},{"face":1}]
    r=resolve_eye_focus(dict(context_focus="soft",context_reason="far eye soft",
        patches=[dict(patch=1,detail="eye",focus="sharp",reason="near eye"),
                 dict(patch=2,detail="eye",focus="soft",reason="far eye")]),ev)
    assert r["subject_sharpness"]=="acceptable"
