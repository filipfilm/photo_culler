from provenance import source_fingerprint
from pathlib import Path
from PIL import Image,ImageFilter
import numpy as np
from focus_audit import VERSION, audit_image,enrich_store,FLAGS
from models import ImageMetrics,CullResult
from archive_store import ArchiveStore
from raw_recovery import subject_stats

def test_advisory_focus_evidence():
    im=Image.fromarray(np.tile(np.repeat([40,210]*32,8),(512,1)).astype(np.uint8))
    # One similarly sized face outside the subject box is a review hint.
    r=audit_image(im,[0,0,500,1000],[[100,200,300,500],[700,200,900,500]])
    assert FLAGS[2] in r["flags"]
    assert r["face_boxes_in_subject"]==[[100,200,300,500]]
    flat=audit_image(Image.new("L",(512,512),128),[0,0,500,1000])
    assert not flat["flags"]
    assert flat["subject"]["status"]=="insufficient texture or visibility"

def test_backfill_is_idempotent_and_preserves_verdict(tmp_path):
    p=tmp_path/"a.png";Image.new("RGB",(256,256),"gray").save(p)
    db=ArchiveStore(tmp_path/"archive.sqlite3",{"test":True});db.register([p])
    m=ImageMetrics(.9,.9,.9,.9);m.subject_box=[0,0,1000,1000]
    db.put(CullResult(p,"Keep",.8,m,source_fingerprint=source_fingerprint(p)))
    assert enrich_store(db,None)==1
    assert enrich_store(db,None)==0
    r=list(db.export_results(grouping=False))[0]
    assert r.decision=="Keep" and r.metrics.focus_audit["version"]==VERSION
    db.close()

def test_raw_channel_clipping_diagnostic():
    r=subject_stats(Image.new("RGB",(100,100),(255,80,40)),None)
    assert r["any_channel_clipped"]==1 and r["all_channels_clipped"]==0 and r["blown"]==0
