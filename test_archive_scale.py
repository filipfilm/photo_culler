from pathlib import Path
from datetime import datetime
import csv
import threading
import pytest
from PIL import Image
from provenance import source_fingerprint
from archive_store import ArchiveStore,check_space,DiskLimit
from archive_run import staggered_results
from batch import BatchCuller
from models import ImageMetrics,CullResult
from cli import write_csv
from report import generate_report

def result(path,decision="Keep"):
    return CullResult(path,decision,.8,ImageMetrics(.9,.9,.7,.87,description="test photo"),
        capture_time=datetime(2026,1,1),capture_time_source="capture",phash="1234567890abcdef",
        source_fingerprint=source_fingerprint(path) if path.exists() else None)

def test_archive_resume_and_streaming(tmp_path):
    p=tmp_path/"a.jpg";q=tmp_path/"b.jpg"
    p.touch();q.touch()
    db=tmp_path/"archive.sqlite3";identity={"version":7}
    s=ArchiveStore(db,identity);s.register(iter([p,q]))
    s.put(result(p));s.close()
    s=ArchiveStore(db,identity);s.register(iter([p,q]))
    assert list(s.pending())==[q]
    s.put(result(q))
    assert s.counts()=={"Keep":2}
    rows=list(s.export_results())
    assert len(rows)==2 and sum(r.decision=="Review" for r in rows)==1
    assert s.counts()=={"Keep":2} # export never modifies raw verdicts
    out=tmp_path/"quality.csv";write_csv(out,s.export_results())
    assert len(list(csv.DictReader(out.open())))==2
    p.write_bytes(b"changed")
    s.register(iter([p,q]))
    assert list(s.pending())==[p]
    s.put(result(p,"Failed"))
    assert list(s.pending())==[p]
    s.close()
    with pytest.raises(ValueError): ArchiveStore(db,{"version":8})

def test_disk_guard(tmp_path):
    check_space([tmp_path],1)
    with pytest.raises(DiskLimit):check_space([tmp_path],10**30)

def test_bounded_report_without_thumbnails(tmp_path):
    path=tmp_path/"report.csv"
    write_csv(path,(result(tmp_path/f"{i}.jpg") for i in range(5)))
    report=generate_report(path,thumbnails=False,limit=2)
    assert "Limited preview" in report.read_text()
    assert "<img src=" not in report.read_text()
    assert not (tmp_path/"report_thumbs").exists()

def test_prefetch_overlaps_without_parallel_inference():
    next_ready=threading.Event()
    calls=[]
    main_thread=threading.get_ident()
    class Fake:
        def prepare_image(self,p):
            assert threading.get_ident()!=main_thread
            calls.append(("prepare",p))
            if p==2: next_ready.set()
            return p
        def analyze_prepared(self,p,prepared):
            assert threading.get_ident()==main_thread and p==prepared
            if p==1:
                assert next_ready.wait(2)
                assert ("prepare",3) not in calls
            calls.append(("infer",p))
            return p
    assert list(staggered_results(Fake(),iter([1,2,3])))==[(1,1),(2,2),(3,3)]
    assert [p for kind,p in calls if kind=="infer"]==[1,2,3]

def test_real_preparation_without_cache_or_retained_results(tmp_path):
    p=tmp_path/"photo.jpg";Image.new("RGB",(150,100),"gray").save(p)
    c=BatchCuller(cache_dir=tmp_path/"cache",mode="fast",retain_session_results=False,write_cache=False)
    r=list(staggered_results(c,[p]))[0][1]
    assert r.decision!="Failed"
    assert not c._session_results and not list((tmp_path/"cache").glob("*.json"))

def test_overview_reused_without_changing_model_inputs():
    from vision import OllamaVisionAnalyzer,TRIAGE_SCHEMA,FOCUS_SCHEMA,TAG_SCHEMA,OVERVIEW_EDGE
    from blur_detector import BlurDetector
    from exposure import ExposureMeter
    a=object.__new__(OllamaVisionAnalyzer)
    a.use_detail_crop=True
    a.blur_detector=BlurDetector();a.exposure_meter=ExposureMeter()
    calls=[]; encodes=[]
    encode=a._encode
    def counted(im,edge):
        encodes.append(edge)
        return encode(im,edge)
    a._encode=counted
    def reply(prompt,views,schema):
        calls.append((schema,views))
        if schema is TRIAGE_SCHEMA:
            return dict(subject="scene",subject_box=[0,0,1000,1000],detail_boxes=[],orientation="upright",subject_sharpness="sharp",exposure="good",framing="fine",verdict="keep")
        if schema is FOCUS_SCHEMA:
            return dict(subject_sharpness="sharp",reason="detail")
        assert schema is TAG_SCHEMA
        return dict(description="Scene",keywords=["scene"])
    a._generate_json=reply
    im=Image.new("RGB",(800,600),"gray")
    prepared=a.prepare_visual(im)
    a.analyze(im,prepared_visual=prepared)
    assert encodes.count(OVERVIEW_EDGE)==1
    assert calls[0][1][0]==calls[-1][1][0]==prepared[0]
