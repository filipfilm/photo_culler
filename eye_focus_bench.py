"""Paired replay on a frozen archive audit. Only the focus pass changes.
Retain existing overview, exposure, recovery, tags and prior Review decisions.
Compare against stored independent judgments without passing them into inference.
"""
import argparse, csv, json, logging, time
from contextlib import closing
from database_output import open_reader
from pathlib import Path
from collections import Counter
from eye_focus import EyeGeometry,eye_views,assess_eye_focus,VERSION
from extractor import RawThumbnailExtractor
from vision import OllamaVisionAnalyzer
from telemetry import HardwareMonitor,span
from models import ImageMetrics
from decision import CullDecider

def main():
    p=argparse.ArgumentParser()
    p.add_argument("audit",type=Path);p.add_argument("db",type=Path)
    p.add_argument("people",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--host",default="http://127.0.0.1:11435")
    p.add_argument("--ids",type=int,nargs="+",help="Optional subset for a targeted regression run")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    e=RawThumbnailExtractor(enrich_exif=False);g=EyeGeometry(a.people)
    sample=json.loads((a.audit/"sample.json").read_text())
    if a.ids: sample=[r for r in sample if r["id"] in a.ids]
    model=OllamaVisionAnalyzer(model="qwen3-vl:30b-a3b-instruct",host=a.host,
                              context_tokens=8192,timeout=300,verify_vision=True)
    monitor=HardwareMonitor(a.output/"hardware.jsonl").start()
    try:
        with closing(open_reader(a.db, "archive")) as db, (a.output/"results.jsonl").open("x") as f:
            for rec in sample:
                n=rec["id"];path=Path(rec["path"]);started=time.monotonic()
                old=json.loads(db.execute("SELECT result FROM jobs WHERE path=? AND active=1",(str(path),)).fetchone()[0])
                m=ImageMetrics(**old["metrics"])
                row=dict(id=n,file=path.name,old_focus=m.subject_sharpness,old_decision=old["decision"],
                         old_seconds=old["processing_ms"]/1000,new_focus=m.subject_sharpness,
                         new_decision=old["decision"],focus_seconds=0,patches=[],status="no eligible eyes")
                try:
                    im=e.extract(path)
                    if im is None:raise ValueError("unreadable image")
                    geometry,source=g.get(im,path);row["geometry_source"]=source;row["detected_faces"]=len(geometry)
                    target=eye_views(model,im,m.subject_box,m.subject,geometry)
                    row["preparation_seconds"]=round(time.monotonic()-started,3)
                    if target is not None:
                        views,prompt,evidence=target
                        row["patches"]=evidence
                        t=time.monotonic()
                        with span("eye_benchmark",path,True):
                            res=assess_eye_focus(model,views,prompt,evidence)
                        row["focus_seconds"]=round(time.monotonic()-t,3)
                        focus=res["subject_sharpness"]
                        if focus not in ("sharp","acceptable","soft","unusable","uncertain"):raise ValueError("invalid focus")
                        if m.exposure in ("badly_under","badly_over") and focus in ("soft","unusable"):
                            focus="uncertain"
                        row.update(status="tested",new_focus=focus,reason=res["reason"])
                        m.subject_sharpness=focus
                        if m.verdict=="keep" and focus in ("soft","unusable","uncertain"):m.verdict="review"
                        # Stored verdict already incorporates old focus; never infer a promotion
                        # or a deletion from a focus-only replay.
                        proposed=CullDecider().decide(m)[0]
                        row["new_decision"]="Review" if old["decision"]=="Review" or proposed!="Keep" else "Keep"
                except Exception as exc:
                    row.update(status="error",error=str(exc))
                row["elapsed_seconds"]=round(time.monotonic()-started,3)
                f.write(json.dumps(row)+"\n");f.flush()
                print("EYE_RESULT",json.dumps({k:v for k,v in row.items() if k not in ("patches","reason")}),flush=True)
        rows=[json.loads(l) for l in (a.output/"results.jsonl").open()]
        ref={int(r["id"]):r for r in csv.DictReader((a.audit/"independent_assessment.csv").open())}
        fields=[]
        for r in rows:
            rr=ref[r["id"]]; fields.append(dict(id=r["id"],file=r["file"],status=r["status"],eye_patches=len(r["patches"]),
                independent_focus=rr["focus"],old_focus=r["old_focus"],new_focus=r["new_focus"],
                independent_decision=rr["decision"],old_decision=r["old_decision"],new_decision=r["new_decision"],
                focus_seconds=r["focus_seconds"],elapsed_seconds=r["elapsed_seconds"],reason=r.get("reason","")))
        with (a.output/"comparison.csv").open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(fields[0]));w.writeheader();w.writerows(fields)
        def coarse(v):
            return "usable" if v in ("sharp","acceptable") else "soft" if v in ("soft","unusable") else "uncertain"
        summary={"version":VERSION,"count":len(rows),"status":dict(Counter(r["status"] for r in rows))}
        for version in ("old","new"):
            summary[version]={k:sum(r[version+"_"+k]==r["independent_"+k] for r in fields) for k in ("decision","focus")}
            summary[version]["coarse_focus"]=sum(coarse(r[version+"_focus"])==coarse(r["independent_focus"]) for r in fields)
            summary[version]["confusion"]={"/".join(k):v for k,v in Counter((r["independent_decision"],r[version+"_decision"]) for r in fields).items()}
        with (a.output/"summary.json").open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print("SUMMARY",json.dumps(summary),flush=True)
    finally:
        monitor.stop()
if __name__=="__main__":main()
