"""Paired regression evaluation against a saved visual-only CSV.
Reuses versioned results, analyzes missing selected frames, never writes originals.
"""
import argparse,csv,json,statistics
from pathlib import Path
from collections import Counter
from batch import BatchCuller,ANALYSIS_VERSION
from config import Config

FIELDS=("decision","subject_sharpness","exposure","framing","focus_reason","description","keywords","issues","processing_ms")
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--files",nargs="+",required=True)
    args=parser.parse_args()
    old={r["filename"]:r for r in csv.DictReader(args.baseline.open())}
    cfg=Config.load()
    c=BatchCuller(cache_dir=cfg.resolved_cache_dir(),mode="accurate",max_workers=1,ollama_model=cfg.model_name,ollama_host=cfg.host,timeout=cfg.timeout_seconds,context_tokens=cfg.context_tokens,verify_vision=False)
    paired=[]
    for name in args.files:
        a=old[name];p=Path(a["filepath"])
        b=c._load_cached_result(p)
        cached=b is not None
        if b is None: b=c.process_image(p)
        m=b.metrics
        new=dict(decision=b.decision,subject_sharpness=m.subject_sharpness,exposure=m.exposure,framing=m.framing,focus_reason=m.focus_reason,description=m.description,keywords=", ".join(m.keywords or []),issues="; ".join(b.issues),processing_ms=round(b.processing_ms))
        row=dict(filename=name,filepath=str(p),analysis_version=ANALYSIS_VERSION,cached=cached,**{f"old_{k}":a.get(k,"") for k in FIELDS},**{f"new_{k}":new[k] for k in FIELDS},capture_settings=json.dumps(m.capture_settings),optical_context=json.dumps(m.optical_context))
        paired.append(row)
        with args.output.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerows(paired)
        print(json.dumps({k:v for k,v in row.items() if k not in ("filepath","old_description","new_description","old_keywords","new_keywords")}),flush=True)
    print("SUMMARY",len(paired),dict(Counter((r["old_decision"],r["new_decision"]) for r in paired)),flush=True)
if __name__=="__main__":main()
