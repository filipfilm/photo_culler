"""Paired regression evaluation against a saved visual-only CSV.
Reuses versioned results, analyzes missing selected frames, never writes originals.
"""
import argparse,csv,json,statistics
from pathlib import Path
from collections import Counter
from batch import BatchCuller,ANALYSIS_VERSION
from config import Config
from safe_output import atomic_output, output_state, reject_alias

FIELDS=("decision","subject_sharpness","exposure","framing","focus_reason","description","keywords","issues","processing_ms")
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--files",nargs="+",required=True)
    args=parser.parse_args()
    with args.baseline.open(newline="", encoding="utf-8") as handle:
        old = {}
        for row in csv.DictReader(handle):
            old.setdefault(row["filename"], []).append(row)
    expected = output_state(args.output, ".csv")
    reject_alias(args.output, args.baseline)
    selected = []
    for name in args.files:
        rows = old.get(name, [])
        if len(rows) != 1:
            parser.error(f"Expected one baseline row for {name}; found {len(rows)}")
        row = rows[0]
        path = Path(row["filepath"])
        reject_alias(args.output, path)
        selected.append((name, row, path))
    cfg=Config.load()
    c=BatchCuller(cache_dir=cfg.resolved_cache_dir(),mode="accurate",max_workers=1,ollama_model=cfg.model_name,ollama_host=cfg.host,timeout=cfg.timeout_seconds,context_tokens=cfg.context_tokens,verify_vision=False)
    paired=[]
    for name, a, p in selected:
        b=c._load_cached_result(p)
        cached=b is not None
        if b is None: b=c.process_image(p)
        m=b.metrics
        new=dict(decision=b.decision,subject_sharpness=m.subject_sharpness,exposure=m.exposure,framing=m.framing,focus_reason=m.focus_reason,description=m.description,keywords=", ".join(m.keywords or []),issues="; ".join(b.issues),processing_ms=round(b.processing_ms))
        row=dict(filename=name,filepath=str(p),analysis_version=ANALYSIS_VERSION,cached=cached,**{f"old_{k}":a.get(k,"") for k in FIELDS},**{f"new_{k}":new[k] for k in FIELDS},capture_settings=json.dumps(m.capture_settings),optical_context=json.dumps(m.optical_context))
        paired.append(row)
        print(json.dumps({k:v for k,v in row.items() if k not in ("filepath","old_description","new_description","old_keywords","new_keywords")}),flush=True)
    with atomic_output(args.output, ".csv", expected=expected, recover=True) as handle:
        writer = csv.DictWriter(handle, fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)
    print("SUMMARY",len(paired),dict(Counter((r["old_decision"],r["new_decision"]) for r in paired)),flush=True)
if __name__=="__main__":main()
