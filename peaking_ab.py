"""Focus-only paired experiment; no production cache or metadata writes."""
import argparse,csv,json,time,statistics
from pathlib import Path
from config import Config
from extractor import RawThumbnailExtractor
from vision import OllamaVisionAnalyzer,TRIAGE_SCHEMA,TRIAGE_PROMPT,VIEWS_SINGLE,OVERVIEW_EDGE,FOCUS_SCHEMA
from capture_settings import capture_context
from focus_peaking import measure,prompt_evidence

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    p.add_argument("files",nargs="+");a=p.parse_args()
    cfg=Config.load()
    model=OllamaVisionAnalyzer(model=cfg.model_name,host=cfg.host,timeout=cfg.timeout_seconds,
                              context_tokens=cfg.context_tokens,verify_vision=False)
    ext=RawThumbnailExtractor()
    with a.output.open("x",encoding="utf-8") as f:
        for i,name in enumerate(a.files):
            im,info=ext.extract_with_info(a.folder/name)
            context=capture_context(info.get("capture_settings"))
            overview=model._encode(im,OVERVIEW_EDGE)
            triage=model._generate_json(TRIAGE_PROMPT.format(views=VIEWS_SINGLE)+context,[overview],TRIAGE_SCHEMA)
            box,details,views,prompt=model.focus_inputs(im,triage)
            if not views:
                print(name,"no valid crops",flush=True);continue
            t=time.perf_counter();stats=measure(im,box,details);measure_s=time.perf_counter()-t
            record=dict(file=name,subject=triage.get("subject"),subject_box=box,detail_boxes=details,
                        exposure=triage.get("exposure"),peaking=stats,measure_s=measure_s)
            # Alternate order to reduce systematic warm-cache bias.
            for variant in (("A","B") if i%2==0 else ("B","A")):
                t=time.perf_counter()
                response=model._generate_json(prompt+context+(prompt_evidence(stats) if variant=="B" else ""),views,FOCUS_SCHEMA)
                record[variant]=response;record[variant+"_seconds"]=time.perf_counter()-t
            f.write(json.dumps(record,ensure_ascii=False)+"\n");f.flush()
            print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
