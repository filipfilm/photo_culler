"""Small cache experiment using identical production prompts and decoding."""
import argparse,json,logging,time
from pathlib import Path
from batch import BatchCuller
from config import Config

p=argparse.ArgumentParser()
p.add_argument("host");p.add_argument("label");p.add_argument("output",type=Path)
p.add_argument("files",nargs="+");a=p.parse_args()
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
cfg=Config.load()
c=BatchCuller(cache_dir=None,mode="accurate",max_workers=1,ollama_model="qwen3-vl:30b-a3b-instruct",
              ollama_host=a.host,timeout=cfg.timeout_seconds,context_tokens=8192,verify_vision=False,
              retain_session_results=False,write_cache=False)
with a.output.open("x") as f:
    for name in a.files:
        r=c.process_image(Path.home()/"Pictures/Nikon/Vancouver_2025"/name)
        row=dict(label=a.label,file=name,seconds=r.processing_ms/1000,decision=r.decision,
                 focus=r.metrics.subject_sharpness,exposure=r.metrics.exposure,framing=r.metrics.framing,
                 subject_box=r.metrics.subject_box,description=r.metrics.description,focus_reason=r.metrics.focus_reason)
        f.write(json.dumps(row)+"\n");f.flush()
        print("BENCH_RESULT",json.dumps(row),flush=True)
