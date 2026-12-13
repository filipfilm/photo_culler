"""Small controlled local vision benchmark, with no writes to the photo catalogue."""
import argparse, json, time, logging, statistics, os
from pathlib import Path
from vision import OllamaVisionAnalyzer, ollama_request
from extractor import RAW_EXTENSIONS, RawThumbnailExtractor
from blur_detector import BlurDetector
from exposure import ExposureMeter
from decision import CullDecider

class BenchVision(OllamaVisionAnalyzer):
    def __init__(self,model,backend):
        self.backend=backend
        self.model=model
        self.host="http://127.0.0.1:11434" if backend=="ollama" else "http://127.0.0.1:1234"
        self.timeout=180
        self.context_tokens=8192
        self.use_detail_crop=True
        self.logger=logging.getLogger(__name__)
        self.blur_detector=BlurDetector()
        self.exposure_meter=ExposureMeter()
        self.timings=[]
        self.verify_can_see()
        self.timings=[]
    def _generate(self,prompt,images,schema=None,timeout=None):
        t=time.perf_counter()
        if self.backend=="ollama":
            payload=dict(model=self.model,prompt=prompt,images=images,stream=False,keep_alive="30m",
                         options=dict(temperature=0,num_ctx=8192,num_predict=1024))
            if self.model.startswith("gemma4"):payload["think"]=False
            if schema:payload["format"]=schema
            d=ollama_request(self.host,"/api/generate",payload=payload,timeout=timeout or self.timeout)
            answer=d.get("response","").strip()
            timing=dict(seconds=time.perf_counter()-t,prompt_tokens=d.get("prompt_eval_count"),output_tokens=d.get("eval_count"),
                prompt_seconds=d.get("prompt_eval_duration",0)/1e9,decode_seconds=d.get("eval_duration",0)/1e9,load_seconds=d.get("load_duration",0)/1e9)
        else:
            content=[dict(type="text",text=prompt)]+[dict(type="image_url",image_url=dict(url="data:image/jpeg;base64,"+im)) for im in images]
            payload=dict(model=self.model,messages=[dict(role="user",content=content)],temperature=0,max_tokens=1024,stream=False)
            if os.environ.get("BENCH_NO_THINK")=="1":
                payload["reasoning_effort"]="none"
                payload["chat_template_kwargs"]={"enable_thinking":False}
            if schema:payload["response_format"]=dict(type="json_schema",json_schema=dict(name="photo_result",strict=True,schema=schema))
            d=ollama_request(self.host,"/v1/chat/completions",payload=payload,timeout=timeout or self.timeout)
            answer=d["choices"][0]["message"].get("content","").strip()
            timing=dict(seconds=time.perf_counter()-t,prompt_tokens=d.get("usage",{}).get("prompt_tokens"),
                        output_tokens=d.get("usage",{}).get("completion_tokens"),finish_reason=d["choices"][0].get("finish_reason"),reasoning_tokens=d.get("usage",{}).get("completion_tokens_details",{}).get("reasoning_tokens"),reasoning_chars=len(d["choices"][0]["message"].get("reasoning_content") or ""))
        self.timings.append(timing)
        return answer

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend",choices=["ollama","lmstudio"])
    p.add_argument("model");p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    p.add_argument("files",nargs="+");a=p.parse_args()
    model=BenchVision(a.model,a.backend)
    print("CANARY PASS",a.model,flush=True)
    ext=RawThumbnailExtractor();decider=CullDecider()
    with a.output.open("x",encoding="utf-8") as f:
        for name in a.files:
            t=time.perf_counter()
            model.timings=[]
            try:
                im,info=ext.extract_with_info(a.folder/name)
                m=model.analyze(im,capture_settings=info.get("capture_settings"))
                m.raw_saturated_fraction=info.get("raw_saturated_fraction")
                m.is_raw = Path(name).suffix.lower() in RAW_EXTENSIONS
                verdict,confidence,issues=decider.decide(m)
                r=dict(file=name,model=a.model,backend=a.backend,seconds=time.perf_counter()-t,
                    focus=m.subject_sharpness,exposure=m.exposure,framing=m.framing,
                    subject=m.subject,subject_box=m.subject_box,focus_reason=m.focus_reason,
                    description=m.description,keywords=m.keywords,verdict=verdict,
                    issues=issues,requests=model.timings)
            except Exception as e:
                r=dict(file=name,model=a.model,error=str(e),seconds=time.perf_counter()-t,requests=model.timings)
            f.write(json.dumps(r,ensure_ascii=False)+"\n");f.flush()
            print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
