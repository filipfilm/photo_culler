"""Non-destructive trial RAW development. Never writes a developed image."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
try:
    from .extractor import RAW_EXTENSIONS
except ImportError:
    from extractor import RAW_EXTENSIONS

RECOVERY_KEYWORD="Recoverable Underexposure"

def should_try(path,metrics,image):
    if Path(path).suffix.lower() not in RAW_EXTENSIONS: return False
    if metrics.exposure=="badly_under": return True
    if metrics.exposure!="slightly_off": return False
    issues=" ".join(metrics.technical_issues).lower()
    return any(s in issues for s in ("dark","underexpos","low light","shadow"))

def render(path,ev=2):
    import rawpy
    # LibRaw applies exposure adjustment in the linear domain before output gamma.
    with rawpy.imread(str(path)) as raw:
        rgb=raw.postprocess(use_camera_wb=True,half_size=True,no_auto_bright=True,
            exp_shift=2.0**ev,exp_preserve_highlights=.5,output_bps=8)
    return Image.fromarray(rgb)

def subject_stats(image,box):
    im=image.convert("RGB")
    if isinstance(box,list) and len(box)==4 and all(isinstance(v,int) and 0<=v<=1000 for v in box):
        w,h=im.size
        x0,y0,x1,y1=[int(v*d/1000) for v,d in zip(box,(w,h,w,h))]
        if x1>x0 and y1>y0: im=im.crop((x0,y0,x1,y1))
    luminance=im.convert("L")
    luminance.thumbnail((768,768))
    im.thumbnail((768,768))
    a=np.asarray(luminance,dtype=np.float32)/255
    rgb=np.asarray(im)
    return dict(median=float(np.median(a)),blown=float(np.mean(a>=250/255)),crushed=float(np.mean(a<=5/255)),
                any_channel_clipped=float(np.mean(np.any(rgb>=250,axis=2))),
                all_channels_clipped=float(np.mean(np.all(rgb>=250,axis=2))))

def useful_lift(before,after):
    return (after["median"]>=.16 and after["median"]-before["median"]>=.045
            and after["blown"]<=max(.12,before["blown"]+.04)
            and after["crushed"]<=before["crushed"]+.02)

def evaluate(path,image,metrics,analyzer):
    if not should_try(path,metrics,image): return
    try:
        # Keep the original framing and verify that the development has the same orientation.
        before=subject_stats(image,metrics.subject_box)
        for ev in (2,3):
            recovered=render(path,ev)
            if abs(recovered.width/recovered.height-image.width/image.height)>.02:
                return
            after=subject_stats(recovered,metrics.subject_box)
            metrics.raw_recovery={"trial_ev":ev,"original":before,"developed":after,"recoverable":False}
            if useful_lift(before,after):
                break
        else:
            return
        verdict=analyzer.assess_recovery(image,recovered)
        metrics.raw_recovery.update(reason=verdict.get("reason",""),
            recoverable=verdict.get("recoverable") is True)
        if metrics.raw_recovery["recoverable"]:
            metrics.technical_issues.append(RECOVERY_KEYWORD)
    except Exception as e:
        # Optional evidence should not fail the original analysis.
        metrics.raw_recovery={"recoverable":False,"error":str(e)[:160]}
