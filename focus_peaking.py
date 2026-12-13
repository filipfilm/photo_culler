"""Experimental, advisory spatial edge-acuity measurements. No image writes."""
import json
import cv2
import numpy as np
from PIL import Image

def _rect(box,w,h):
    if not isinstance(box,(list,tuple)) or len(box)!=4: return None
    if not all(isinstance(v,(int,float)) and 0<=v<=1000 for v in box): return None
    x0,y0,x1,y1=[int(v*d/1000) for v,d in zip(box,(w,h,w,h))]
    return (x0,y0,x1,y1) if min(x1-x0,y1-y0)>=16 else None

def measure(image,subject_box,detail_boxes=(),detail_limit=3):
    # Same spatial scale for foreground and background. No full-res float maps.
    gray=image.convert("L")
    gray.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    g=np.asarray(gray,dtype=np.float32)/255
    h,w=g.shape
    subject=_rect(subject_box,w,h)
    if subject is None or min(w,h)<32: return {}
    # Pre-smoothing reduces one-pixel noise; comparing gradients across scales
    # helps distinguish narrow edges from broad tonal transitions.
    def gradient(sigma):
        v=cv2.GaussianBlur(g,(0,0),sigma)
        return cv2.magnitude(cv2.Sobel(v,cv2.CV_32F,1,0,ksize=3,scale=.125),
                             cv2.Sobel(v,cv2.CV_32F,0,1,ksize=3,scale=.125))
    fine=gradient(.7); broad=gradient(1.8)
    valid=(g>.035)&(g<.965)
    # Exclude flat and near-clipped areas; relative acuity is meaningful only
    # where a visible, spatially supported edge exists.
    support=(broad>=.015)&valid
    acuity=np.divide(fine,broad+1e-6)
    ridge=broad>=.9*cv2.dilate(broad,np.ones((7,7),np.uint8))
    def summary(mask):
        n=int(np.count_nonzero(mask))
        use=mask&support
        count=int(np.count_nonzero(use))
        if n<256: return {"status":"too small"}
        result={"supported_edge_pct":round(100*count/n,2)}
        if count<max(100,n*.003):
            result["status"]="insufficient texture or visibility"
            return result
        peaks=use&ridge
        result.update(status="measured",
                      edge_acuity_energy=round(float(np.sqrt(np.sum(fine[use]**2)/max(1e-9,np.sum(broad[use]**2)))),2))
        if np.count_nonzero(peaks)>=32:
            result["edge_acuity_ridge_median"]=round(float(np.median(acuity[peaks])),2)
        return result
    def mask_for(rect):
        mask=np.zeros((h,w),bool)
        x0,y0,x1,y1=rect;mask[y0:y1,x0:x1]=True
        return mask
    mask=mask_for(subject)
    result={"scale_long_edge":max(w,h),"subject":summary(mask),"outside_subject":summary(~mask)}
    result["details"]=[]
    for i,box in enumerate(list(detail_boxes)[:detail_limit]):
        rect=_rect(box,w,h)
        if rect is not None:
            result["details"].append({"region":i+1,**summary(mask_for(rect))})
    # Noise diagnostic, not noise classification: robust residual in low-gradient
    # areas. Can include real fine texture/film grain.
    smooth=cv2.GaussianBlur(g,(0,0),.7)
    flat=(broad<.004)&valid
    if np.count_nonzero(flat)>100:
        result["flat_area_residual_255"]=round(float(np.median(np.abs(g[flat]-smooth[flat])))*255,2)
    return result

def prompt_evidence(stats):
    if not stats:return ""
    return ("\nExperimental spatial edge evidence (same image scale, not a focus verdict): "
            +json.dumps(stats,separators=(",",":"))+
            ". Higher edge_acuity means a steeper supported edge at this scale. Compare only similar visible textures; "
            "different subjects, fabric, grain, sharpening and noise can change these ratios. "
            "Outside-subject includes anything outside the box, not necessarily background. "
            "Do not infer blur from low edge coverage, dark areas or smooth skin. "
            "Do not claim exact eye focus from a general face/detail box. "
            "Use the normal crops first; treat the numbers as weak corroboration and explain any meaningful disagreement.")

# These are deliberately conservative experimental thresholds, not a calibrated
# optical-focus classifier. Only compare like-for-like burst frames.
MIN_EDGE_COVERAGE=2.0
MIN_ACUITY_GAIN=.10
BEST_FOCUS_KEYWORD="Best Focus In Burst"

def common_box(boxes):
    """Use exactly the same region across similar framings; abstain if they differ."""
    if not boxes or any(_rect(b,1000,1000) is None for b in boxes):
        return None
    b=[max(x[0] for x in boxes),max(x[1] for x in boxes),
       min(x[2] for x in boxes),min(x[3] for x in boxes)]
    area=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    if not area or any(area<.70*(x[2]-x[0])*(x[3]-x[1]) for x in boxes):
        return None
    return b

def capture_compatible(a,b):
    # Avoid comparing different zooms, exposure/noise conditions or cameras.
    if a.get("camera")!=b.get("camera") or a.get("lens")!=b.get("lens"):
        return False
    for k,tol in (("focal_mm",.03),("aperture",.08),("iso",.15),("shutter_s",.15)):
        x,y=a.get(k),b.get(k)
        if x is None and y is None: continue
        if not isinstance(x,(int,float)) or not isinstance(y,(int,float)) or min(x,y)<=0:
            return False
        if abs(x-y)/max(x,y)>tol:return False
    return True

def choose_burst_focus(candidates,baseline,extract=None):
    """Return a better-supported focus choice, or the existing winner.

    Caller has already restricted candidates to near-identical frames with equal
    categorical verdict, focus, exposure and framing. Re-read only these photos
    and only one at a time; no images or dense maps retained or persisted.
    """
    if len(candidates)<2:return baseline
    box=common_box([r.metrics.subject_box for r in candidates])
    if box is None:return baseline
    if not all(capture_compatible(baseline.metrics.capture_settings,r.metrics.capture_settings)
               for r in candidates):return baseline
    if extract is None:
        try: from .extractor import RawThumbnailExtractor
        except ImportError: from extractor import RawThumbnailExtractor
        extract=RawThumbnailExtractor(enrich_exif=False).extract
    measurements=[]
    dimensions=None
    for r in candidates:
        try:
            im=extract(r.filepath)
            if im is None:return baseline
            if dimensions is None:dimensions=im.size
            if im.size!=dimensions:return baseline
            stats=measure(im,box)
            del im
            subject=stats.get("subject",{})
            if (subject.get("status")!="measured" or
                subject.get("supported_edge_pct",0)<MIN_EDGE_COVERAGE or
                "edge_acuity_ridge_median" not in subject):
                return baseline
            measurements.append((r,stats))
        except Exception:
            return baseline
    # Compare only when support and flat-area residual are broadly comparable.
    cover=[s["subject"]["supported_edge_pct"] for _,s in measurements]
    if min(cover)<.60*max(cover):return baseline
    noise=[s.get("flat_area_residual_255") for _,s in measurements]
    if all(n is not None for n in noise) and max(noise)-min(noise)>.75:return baseline
    for r,stats in measurements:
        r.metrics.burst_peaking={"common_box":box,**stats,"selected":False}
    ordered=sorted(measurements,key=lambda pair:pair[1]["subject"]["edge_acuity_energy"],reverse=True)
    winner,stats=ordered[0]
    runner=ordered[1][1]["subject"]
    best=stats["subject"]
    if (best["edge_acuity_energy"]>=runner["edge_acuity_energy"]*(1+MIN_ACUITY_GAIN)
        and best["edge_acuity_ridge_median"]>=max(s["subject"]["edge_acuity_ridge_median"] for r,s in measurements if r is not winner)):
        winner.metrics.burst_peaking["selected"]=True
        return winner
    return baseline
