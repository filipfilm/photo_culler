"""Experimental, advisory spatial edge-acuity measurements. No image writes."""
import hashlib
import json
import logging
import sqlite3
import cv2
import numpy as np
from PIL import Image
try:
    from .provenance import source_matches
    from .telemetry import phase
except ImportError:
    from provenance import source_matches
    from telemetry import phase

MEASUREMENT_VERSION = 2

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
    def gradient(smoothed):
        return cv2.magnitude(cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3, scale=.125),
                             cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3, scale=.125))
    smooth = cv2.GaussianBlur(g, (0, 0), .7)
    fine = gradient(smooth)
    broad = gradient(cv2.GaussianBlur(g, (0, 0), 1.8))
    valid=(g>.035)&(g<.965)
    # Exclude flat and near-clipped areas; relative acuity is meaningful only
    # where a visible, spatially supported edge exists.
    support=(broad>=.015)&valid
    acuity=np.divide(fine,broad+1e-6)
    ridge=broad>=.9*cv2.dilate(broad,np.ones((7,7),np.uint8))

    def summary(region, include, n):
        use = support[region] if include is None else support[region] & include
        count = int(np.count_nonzero(use))
        if n<256: return {"status":"too small"}
        result={"supported_edge_pct":round(100*count/n,2)}
        if count<max(100,n*.003):
            result["status"]="insufficient texture or visibility"
            return result
        peaks=use&ridge[region]
        result.update(status="measured",
                      edge_acuity_energy=round(float(np.sqrt(np.sum(fine[region][use]**2)/max(1e-9,np.sum(broad[region][use]**2)))),2))
        if np.count_nonzero(peaks)>=32:
            result["edge_acuity_ridge_median"]=round(float(np.median(acuity[region][peaks])),2)
        return result

    def inside(rect):
        x0, y0, x1, y1 = rect
        return summary(np.s_[y0:y1, x0:x1], None, (y1-y0)*(x1-x0))

    x0, y0, x1, y1 = subject
    outside = np.ones((h, w), bool)
    outside[y0:y1, x0:x1] = False
    result = {"scale_long_edge": max(w, h), "subject": inside(subject),
              "outside_subject": summary(np.s_[:, :], outside, h*w - (y1-y0)*(x1-x0)), "details": []}
    for i, box in enumerate(list(detail_boxes)[:detail_limit]):
        rect = _rect(box, w, h)
        if rect is not None:
            result["details"].append({"region": i+1, **inside(rect)})
    # Noise diagnostic, not noise classification: robust residual in low-gradient
    # areas. Can include real fine texture/film grain.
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

def choose_burst_focus(candidates, baseline, extract=None, *, cache=None):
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
    require_fingerprint = extract is None or cache is not None
    if extract is None:
        try: from .extractor import RawThumbnailExtractor
        except ImportError: from extractor import RawThumbnailExtractor
        extract=RawThumbnailExtractor(enrich_exif=False).extract
    measurements = []
    fresh = []
    dimensions = None
    membership = hashlib.sha256(json.dumps([
        MEASUREMENT_VERSION, box,
        [(str(r.filepath.absolute()), r.source_fingerprint) for r in candidates],
    ], separators=(",", ":")).encode()).hexdigest()

    def current(row):
        return not require_fingerprint and row.source_fingerprint is None or source_matches(
            row.filepath, row.source_fingerprint
        )

    for row in candidates:
        try:
            if not current(row):
                return baseline
            try:
                saved = cache.load_burst_measurement(row.filepath, membership) if cache else None
            except (OSError, ValueError, sqlite3.Error) as exc:
                logging.getLogger(__name__).warning("Could not read burst measurement cache: %s", exc)
                saved = None
            if saved is not None:
                size, stats = saved
            else:
                with phase("burst_measure"):
                    image = extract(row.filepath)
                    if image is None:
                        return baseline
                    size, stats = image.size, measure(image, box)
                    del image
                fresh.append((row.filepath, membership, (size, stats)))
            if dimensions is None:
                dimensions = size
            if size != dimensions:
                return baseline
            subject = stats.get("subject", {})
            if (subject.get("status") != "measured"
                    or subject.get("supported_edge_pct", 0) < MIN_EDGE_COVERAGE
                    or "edge_acuity_ridge_median" not in subject):
                return baseline
            measurements.append((row, stats))
        except (OSError, ValueError, TypeError):
            return baseline
    if not all(current(row) for row in candidates):
        return baseline
    if cache and fresh:
        try:
            cache.save_burst_measurements(fresh)
        except (OSError, ValueError, sqlite3.Error) as exc:
            logging.getLogger(__name__).warning("Could not cache burst measurements: %s", exc)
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
