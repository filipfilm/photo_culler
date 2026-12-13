"""Read-only photographic EXIF context; unknown values are never guessed."""
import json
import math
import shutil
import subprocess
from pathlib import Path
try:
    from .optics import optics_context
except ImportError:
    from optics import optics_context

NUMERIC = {
    "aperture": (33437, "FNumber", 0.1, 128),
    "shutter_s": (33434, "ExposureTime", 0.0000001, 100000),
    "iso": (34855, "ISO", 1, 10000000),
    "focal_mm": (37386, "FocalLength", 0.1, 10000),
    "focal_35mm": (41989, "FocalLengthIn35mmFormat", 1, 10000),
    "focus_distance_m": (37382, "SubjectDistance", 0.001, 100000),
    "exposure_bias_ev": (37380, "ExposureCompensation", -30, 30),
    "flash": (37385, "Flash", 0, 65535),
}
STRINGS = {"camera": (272, "Model"), "lens": (42036, "LensModel")}

def number(value, lo, hi):
    try:
        if isinstance(value, (tuple,list)):
            if len(value)!=1: return None
            value=value[0]
        if isinstance(value,bool): return None
        v=float(value)
        return round(v,9) if math.isfinite(v) and lo<=v<=hi else None
    except (ValueError,TypeError,OverflowError,ZeroDivisionError):
        return None

def normalize(data, external=False):
    result={}
    for key,(tag,name,lo,hi) in NUMERIC.items():
        v=number(data.get(name if external else tag),lo,hi)
        if v is not None: result[key]=v
    if external and "focus_distance_m" not in result:
        v=number(data.get("FocusDistance"),.001,100000)
        if v is not None: result["focus_distance_m"]=v
    for key,(tag,name) in STRINGS.items():
        v=data.get(name if external else tag)
        if isinstance(v,str) and v.strip(): result[key]=" ".join(v.strip(chr(0)).split())[:120]
    # Scanner metadata is about digitization, not the original exposure.
    model = result.get("camera", "").casefold()
    if any(t in model for t in ("scanner", "coolscan", "scanjet", "perfection", "flatbed", "plustek", "opt icfilm", "opticfilm", "scan dual", "scan elite", "dimage scan", "filmscan", "canoscan")):
        return {}
    return result

def from_image(image):
    try:
        exif=image.getexif()
        fields=dict(exif)
        try: fields.update(exif.get_ifd(34665))
        except Exception: pass
        return normalize(fields)
    except Exception:
        return {}

def from_file(path):
    # ExifTool is optional. Read a strict allowlist; never read GPS or personal tags.
    tool=shutil.which("exiftool")
    if not tool:
        for p in ("/opt/homebrew/bin/exiftool","/usr/local/bin/exiftool"):
            if Path(p).is_file(): tool=p; break
    if not tool: return {}
    args=[tool,"-j","-n",*["-"+v[1] for v in NUMERIC.values()],
          *["-"+v[1] for v in STRINGS.values()],"-FocusDistance",str(Path(path).resolve())]
    try:
        proc=subprocess.run(args,capture_output=True,text=True,timeout=8,check=True)
        return normalize(json.loads(proc.stdout)[0],external=True)
    except (OSError,ValueError,IndexError,TypeError,subprocess.SubprocessError):
        return {}

def capture_context(settings):
    # Numeric facts only. No untrusted free-text EXIF enters model prompts.
    unknown = "\n\nOriginal capture settings unavailable. Judge visible evidence alone; do not guess aperture, ISO, shutter speed or focal length. Film grain, scan artifacts and low contrast are not proof of optical defocus."
    if not settings: return unknown
    facts=[]
    for key, label, unit in [
        ("aperture","Aperture",""),("shutter_s","Exposure time"," seconds"),
        ("iso","ISO",""),("focal_mm","Focal length"," mm"),
        ("focal_35mm","35mm-equivalent focal length"," mm"),
        ("focus_distance_m","Reported approximate focus distance"," m"),
        ("exposure_bias_ev","Exposure compensation"," EV")]:
        if key in settings:
            _,_,lo,hi=NUMERIC[key]
            v=number(settings[key],lo,hi)
            if v is not None:
                value = f"{v:+g}" if key == "exposure_bias_ev" else f"{v:g}"
                facts.append(f"{label}: {value}{unit}")
    flash=number(settings.get("flash"),0,65535)
    if flash is not None: facts.append("Flash fired: "+("yes" if int(flash)&1 else "no"))
    if not facts: return unknown
    return ("\n\nCamera-recorded EXIF (context only): "+"; ".join(facts)+". "+
            optics_context(settings)+" "+
            "Use shutter speed to contextualize possible subject motion or shake; ISO to contextualize noise; "
            "positive exposure compensation requests a brighter metered exposure, and negative compensation a darker one. This can explain intentional high-key or low-key rendering or correction of meter bias, but it does not prove intent or actual exposure quality. Do not equate positive EV with overexposure or negative EV with underexposure. Judge visible subject detail, highlight and shadow detail, and lighting context. These settings never prove sharpness, "
            "blur, artistic intent, exposure quality or recoverability. Judge visible evidence first. "
            "Do not penalize naturally blurred backgrounds, and do not excuse visibly missed subject focus. "
            "For portraits prioritize the intended eye or face, for group portraits the intended faces. "
            "If evidence is insufficient, say uncertain. Missing fields are unknown.")
