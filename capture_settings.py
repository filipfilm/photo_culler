"""Read-only photographic EXIF context; unknown values are never guessed."""
import json
import re
from datetime import datetime
import math
import shutil
import subprocess
import os
import selectors
import time
from pathlib import Path
try:
    from .optics import optics_context
    from .data_validation import strict_json
except ImportError:
    from optics import optics_context
    from data_validation import strict_json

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

def exiftool_path():
    tool = shutil.which("exiftool")
    if tool:
        return Path(tool).resolve()
    for path in (Path("/opt/homebrew/bin/exiftool"), Path("/usr/local/bin/exiftool")):
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    return None


_MAX_EXIF_OUTPUT = 128 * 1024
_UNSET = object()


def _read_tool_output(args):
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            deadline = time.monotonic() + 8
            buffer = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError("ExifTool exceeded its timeout")
                    chunk = os.read(proc.stdout.fileno(), min(8192, _MAX_EXIF_OUTPUT + 1 - len(buffer)))
                    if not chunk:
                        break
                    buffer.extend(chunk)
                    if len(buffer) > _MAX_EXIF_OUTPUT:
                        raise ValueError("ExifTool output exceeds the metadata limit")
            if proc.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                raise ValueError("ExifTool could not read capture metadata")
            return bytes(buffer)
        finally:
            if proc.poll() is None:
                proc.kill()


def parse_original_time(value, subseconds=None):
    """Camera-local wall time, consistent with the archive's existing ordering.

    Only DateTimeOriginal is capture evidence. ModifyDate and file mtime are not.
    Keep microseconds when the camera recorded them; never invent a time zone.
    """
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}:[0-9]{2}:[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}", value):
        return None
    try:
        stamp = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if isinstance(subseconds, str) and re.fullmatch(r"[0-9]{1,9}", subseconds):
        stamp = stamp.replace(microsecond=int(subseconds[:6].ljust(6, "0")))
    return stamp


def original_time_fields(fields):
    return parse_original_time(fields.get("DateTimeOriginal"), fields.get("SubSecTimeOriginal"))


def read_original_times(paths, *, tool=_UNSET):
    """Read an explicit capture-time allowlist from a bounded batch of originals."""
    if tool is _UNSET:
        tool = exiftool_path()
    paths = [str(Path(p).absolute()) for p in paths]
    if tool is None or not paths:
        return {}
    if len(paths) > 32 or len(set(paths)) != len(paths):
        raise ValueError("Capture timestamp reads require at most 32 distinct paths")
    args = [str(tool), "-j", "-n", "-api", "StructFormat=JSONQ", "-DateTimeOriginal", "-SubSecTimeOriginal", *paths]
    rows = strict_json(_read_tool_output(args), _MAX_EXIF_OUTPUT)
    if not isinstance(rows, list) or len(rows) > len(paths):
        raise ValueError("Unexpected capture timestamp response")
    found, seen = {}, set()
    requested = set(paths)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid capture timestamp row")
        path = row.get("SourceFile")
        if not isinstance(path, str) or path not in requested or path in seen:
            raise ValueError("ExifTool returned an unexpected or duplicate source")
        seen.add(path)
        stamp = original_time_fields(row) if "Error" not in row else None
        if stamp is not None:
            found[path] = stamp
    return found


def from_file(path, *, tool=_UNSET, strict=False, capture_info=None):
    # ExifTool is optional. Read a strict allowlist; never read GPS or personal tags.
    if tool is _UNSET:
        tool = exiftool_path()
    if tool is None:
        return {}
    args = [str(tool), "-j", "-n", "-api", "StructFormat=JSONQ", *["-" + v[1] for v in NUMERIC.values()],
            *["-" + v[1] for v in STRINGS.values()], "-FocusDistance", "-DateTimeOriginal", "-SubSecTimeOriginal", str(Path(path).absolute())]
    try:
        value = strict_json(_read_tool_output(args), _MAX_EXIF_OUTPUT)
        if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict) or "Error" in value[0]:
            raise ValueError("Unexpected ExifTool response")
        if capture_info is not None and value[0].get("SourceFile") == str(Path(path).absolute()):
            stamp = original_time_fields(value[0])
            if stamp is not None:
                capture_info.update(capture_time=stamp, capture_time_source="capture")
        return normalize(value[0], external=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        if strict:
            raise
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
