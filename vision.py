"""Ollama vision analysis for photo culling.

Two things here matter more than the prompts.

**The canary.** A model without a vision encoder cannot look at the photograph, and
depending on the Ollama version it either rejects the request or answers from the prompt
alone. Either way the old code caught every exception and substituted neutral 0.5
scores, so a run that never saw a single pixel still produced a full, plausible-looking
set of results. On startup we now send a randomly generated test image and refuse to run
unless the model describes it correctly -- and analysis failures raise instead of
quietly becoming average scores.

**Separate passes.** Full-frame triage, targeted focus inspection, and archive metadata
are different jobs. Each analysed photograph receives all enabled passes.
"""

from typing import Dict, List, Optional, Tuple
import base64
import io
import json
import logging
import random
import re
import time
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageDraw

try:
    from .blur_detector import BlurDetector
    from .exposure import ExposureMeter
    from .models import ImageMetrics
except ImportError:
    from blur_detector import BlurDetector
    from exposure import ExposureMeter
    from models import ImageMetrics

DEFAULT_HOST = "http://localhost:11434"

# Ollama model families known to have a working vision encoder, best first. Matching is
# by prefix so any size/quant tag of a family counts.
KNOWN_VISION_FAMILIES = (
    "qwen3-vl",
    "qwen2.5vl",
    "gemma4",
    "gemma3",
    "minicpm-v",
    "llava",
    "llama3.2-vision",
    "moondream",
    "mistral-small3",
)

# Long edge sent to the model for the overview frame. 800px (the previous value) is not
# enough pixels to judge critical focus on.
OVERVIEW_EDGE = 1280
# Side length of the 100% centre crop taken from the full-resolution frame, so the model
# can see actual pixel-level detail rather than a downsample of it.
DETAIL_CROP = 768

# Context window requested from Ollama.
#
# Left to itself Ollama sizes the context from the model's maximum -- 262,144 tokens for
# qwen3-vl -- and reserves memory to match. That took a 20GB model to 46GB resident.
# One photograph plus its detail crop and the prompt measures 2,119 tokens, so asking
# for 8192 leaves generous headroom and holds the same model at 19.8GB.
#
# This buys memory, not speed: measured per-photograph time was the same either way. It
# matters because 46GB leaves nothing spare on a 64GB machine, and adding workers (each
# slot wants its own context) tipped it into swap, where inference ran at disk speed
# with the GPU idling at 1%. At 8192 that failure mode is off the table, and the tool
# fits on a 32GB machine.
CONTEXT_TOKENS = 8192

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "subject_box": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4},
        "detail_boxes": {"type":"array","maxItems":3,"items":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"integer","minimum":0,"maximum":1000}}},
        "orientation": {"type":"string","enum":["upright","rotate_cw","rotate_ccw","rotate_180","unknown"]},
        "subject_sharpness": {
            "type": "string",
            "enum": ["sharp", "acceptable", "soft", "unusable", "uncertain"],
        },
        "exposure": {
            "type": "string",
            "enum": ["good", "slightly_off", "badly_under", "badly_over"],
        },
        "framing": {"type": "string", "enum": ["strong", "fine", "weak", "broken"]},
        "technical_issues": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["keep", "review", "delete"]},
        "verdict_reason": {"type": "string"},
    },
    "required": [
        "subject",
        "subject_box",
        "detail_boxes",
        "orientation",
        "subject_sharpness",
        "exposure",
        "framing",
        "technical_issues",
        "verdict",
        "verdict_reason",
    ],
}

FOCUS_SCHEMA = {
    "type": "object",
    "properties": {
        "subject_sharpness": {"type": "string", "enum": ["sharp", "acceptable", "soft", "unusable", "uncertain"]},
        "reason": {"type": "string"},
    },
    "required": ["subject_sharpness", "reason"],
}

TAG_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description", "keywords"],
}

CANARY_SCHEMA = {
    "type": "object",
    "properties": {
        "colour": {"type": "string"},
        "shape": {"type": "string"},
    },
    "required": ["colour", "shape"],
}

TRIAGE_PROMPT = """You are helping a photographer sort through a shoot.

{views}

Judge the photograph on its own terms. Shallow depth of field, deliberate motion blur,
film grain, fog, rain, night scenes and low-contrast or minimal compositions are
possible creative choices, not faults by themselves. Do not claim artistic intent as fact. Only the intended main subject needs to be sharp; a soft
background is normal and good.

subject - name what the photograph is actually of, in a few plain words: "two boys
eating ice cream", "woman in a black swimsuit", "empty beach at dusk". This is the thing
the sharpness judgement below is about, so be specific about which element it is. Never
answer with the words "main subject".

subject_box - bounding rectangle around the intended subject(s) in the FULL image:
[x_min, y_min, x_max, y_max], each on a 0 to 1000 scale, with top-left origin.
Include ALL important foreground people or objects in the bounding rectangle, not only one
member of a group. If the scene itself is the subject, include the full frame.
For landscapes without a distinct subject use [0,0,1000,1000].
detail_boxes - up to three rectangles in the same full-image coordinates around distinct
important faces, heads or fine-detail subject areas. Include separate people when possible;
do not include incidental background people. Return [] when not useful.
orientation - upright, rotate_cw, rotate_ccw, rotate_180, or unknown. Check whether people,
buildings, sky and gravity indicate the entire photo is sideways or upside down. Do not
confuse a tilted horizon with a 90 degree rotation.

subject_sharpness - how sharp is that subject only, ignoring the background:
  sharp       critically sharp, would hold up printed large
  acceptable  slightly soft but perfectly usable
  soft        noticeably soft; usable only small, or if the moment is special
  unusable    badly out of focus, or smeared by camera shake
  uncertain   insufficient visible detail to judge optical focus

Do not mistake darkness, clipping, grain, low contrast or small subjects for blur.
Judge visible exposure only; JPEG preview clipping does not prove RAW data is lost.

exposure - is detail recoverable?
  good | slightly_off | badly_under | badly_over

framing - how the subject sits in the frame:
  strong   deliberate, well balanced
  fine     ordinary and correct, nothing wrong with it
  weak     awkward but salvageable by cropping
  broken   subject badly cut off, or the frame is an accident

technical_issues - short plain phrases for defects you can actually see, for example
"eyes closed", "camera shake", "blown highlights", "tilted horizon", "finger over lens",
"subject cut off". Return an empty list when there is nothing wrong.

verdict:
  keep    technically sound, no reason to reject it
  review  borderline, or you are not certain - a human should look
  delete  clearly unusable: badly out of focus, exposure beyond recovery, or an
          accidental frame (lens cap, floor, ceiling, pocket shot)

Be accurate rather than harsh. Only say delete when the photograph could not be used for
anything. If you are unsure, say review."""

TAG_PROMPT = """Write photo library metadata for this photograph.

description: one or two plain sentences stating only observable subject, setting and action.
Use literal nouns: two adults and two children, not parents or a family unless
the relationship is visibly established. Do not invent identity, location, time,
weather or relationships. Do not infer dusk or sunshine from exposure defects. Write it for someone searching an archive years from
now. Do not comment on sharpness, exposure or image quality.

keywords: 5 to 10 short lowercase search terms covering subject, objects, type of
location, activity, and distinctive visible objects. Use lighting, colours and mood only
when clear and useful. Omit speculative or redundant tags rather than padding to ten.
Single words or short phrases, no punctuation, no quality judgements."""

VIEWS_WITH_CROP = (
    "You are given two views of ONE photograph: first the full frame, then a 100% centre "
    "crop of the same photograph showing pixel-level detail."
)
VIEWS_SINGLE = "You are given one photograph."

CANARY_COLOURS = {
    "red": (220, 30, 30),
    "green": (30, 170, 60),
    "blue": (40, 70, 210),
    "yellow": (240, 210, 40),
    "purple": (140, 50, 180),
    "orange": (240, 130, 30),
}
CANARY_SHAPES = ("circle", "square", "triangle")


class VisionUnavailable(RuntimeError):
    """Raised when no usable vision model is reachable."""


class ModelCannotSee(RuntimeError):
    """Raised when the selected model returns text but demonstrably ignores images."""


class BackendUnavailable(VisionUnavailable):
    """A transport or server failure shared by all jobs."""


class ModelChanged(BackendUnavailable):
    """The configured tag no longer identifies the model this run started with."""


def validate_host(host, allow_remote=False):
    try:
        parsed = urlsplit(host)
        port = parsed.port
    except ValueError as e:
        raise VisionUnavailable("Ollama host must be an HTTP(S) origin with a valid port.") from e
    hostname = parsed.hostname
    if (parsed.scheme not in ("http", "https") or not hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise VisionUnavailable("Ollama host must be an HTTP(S) origin.")
    if not allow_remote and hostname not in ("localhost", "127.0.0.1", "::1"):
        raise VisionUnavailable("Remote Ollama requires explicit opt-in to transfer images.")
    # Use a literal address so a resolver cannot route the default name off-device.
    hostname = "127.0.0.1" if hostname == "localhost" else hostname
    address = f"[{hostname}]" if ":" in hostname else hostname
    return f"{parsed.scheme}://{address}" + (f":{port}" if port is not None else "")


def ollama_request(host, route, *, timeout, allow_remote=False, payload=None):
    base = validate_host(host, allow_remote)
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.request(
                "GET" if payload is None else "POST", base + route,
                json=payload, timeout=timeout, allow_redirects=False,
            )
    except (requests.ConnectionError, requests.Timeout) as e:
        raise BackendUnavailable(f"Cannot reach Ollama at {base}: {e}") from e
    if response.status_code in (502, 503, 504):
        raise BackendUnavailable(f"Ollama unavailable at {base} (HTTP {response.status_code})")
    if response.status_code != 200:
        raise ValueError(f"Ollama API error {response.status_code}: {response.text[:300]}")
    return response.json()


def list_installed_models(host: str = DEFAULT_HOST, timeout: int = 5, *, allow_remote=False) -> List[str]:
    return [m["name"] for m in ollama_request(
        host, "/api/tags", timeout=timeout, allow_remote=allow_remote
    ).get("models", [])]


def model_fingerprint(host, model, *, allow_remote=False):
    options = dict(timeout=10, allow_remote=allow_remote)
    models = ollama_request(host, "/api/tags", **options)["models"]
    digests = {m.get("digest") for m in models if model in (m.get("name"), m.get("model"))}
    if not digests and ":" not in model:
        return model_fingerprint(host, model + ":latest", allow_remote=allow_remote)
    version = ollama_request(host, "/api/version", **options).get("version")
    if len(digests) != 1 or not all(isinstance(d, str) and d.strip() for d in digests) or not version:
        raise VisionUnavailable(f"Missing verified model digest or server version for {model} at {host}")
    return {"digest": digests.pop(), "server_version": version}


def _validate_json(value, schema, field="response"):
    expected = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}
    kind = schema["type"]
    if type(value) is not expected[kind]:
        raise ValueError(f"{field} must be {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Unexpected value for {field}")
    if kind == "object":
        missing = set(schema.get("required", ())) - value.keys()
        if missing:
            raise ValueError(f"{field} is missing {', '.join(sorted(missing))}")
        for key, spec in schema.get("properties", {}).items():
            if key in value:
                _validate_json(value[key], spec, f"{field}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ValueError(f"Wrong number of items for {field}")
        for item in value:
            _validate_json(item, schema["items"], f"{field}[]")
    elif kind == "integer":
        if not schema.get("minimum", value) <= value <= schema.get("maximum", value):
            raise ValueError(f"Out-of-range value for {field}")


def _parse_parameter_count(tag: str) -> Tuple[Optional[float], bool]:
    """Extract parameter count from a model tag.

    Returns (size_in_billions, is_parseable).
    For MoE tags like '30b-a3b', returns the first size token (30).
    Tags without parseable sizes return (None, False).
    """
    if ':' not in tag:
        return None, False

    size_part = tag.split(':', 1)[1]

    # First size token only: '30b-a3b' is a 30B model with 3B active, so the
    # leading 30 is the one that reflects judgement quality.
    match = re.match(r'^(\d+(?:\.\d+)?)(?:[kmg])?b', size_part, re.IGNORECASE)
    if match:
        try:
            value = float(match.group(1))
            return value, True
        except (ValueError, TypeError):
            return None, False

    return None, False


def detect_vision_model(host: str = DEFAULT_HOST, *, allow_remote=False) -> Optional[str]:
    """Pick the best installed model that plausibly has a vision encoder.

    Preference order follows KNOWN_VISION_FAMILIES. Nothing is ever pulled implicitly --
    downloading 20GB because a config default was stale is not a helpful surprise.
    """
    try:
        installed = list_installed_models(host, allow_remote=allow_remote)
    except Exception as e:
        raise VisionUnavailable(f"Cannot reach Ollama at {host}: {e}") from e

    for family in KNOWN_VISION_FAMILIES:
        matches = [m for m in installed if m.lower().startswith(family)]
        if matches:
            # Prefer an explicit 'instruct' build; thinking builds burn tokens
            # reasoning out loud before emitting the JSON we asked for.
            instruct = [m for m in matches if "instruct" in m.lower()]

            # Sort by parameter count (largest first), with unparseable sizes at the end
            def sort_key(model: str) -> Tuple:
                is_instruct = "instruct" in model.lower()
                size, parseable = _parse_parameter_count(model)
                # We want: instruct > non-instruct (False < True), larger size > smaller size
                # So: (not is_instruct, -size if parseable else infinity)
                # For unparseable: use infinity so they sort after all parseable sizes
                size_value = -size if parseable else float('inf')
                return (not is_instruct, size_value)

            sorted_models = sorted(instruct or matches, key=sort_key)
            return sorted_models[0]

    return None


class OllamaVisionAnalyzer:
    """Vision-model analysis of photographs, with a startup proof that it can see."""

    def __init__(
        self,
        model: Optional[str] = None,
        host: str = DEFAULT_HOST,
        timeout: int = 180,
        verify_vision: bool = True,
        use_detail_crop: bool = True,
        context_tokens: int = CONTEXT_TOKENS,
        allow_remote: bool = False,
    ):
        self.allow_remote = allow_remote
        self.host = validate_host(host, allow_remote)
        self.timeout = timeout
        self.use_detail_crop = use_detail_crop
        self.context_tokens = context_tokens
        self.logger = logging.getLogger(__name__)

        self.model = model or detect_vision_model(self.host, allow_remote=allow_remote)
        if not self.model:
            raise VisionUnavailable(
                "No vision-capable model found in Ollama.\n"
                "Install one, for example:\n"
                "  ollama pull qwen3-vl:8b-instruct      (6 GB, fast)\n"
                "  ollama pull qwen3-vl:30b-a3b-instruct (20 GB, sharper judgement)"
            )

        self._ensure_model_present()
        self.fingerprint = self.current_fingerprint()
        if verify_vision:
            self.verify_can_see()
            self.check_model()

        self.blur_detector = BlurDetector()
        self.exposure_meter = ExposureMeter()

    # ------------------------------------------------------------------ setup

    def _ensure_model_present(self):
        try:
            installed = list_installed_models(self.host, allow_remote=self.allow_remote)
        except Exception as e:
            raise VisionUnavailable(f"Cannot reach Ollama at {self.host}: {e}") from e

        if self.model not in installed and self.model + ":latest" not in installed:
            base = self.model.split(":")[0]
            near = [m for m in installed if m.split(":")[0] == base]
            hint = f" Installed builds of {base}: {', '.join(near)}." if near else ""
            raise VisionUnavailable(
                f"Model '{self.model}' is not installed.{hint}\n"
                f"Pull it with: ollama pull {self.model}"
            )

    def current_fingerprint(self):
        return model_fingerprint(self.host, self.model, allow_remote=self.allow_remote)

    def check_model(self):
        try:
            current = self.current_fingerprint()
        except BackendUnavailable:
            raise
        except VisionUnavailable as e:
            raise ModelChanged(str(e)) from e
        if current != self.fingerprint:
            raise ModelChanged(f"Model digest or Ollama version changed for {self.model}")

    def _make_canary(self, colour_name: str, shape: str) -> Image.Image:
        image = Image.new("RGB", (512, 512), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        fill = CANARY_COLOURS[colour_name]

        if shape == "circle":
            draw.ellipse((110, 110, 400, 400), fill=fill)
        elif shape == "square":
            draw.rectangle((120, 120, 390, 390), fill=fill)
        else:
            draw.polygon([(256, 100), (400, 400), (112, 400)], fill=fill)

        return image

    def verify_can_see(self):
        """Prove the model actually receives images before trusting any of its output.

        A text-only model answers this from the prompt and gets the colour wrong. With
        six colours and three shapes a blind guess passes about 1 time in 18, and a
        wrong answer here is always fatal, so a single round is enough.
        """
        colour = random.choice(list(CANARY_COLOURS))
        shape = random.choice(CANARY_SHAPES)
        image = self._make_canary(colour, shape)

        prompt = (
            "This image contains exactly one solid shape on a white background. "
            "Report its colour and its shape. "
            "colour must be one of: red, green, blue, yellow, purple, orange. "
            "shape must be one of: circle, square, triangle."
        )

        try:
            raw = self._generate(prompt, [self._encode(image, 512)], CANARY_SCHEMA, timeout=90)
            answer = json.loads(raw)
            _validate_json(answer, CANARY_SCHEMA)
        except Exception as e:
            raise ModelCannotSee(
                f"Vision check on '{self.model}' failed: {e}\n"
                "The model did not return a usable answer for a trivial test image."
            ) from e

        got_colour = str(answer.get("colour", "")).strip().lower()
        got_shape = str(answer.get("shape", "")).strip().lower()

        if colour != got_colour or shape != got_shape:
            raise ModelCannotSee(
                f"Model '{self.model}' cannot see images.\n"
                f"  Test image: a {colour} {shape} on white.\n"
                f"  Model said: a {got_colour or '?'} {got_shape or '?'}.\n"
                "Ollama accepts images for text-only models and silently ignores them, "
                "so this model would have invented every score.\n"
                "Choose a vision model, for example: ollama pull qwen3-vl:8b-instruct"
            )

        self.logger.info(f"Vision check passed: {self.model} correctly saw a {colour} {shape}")

    # ------------------------------------------------------------------ plumbing

    def _encode(self, image: Image.Image, max_edge: int) -> str:
        """JPEG-and-base64 a copy of the image. Never mutates the caller's image."""
        working = image.copy()
        if working.mode != "RGB":
            working = working.convert("RGB")
        if max_edge:
            working.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        working.save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode()

    def _centre_crop(self, image: Image.Image, size: int = DETAIL_CROP) -> Optional[Image.Image]:
        """A 100% crop from the middle of the full-resolution frame."""
        width, height = image.size
        if width <= size or height <= size:
            return None

        left = (width - size) // 2
        top = (height - size) // 2
        return image.crop((left, top, left + size, top + size))

    def _generate(
        self,
        prompt: str,
        images: List[str],
        schema: Optional[Dict] = None,
        timeout: Optional[int] = None,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images,
            "stream": False,
            # Ollama unloads an idle model after five minutes. A long pause mid-run (a
            # huge RAW decode, the machine sleeping briefly) would then pay the full
            # model reload on the next photograph, so ask for a longer leash.
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": self.context_tokens},
        }
        if schema:
            payload["format"] = schema

        try:
            from .telemetry import photo, enabled, event
        except ImportError:
            from telemetry import photo, enabled, event
        stage=next((name for name,known in (("overview",TRIAGE_SCHEMA),("focus",FOCUS_SCHEMA),("metadata",TAG_SCHEMA),("canary",CANARY_SCHEMA)) if schema is known),"auxiliary")
        if schema and "context_focus" in schema.get("properties",{}) and "patches" in schema.get("properties",{}): stage="focus"
        start_ns=time.time_ns()
        started = time.monotonic()
        if enabled.get():
            event("request_start",stage=stage,request_id=start_ns,images=len(images))
        data = ollama_request(
            self.host, "/api/generate", payload=payload, timeout=timeout or self.timeout,
            allow_remote=getattr(self, "allow_remote", False),
        )
        end_ns=time.time_ns()
        self.logger.info("MODEL_TIMING %s",json.dumps({
            "stage":stage,"photo":photo.get(),"start_epoch_ns":start_ns,"end_epoch_ns":end_ns,"wall_ms":round((time.monotonic()-started)*1000),
            "images":len(images),"prompt_tokens":data.get("prompt_eval_count"),
            "output_tokens":data.get("eval_count"),
            **{k.replace("_duration","_ms"):round(data[k]/1e6,2) for k in ("total_duration","load_duration","prompt_eval_duration","eval_duration") if isinstance(data.get(k),(int,float))}
        },separators=(",",":")))
        return data.get("response", "").strip()

    def _generate_json(self, prompt: str, images: List[str], schema: Dict) -> Dict:
        raw = self._generate(prompt, images, schema)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as e:
            # Structured output should make this impossible, but a truncated response
            # can still arrive. Surfacing it beats silently substituting neutral scores.
            raise ValueError(f"Model returned unparseable JSON: {raw[:300]}") from e

        _validate_json(value, schema)
        if schema is TAG_SCHEMA and not value["description"].strip():
            raise ValueError("Model returned an empty description")
        if "patches" in schema["properties"]:
            ids = [patch["patch"] for patch in value["patches"]]
            if len(set(ids)) != len(ids) or any(patch >= len(images) for patch in ids):
                raise ValueError("Model returned duplicate or unsent patch IDs")
        return value

    def _views(self, image: Image.Image) -> List[str]:
        views = [self._encode(image, OVERVIEW_EDGE)]
        if self.use_detail_crop:
            crop = self._centre_crop(image)
            if crop is not None:
                views.append(self._encode(crop, 0))
        return views

    # ------------------------------------------------------------------ analysis

    @staticmethod
    def subject_crop(image: Image.Image, box) -> Optional[Image.Image]:
        """Validate normalized model coordinates; never silently use the centre."""
        if not isinstance(box, list) or len(box) != 4 or any(
            not isinstance(v, int) or not 0 <= v <= 1000 for v in box
        ):
            return None
        x0, y0, x1, y1 = box
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        w, h = image.size
        bounds = (int(x0*w/1000), int(y0*h/1000), int(x1*w/1000), int(y1*h/1000))
        crop = image.crop(bounds)
        return crop if min(crop.size) >= 32 else None

    def prepare_visual(self, image: Image.Image):
        """CPU-only work: identical overview bytes and measurements, reusable per photo."""
        return (self._encode(image, OVERVIEW_EDGE),
                self.blur_detector.measure(image), self.exposure_meter.measure(image))

    def focus_inputs(self,image,data):
        box = data.get("subject_box")
        detail_boxes = [b for b in (data.get("detail_boxes") or [])[:3] if self.subject_crop(image,b) is not None]
        if self.subject_crop(image,box) is not None and detail_boxes:
            all_boxes=[box]+detail_boxes
            box=[min(b[0] for b in all_boxes),min(b[1] for b in all_boxes),
                 max(b[2] for b in all_boxes),max(b[3] for b in all_boxes)]
        crop = self.subject_crop(image, box)
        if self.use_detail_crop and crop is not None:
            # Show the subject in context and in detail. A wide subject may not fit
            # into a single pixel-level crop, so inspect overlapping detail patches.
            views = [self._encode(crop, 1536)]
            w, h = crop.size
            for detail_box in detail_boxes:
                detail=self.subject_crop(image,detail_box)
                if detail is not None: views.append(self._encode(detail,DETAIL_CROP))
            if len(views)==1 and max(w, h) > DETAIL_CROP:
                for fx, fy in (((0.25, 0.5), (0.5, 0.5), (0.75, 0.5)) if w >= h else ((0.5, 0.2), (0.5, 0.5), (0.5, 0.8))):
                    cw, ch = min(w, DETAIL_CROP), min(h, DETAIL_CROP)
                    x = max(0, min(w-cw, int(w*fx-cw/2)))
                    y = max(0, min(h-ch, int(h*fy-ch/2)))
                    patch = crop.crop((x,y,x+cw,y+ch))
                    views.append(self._encode(patch, 0))
            prompt = ("All images are views of the same subject region of one photograph. "
                      "First is the entire subject crop, others are detail patches of important subject regions. For groups distinguish each important subject, not just the sharpest clothing or background. Accept usable detail; do not require every person to be critically sharp. "
                      "Assess optical focus of the intended subject only. Ignore background blur. "
                      "Sharp=crisp detail; acceptable=usable; soft=visibly blurred; unusable=severe blur. "
                      "Uncertain=detail not assessable. Darkness, clipping or noise are not optical blur. "
                      "Do not invent camera shake or background blur. Report visible subject detail briefly; do not restate EXIF or optical estimates unless directly relevant to an observed defect. "
                      "Subject identified in overview: " + str(data.get("subject", "")))
            return box,detail_boxes,views,prompt
        return box,detail_boxes,[],""

    def triage(self, image: Image.Image, capture_settings=None, prepared_visual=None, eye_geometry=None) -> ImageMetrics:
        """Full-frame judgment followed by an independent subject-focused pass."""
        try:
            from .capture_settings import capture_context
        except ImportError:
            from capture_settings import capture_context
        context = capture_context(capture_settings)
        overview, cv_stats, exposure_stats = prepared_visual if prepared_visual is not None else self.prepare_visual(image)
        data = self._generate_json(TRIAGE_PROMPT.format(views=VIEWS_SINGLE) + context, [overview], TRIAGE_SCHEMA)
        box,detail_boxes,views,prompt=self.focus_inputs(image,data)
        eye_evidence=[]
        if eye_geometry and self.use_detail_crop:
            try:
                from .eye_focus import eye_views, assess_eye_focus
            except ImportError:
                from eye_focus import eye_views, assess_eye_focus
            targeted=eye_views(self,image,data.get("subject_box"),data.get("subject",""),eye_geometry)
            if targeted is not None:
                views,prompt,eye_evidence=targeted
        crop_valid=bool(views)
        focus_reason = ""
        if self.use_detail_crop and crop_valid:
            focus = assess_eye_focus(self,views,prompt,eye_evidence) if eye_evidence else self._generate_json(prompt + context, views, FOCUS_SCHEMA)
            data["subject_sharpness"] = focus.get("subject_sharpness", "uncertain")
            if data["subject_sharpness"] not in FOCUS_SCHEMA["properties"]["subject_sharpness"]["enum"]:
                data["subject_sharpness"] = "uncertain"
            focus_reason = str(focus.get("reason", ""))
        elif self.use_detail_crop:
            data["subject_sharpness"] = "uncertain"
            focus_reason = "No reliable subject crop"
        if data.get("exposure") in ("badly_under", "badly_over") and data.get("subject_sharpness") in ("soft", "unusable"):
            data["subject_sharpness"] = "uncertain"
            focus_reason = "Severe exposure limits independent optical focus assessment; softness may reflect poor visibility."
        # Remove stale focus claims from the overview; the detailed pass owns focus.
        if self.use_detail_crop:
            data["technical_issues"] = [i for i in data.get("technical_issues", [])
                if not any(t in str(i).lower() for t in ("blur", "focus", "camera shake", "softness"))]
        # The experimental eye evidence is for review, not a new route to rejection.
        if eye_evidence and data.get("verdict") == "delete":
            data["verdict"] = "review"
        if data.get("subject_sharpness") in ("soft", "unusable", "uncertain") and data.get("verdict") == "keep":
            data["verdict"] = "review"
        metrics = ImageMetrics.from_triage(data, cv_sharpness=cv_stats.get("sharpness_score"), exposure_stats=exposure_stats)
        metrics.cv_normalized_sharpness = cv_stats.get("normalized_sharpness_score")
        metrics.subject_box = box if self.subject_crop(image,box) is not None else None
        metrics.focus_reason = focus_reason
        metrics.eye_focus = eye_evidence
        metrics.capture_settings = dict(capture_settings or {})
        orientation=data.get("orientation","unknown")
        suspect=(orientation in ("rotate_cw","rotate_ccw","rotate_180") or
            data.get("framing") in ("weak","broken") or
            any("tilt" in str(i).lower() for i in data.get("technical_issues",[])) or
            "hero" in str((capture_settings or {}).get("camera","")).lower())
        metrics.orientation=orientation if orientation=="upright" else "unknown"
        if suspect:
            try: metrics.orientation=self.check_orientation(image)
            except Exception: pass
        return metrics

    def check_orientation(self,image):
        schema={"type":"object","properties":{"best":{"type":"integer","enum":[0,1,2,3,4]},"reason":{"type":"string"}},"required":["best","reason"]}
        first=self._generate_json("Look at this photograph as displayed. Is it already upright (0), does it need a clockwise 90 degree rotation (1), a counterclockwise 90 degree rotation (2), or a 180 degree rotation (3)? If uncertain choose 4. Use gravity, people, vertical structures and sky. A tilted horizon is not a sideways photograph.",[self._encode(image,1024)],schema)
        proposed=first.get("best")
        if proposed==0: return "upright"
        if proposed not in (1,2,3): return "unknown"
        variants=[image,image.transpose(Image.Transpose.ROTATE_270),image.transpose(Image.Transpose.ROTATE_90),image.transpose(Image.Transpose.ROTATE_180)]
        reply=self._generate_json("These are four rotations of exactly the same photo in this order: 0 original, 1 clockwise 90 degrees, 2 counterclockwise 90 degrees, 3 upside down. Which is physically upright based on gravity, sky, people and buildings? If uncertain choose 4. Do not correct a merely tilted horizon.",[self._encode(i,640) for i in variants],schema)
        if reply.get("best")!=proposed: return "unknown"
        return {1:"rotate_cw",2:"rotate_ccw",3:"rotate_180"}[proposed]

    def assess_recovery(self,original,recovered):
        schema={"type":"object","properties":{"recoverable":{"type":"boolean"},"reason":{"type":"string"}},"required":["recoverable","reason"]}
        return self._generate_json("Two versions of the same RAW photograph: first embedded camera preview, second a trial brighter RAW development. Does the second restore meaningfully usable brightness and subject shadow detail without excessive noise or unacceptable subject highlight loss? Say true only if there is visible improvement useful for an editor. Do not confuse optical focus with exposure recovery. A dark artistic image need not be brightened; if unsure say false.",[self._encode(original,1024),self._encode(recovered,1024)],schema)

    def describe(self, image: Image.Image, overview=None) -> Tuple[str, List[str]]:
        """Archive description and keywords. Best-effort: metadata is not worth a crash."""
        try:
            data = self._generate_json(TAG_PROMPT, [overview if overview is not None else self._encode(image, OVERVIEW_EDGE)], TAG_SCHEMA)
        except Exception as e:
            self.logger.warning(f"Tagging pass failed: {e}")
            return "", []

        return str(data.get("description", "")).strip(), _clean_keywords(data.get("keywords", []))

    def analyze(self, image: Image.Image, with_tags: bool = True, capture_settings=None, prepared_visual=None, eye_geometry=None) -> ImageMetrics:
        """Full analysis: triage, targeted focus, then tagging if enabled."""
        prepared_visual = prepared_visual if prepared_visual is not None else self.prepare_visual(image)
        metrics = self.triage(image, capture_settings=capture_settings, prepared_visual=prepared_visual, eye_geometry=eye_geometry)

        if with_tags:
            description, keywords = self.describe(image, overview=prepared_visual[0])
            metrics.description = description
            metrics.keywords = keywords

        return metrics


def _clean_keywords(raw: List, limit: int = 10) -> List[str]:
    """Normalise model keywords into something a photo app can search.

    Models mix conventions within a single shoot -- the same subject came back as
    "ice cream" for one frame and "ice_cream" for the next, which a catalogue treats as
    two unrelated tags. Underscores and hyphens become spaces, and duplicates that
    collapse to the same text are dropped.
    """
    cleaned: List[str] = []
    seen = set()

    for item in raw:
        keyword = " ".join(str(item).replace("_", " ").replace("-", " ").split()).lower()
        keyword = keyword.strip(" .,;:!?\"'")
        if keyword and keyword not in seen:
            seen.add(keyword)
            cleaned.append(keyword)

    return cleaned[:limit]


def self_test(model: Optional[str] = None, host: str = DEFAULT_HOST) -> bool:
    """Check that Ollama is reachable and the chosen model can genuinely see."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    try:
        analyzer = OllamaVisionAnalyzer(model=model, host=host)
    except (VisionUnavailable, ModelCannotSee) as e:
        print(f"FAILED\n{e}")
        return False

    print(f"OK - {analyzer.model} is reachable and can see images.")
    return True


if __name__ == "__main__":
    import sys

    sys.exit(0 if self_test(sys.argv[1] if len(sys.argv) > 1 else None) else 1)
