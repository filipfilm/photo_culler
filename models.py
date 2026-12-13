from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Categorical vocabularies the vision model is constrained to (see vision.py schemas).
SHARPNESS_LEVELS = ("sharp", "acceptable", "soft", "unusable", "uncertain")
EXPOSURE_LEVELS = ("good", "slightly_off", "badly_under", "badly_over")
FRAMING_LEVELS = ("strong", "fine", "weak", "broken")
VERDICTS = ("keep", "review", "delete")

# Categories are what the model can actually judge reliably; these numbers exist only
# so the sidecar writers, CSV and star-rating suggestions have something continuous to
# work with. Never threshold on them to make a decision -- decide on the category.
SHARPNESS_SCORES = {"sharp": 0.90, "acceptable": 0.70, "soft": 0.40, "unusable": 0.10, "uncertain": 0.50}
EXPOSURE_SCORES = {"good": 0.90, "slightly_off": 0.65, "badly_under": 0.20, "badly_over": 0.20}
FRAMING_SCORES = {"strong": 0.90, "fine": 0.65, "weak": 0.40, "broken": 0.15}


@dataclass
class ImageMetrics:
    """What we learned about one photo.

    The float scores are derived from the categorical judgements and kept for
    backwards compatibility with the sidecar/CSV writers.
    """

    blur_score: float  # 0-1, higher is sharper
    exposure_score: float  # 0-1, higher is better exposed
    composition_score: float  # 0-1, higher is more interesting
    overall_quality: float  # 0-1, weighted combination
    keywords: Optional[List[str]] = None
    description: Optional[str] = None

    # Categorical judgements from the vision model.
    subject: str = ""
    subject_sharpness: str = ""
    exposure: str = ""
    framing: str = ""
    technical_issues: List[str] = field(default_factory=list)
    verdict: str = ""
    verdict_reason: str = ""

    # Independent measurements, used to cross-check the model (see blur_detector.py
    # and exposure.py for why each one is trusted in only one direction).
    cv_normalized_sharpness: Optional[float] = None
    subject_box: Optional[List[int]] = None
    focus_reason: str = ""
    overview: Dict = field(default_factory=dict)
    focus_context_box: Optional[List[int]] = None
    focus_detail_boxes: List[List[int]] = field(default_factory=list)
    prior_focus: Dict = field(default_factory=dict)
    eye_focus: List[Dict] = field(default_factory=list)
    eye_geometry: Dict = field(default_factory=dict)
    is_raw: bool = False
    metadata_status: str = "ok"
    capture_settings: Dict = field(default_factory=dict)
    optical_context: Dict = field(default_factory=dict)
    raw_recovery: Dict = field(default_factory=dict)
    burst_peaking: Dict = field(default_factory=dict)
    focus_audit: Dict = field(default_factory=dict)
    orientation: str = "unknown"
    raw_saturated_fraction: Optional[float] = None
    cv_sharpness: Optional[float] = None
    blown_fraction: Optional[float] = None
    crushed_fraction: Optional[float] = None

    @classmethod
    def from_triage(
        cls,
        triage: Dict,
        cv_sharpness: Optional[float] = None,
        exposure_stats: Optional[Dict] = None,
    ) -> "ImageMetrics":
        sharpness = triage.get("subject_sharpness", "acceptable")
        exposure = triage.get("exposure", "good")
        framing = triage.get("framing", "fine")

        blur_score = SHARPNESS_SCORES.get(sharpness, 0.5)
        exposure_score = EXPOSURE_SCORES.get(exposure, 0.5)
        composition_score = FRAMING_SCORES.get(framing, 0.5)
        overall = 0.55 * blur_score + 0.30 * exposure_score + 0.15 * composition_score

        stats = exposure_stats or {}
        return cls(
            blur_score=blur_score,
            exposure_score=exposure_score,
            composition_score=composition_score,
            overall_quality=round(overall, 3),
            keywords=[],
            description="",
            subject=triage.get("subject", ""),
            subject_sharpness=sharpness,
            exposure=exposure,
            framing=framing,
            technical_issues=list(triage.get("technical_issues", []) or []),
            verdict=triage.get("verdict", "review"),
            verdict_reason=triage.get("verdict_reason", ""),
            cv_sharpness=cv_sharpness,
            blown_fraction=stats.get("blown_fraction"),
            crushed_fraction=stats.get("crushed_fraction"),
        )


@dataclass
class CullResult:
    filepath: Path
    decision: str  # "Keep", "Delete", "Review", "Failed"
    confidence: float  # 0-1
    metrics: ImageMetrics
    issues: List[str] = field(default_factory=list)
    processing_ms: float = 0.0

    # Captured during analysis, consumed by the burst grouping pass.
    capture_time: Optional[datetime] = None
    phash: Optional[str] = None
    capture_time_source: str = "unknown"
    visual_digest: Optional[str] = None
    source_fingerprint: Optional[str] = None
    failure_kind: str = ""
    tags_pending: bool = False
    eye_pending: bool = False

    # Set by the burst grouping pass (grouping.py), not by per-image analysis.
    group_id: Optional[int] = None
    group_size: int = 1
    is_best_of_group: bool = True
    duplicate_of: Optional[str] = None
    duplicate_of_path: Optional[str] = None
    duplicate_of_fingerprint: Optional[str] = None


def validated_result(data, *, path=None, fingerprint=None):
    """Load a persisted result only if callers can safely use its fields."""
    import math
    from dataclasses import fields

    def text(value, limit=65536):
        return isinstance(value, str) and len(value) <= limit

    def number(value, lower=0, upper=1):
        return type(value) in (int, float) and lower <= value <= upper and math.isfinite(value)

    def strings(value):
        return isinstance(value, list) and len(value) <= 256 and all(text(item) for item in value)

    def box(value):
        return (isinstance(value, list) and len(value) == 4
                and all(type(item) is int and 0 <= item <= 1000 for item in value))

    if not isinstance(data, dict):
        raise ValueError("Result must be an object")
    if set(data) - {item.name for item in fields(CullResult)}:
        raise ValueError("Unknown result fields")
    if not text(data.get("filepath")) or not data["filepath"] or "\0" in data["filepath"]:
        raise ValueError("Invalid persisted photo path")
    saved_path = Path(data["filepath"])
    if path is not None and saved_path != Path(path).absolute():
        raise ValueError("Persisted photo path differs from the inventory")
    if fingerprint is not None and data.get("source_fingerprint") != fingerprint:
        raise ValueError("Persisted source identity differs from the inventory")

    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) - {item.name for item in fields(ImageMetrics)}:
        raise ValueError("Invalid persisted metrics")
    numeric = ("blur_score", "exposure_score", "composition_score", "overall_quality")
    nullable_scores = ("cv_sharpness", "cv_normalized_sharpness", "raw_saturated_fraction",
                       "blown_fraction", "crushed_fraction")
    strings_fields = ("subject", "verdict_reason", "focus_reason", "metadata_status")
    dict_fields = ("capture_settings", "optical_context", "raw_recovery", "focus_audit",
                   "burst_peaking", "eye_geometry", "overview", "prior_focus")
    if (any(not number(metrics.get(key)) for key in numeric)
            or any(metrics.get(key) is not None and not number(metrics[key]) for key in nullable_scores)
            or any(not text(metrics.get(key, "")) for key in strings_fields)
            or any(not isinstance(metrics.get(key, {}), dict) for key in dict_fields)
            or not strings(metrics.get("technical_issues", []))
            or (metrics.get("description") is not None and not text(metrics["description"]))
            or (metrics.get("keywords") is not None and not strings(metrics["keywords"]))
            or any(metrics.get(key) is not None and not box(metrics[key])
                   for key in ("subject_box", "focus_context_box"))
            or not isinstance(metrics.get("focus_detail_boxes", []), list)
            or any(not box(item) for item in metrics.get("focus_detail_boxes", []))
            or not isinstance(metrics.get("eye_focus", []), list)
            or any(not isinstance(item, dict) for item in metrics.get("eye_focus", []))
            or type(metrics.get("is_raw", False)) is not bool
            or not strings(metrics.get("focus_audit", {}).get("flags", []))):
        raise ValueError("Invalid persisted measurement shape")
    for field_name, options in (
        ("subject_sharpness", SHARPNESS_LEVELS), ("exposure", EXPOSURE_LEVELS),
        ("framing", FRAMING_LEVELS), ("verdict", VERDICTS),
        ("orientation", ("upright", "rotate_cw", "rotate_ccw", "rotate_180", "unknown")),
    ):
        if metrics.get(field_name, "") not in (*options, ""):
            raise ValueError(f"Invalid persisted {field_name}")
    if metrics.get("overview"):
        # An overview can drive an eye refresh, so apply the live schema as well.
        try:
            from .vision import OllamaVisionAnalyzer, TRIAGE_SCHEMA
        except ImportError:
            from vision import OllamaVisionAnalyzer, TRIAGE_SCHEMA
        OllamaVisionAnalyzer._validate_reply(metrics["overview"], TRIAGE_SCHEMA, 1)

    if (data.get("decision") not in ("Keep", "Review", "Delete", "Failed")
            or not number(data.get("confidence"))
            or not number(data.get("processing_ms", 0), 0, 10**12)
            or not strings(data.get("issues", []))
            or type(data.get("tags_pending", False)) is not bool
            or type(data.get("eye_pending", False)) is not bool
            or type(data.get("is_best_of_group", True)) is not bool
            or type(data.get("group_size", 1)) is not int or data.get("group_size", 1) < 1
            or (data.get("group_id") is not None and type(data["group_id"]) is not int)
            or any(not text(data.get(key, "")) for key in ("failure_kind", "capture_time_source"))
            or any(data.get(key) is not None and not text(data[key])
                   for key in ("phash", "visual_digest", "source_fingerprint", "duplicate_of", "duplicate_of_path", "duplicate_of_fingerprint"))):
        raise ValueError("Invalid persisted result shape")
    captured = data.get("capture_time")
    if captured is not None and not text(captured, 80):
        raise ValueError("Invalid persisted capture time")
    stamp = datetime.fromisoformat(captured) if captured else None
    if stamp is not None and stamp.tzinfo is not None:
        raise ValueError("Persisted capture time must use the archive's local ordering")
    return CullResult(**{**data, "filepath": saved_path, "capture_time": stamp, "metrics": ImageMetrics(**metrics)})
