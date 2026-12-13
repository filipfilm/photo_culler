"""Burst and near-duplicate grouping.

Culling a shoot is mostly a relative judgement. Fourteen frames of the same moment are
not fourteen independent decisions -- thirteen of them are there so that one can be
good. Scoring each frame in isolation, as the tool previously did, cannot express that.

Two frames belong to the same burst when they were taken close together in time *and*
look alike. Time alone would merge a fast-moving handheld sequence of different
subjects; appearance alone would merge every frame of a repeated setup across a whole
day. Requiring both keeps the groups honest.
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, List, Optional, Sequence
import logging
import hashlib

# OpenCV is already required for quality analysis. Avoid the SciPy binary
# dependency of imagehash.phash; the DCT hash is computed locally.
try:
    import cv2
    import numpy as np
    from PIL import Image
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False

try:
    from .decision import DELETE, FAILED, KEEP, REVIEW
    from .models import CullResult
    from .provenance import source_matches
except ImportError:
    from decision import DELETE, FAILED, KEEP, REVIEW
    from models import CullResult
    from provenance import source_matches

logger = logging.getLogger(__name__)

# Frames more than this far apart in time start a new burst.
DEFAULT_BURST_GAP_SECONDS = 3.0

# Perceptual-hash Hamming distance. Below NEAR_IDENTICAL the frames are effectively the
# same picture; below SIMILAR they are the same scene from the same position.
NEAR_IDENTICAL_DISTANCE = 4
SIMILAR_DISTANCE = 12

# Ranking within a burst: better verdict first, then sharper, then better exposed.
_VERDICT_RANK = {KEEP: 0, REVIEW: 1, DELETE: 2, FAILED: 3}
_SHARPNESS_RANK = {"sharp": 0, "acceptable": 1, "soft": 2, "unusable": 3, "": 2}


@dataclass
class PhotoGroup:
    group_id: int
    members: List[CullResult]
    best: CullResult

    @property
    def size(self) -> int:
        return len(self.members)


def compute_phash(image) -> Optional[str]:
    """Perceptual hash of one frame, or None when ImageHash is not installed."""
    if not IMAGEHASH_AVAILABLE:
        return None
    try:
        gray = image if image.mode == "L" else image.convert("L")
        gray = np.asarray(gray.resize((32,32), Image.Resampling.LANCZOS), dtype=np.float32)
        dct = cv2.dct(gray)[:8,:8]
        bits = (dct > np.median(dct)).ravel()
        return f"{int(''.join('1' if bit else '0' for bit in bits), 2):016x}"
    except Exception as e:
        logger.warning(f"Perceptual hash failed: {e}")
        return None


def visual_digest(image):
    """Exact decoded RGB evidence for duplicates with uncertain capture time."""
    width, height = image.size
    digest = hashlib.sha256(f"{width}x{height}:".encode())
    for y in range(0, height, 128):
        digest.update(image.crop((0, y, width, min(y + 128, height))).convert("RGB").tobytes())
    return digest.hexdigest()


def _timestamp_pair_matches(a, b):
    if a.capture_time_source == b.capture_time_source == "capture":
        return True
    return bool(a.visual_digest and a.visual_digest == b.visual_digest)


def _hash_distance(a: Optional[str], b: Optional[str]) -> Optional[int]:
    if not a or not b or not IMAGEHASH_AVAILABLE:
        return None
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return None


def _quality_key(result: CullResult):
    """Sort key picking the strongest frame in a burst. Lower is better."""
    metrics = result.metrics
    return (
        _VERDICT_RANK.get(result.decision, 3),
        _SHARPNESS_RANK.get(metrics.subject_sharpness, 2),
        # Within a burst the frames show the same scene, so comparing the technical
        # sharpness numbers directly is meaningful here even though comparing them
        # across different photographs would not be.
        -(metrics.cv_sharpness if metrics.cv_sharpness is not None else 0.0),
        0 if metrics.exposure == "good" else 1,
        -metrics.overall_quality,
        result.filepath.name,
    )


def group_photos(
    results: Sequence[CullResult],
    burst_gap_seconds: float = DEFAULT_BURST_GAP_SECONDS,
    similar_distance: int = SIMILAR_DISTANCE,
    use_peaking: bool = True,
    cancelled=lambda: False,
) -> List[PhotoGroup]:
    """Partition results into bursts of visually similar, near-simultaneous frames."""
    usable = [r for r in results if r.decision != FAILED]
    if not usable:
        return []

    # Order by capture time where known, falling back to filename, which for camera
    # output is chronological anyway.
    def order_key(result: CullResult):
        capture = getattr(result, "capture_time", None)
        return (capture is None, capture, result.filepath.name, str(result.filepath))

    ordered = sorted(usable, key=order_key)

    return list(iter_ordered_groups(ordered, burst_gap_seconds, similar_distance, use_peaking=use_peaking,
                                    cancelled=cancelled))


def iter_ordered_groups(ordered, burst_gap_seconds=DEFAULT_BURST_GAP_SECONDS,
                        similar_distance=SIMILAR_DISTANCE, max_group_size=None, use_peaking=True, peaking_cache=None,
                        cancelled=lambda: False):
    """Streaming grouping for already time-ordered usable results."""
    current=[]
    group_id=0
    for result in ordered:
        if cancelled():
            return
        if not current:
            current=[result]
            continue
        previous=current[-1]
        prev_time=previous.capture_time
        this_time=result.capture_time
        close_in_time=bool(prev_time and this_time and abs(this_time-prev_time)<=timedelta(seconds=burst_gap_seconds))
        distance=_hash_distance(previous.phash,result.phash)
        anchor_distance=_hash_distance(current[0].phash,result.phash)
        same_burst=(close_in_time and _timestamp_pair_matches(previous,result)
                    and _timestamp_pair_matches(current[0],result) and distance is not None and distance<=similar_distance
                    and anchor_distance is not None and anchor_distance<=similar_distance
                    and (max_group_size is None or len(current)<max_group_size))
        if same_burst:
            current.append(result)
        else:
            yield _finalize_group(group_id,current,use_peaking,peaking_cache)
            group_id+=1
            current=[result]
    if current:
        yield _finalize_group(group_id,current,use_peaking,peaking_cache)


def _finalize_group(group_id: int, members: List[CullResult], use_peaking=True, peaking_cache=None) -> PhotoGroup:
    best = min(members, key=_quality_key)
    if use_peaking and len(members)>1:
        # Keep model verdict, focus, exposure and framing categories intact.
        # Only break ties between genuinely similar, equally classified frames.
        def categories(r):
            m=r.metrics
            return r.decision,m.subject_sharpness,m.exposure,m.framing
        candidates=[r for r in members if categories(r)==categories(best)
                    and _hash_distance(best.phash,r.phash) is not None
                    and _hash_distance(best.phash,r.phash)<=NEAR_IDENTICAL_DISTANCE]
        if len(candidates)>1 and best.decision in (KEEP,REVIEW) and best.metrics.subject_sharpness in ("sharp","acceptable"):
            try:
                try: from .focus_peaking import choose_burst_focus
                except ImportError: from focus_peaking import choose_burst_focus
                best=choose_burst_focus(candidates,best,cache=peaking_cache)
            except Exception as e:
                logger.warning("Burst peaking unavailable: %s",e)
    return PhotoGroup(group_id=group_id, members=members, best=best)


def annotate_results(
    results: Sequence[CullResult],
    burst_gap_seconds: float = DEFAULT_BURST_GAP_SECONDS,
    demote_duplicates: bool = True,
    use_peaking: bool = True,
    cancelled=lambda: False,
) -> Dict[str, int]:
    """Tag each result with its burst, and optionally demote the also-rans.

    Demotion only ever moves a frame from Keep to Review. A redundant frame is not a
    bad frame -- it is one the photographer probably does not need, which is a
    suggestion, not grounds for deletion.
    """
    groups = group_photos(results, burst_gap_seconds=burst_gap_seconds, use_peaking=use_peaking, cancelled=cancelled)

    bursts = 0
    demoted = 0
    near_identical = 0

    for group in groups:
        if cancelled():
            break
        changed = [item for item in group.members if item.source_fingerprint is not None
                   and not source_matches(item.filepath, item.source_fingerprint)]
        if changed:
            for item in changed:
                item.decision = FAILED
                item.issues = ["Photo changed after analysis; retry with the current source"]
            for item in group.members:
                item.metrics.burst_peaking = {}
            continue
        counts=annotate_group(group,demote_duplicates)
        bursts+=counts["bursts"]
        demoted+=counts["demoted_to_review"]
        near_identical+=counts["near_identical"]

    return {
        "groups": len(groups),
        "bursts": bursts,
        "demoted_to_review": demoted,
        "near_identical": near_identical,
        "hashing_available": IMAGEHASH_AVAILABLE,
    }


def annotate_group(group,demote_duplicates=True):
    """Annotate one bounded burst, without requiring the full archive in memory."""
    demoted=near_identical=0
    for member in group.members:
        member.group_id=group.group_id
        member.group_size=group.size
        member.is_best_of_group=member is group.best
        member.duplicate_of=None
        member.duplicate_of_path=None
        member.duplicate_of_fingerprint=None
        if member is group.best: continue
        distance=_hash_distance(group.best.phash,member.phash)
        if distance is not None and distance<=NEAR_IDENTICAL_DISTANCE:
            member.duplicate_of=group.best.filepath.name
            member.duplicate_of_path=str(group.best.filepath.absolute())
            member.duplicate_of_fingerprint=group.best.source_fingerprint
            near_identical+=1
            if demote_duplicates and member.decision==KEEP:
                member.decision=REVIEW
                member.confidence=min(member.confidence,.6)
                label=f"near-duplicate of {group.best.filepath.name}"
                if label not in member.issues: member.issues.append(label)
                demoted+=1
    return {"bursts":int(group.size>1),"demoted_to_review":demoted,"near_identical":near_identical}
