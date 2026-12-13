"""CPU-only subject/face focus evidence. No changes to model verdicts or originals."""
import json,logging,sqlite3
from pathlib import Path
try:
    from .focus_peaking import measure,_rect
    from .extractor import RawThumbnailExtractor
    from .telemetry import phase
    from .database_output import open_reader
    from .eye_focus import catalogue_rows, geometry_signature
    from .provenance import source_matches, source_fingerprint
except ImportError:
    from focus_peaking import measure,_rect
    from extractor import RawThumbnailExtractor
    from telemetry import phase
    from database_output import open_reader
    from eye_focus import catalogue_rows, geometry_signature
    from provenance import source_matches, source_fingerprint

VERSION=3
FLAGS=("Focus Review: Outside Subject Edges Steeper","Focus Review: Uneven Face Detail",
       "Subject Review: Face Outside Crop")

def face_boxes(db, path, fingerprint=None):
    """Return focus boxes, with None reserved for unavailable geometry."""
    if db is None:
        return None
    rows = catalogue_rows(db, path, fingerprint or source_fingerprint(path), limit=12)
    if rows is None:
        return None
    boxes = []
    for box, _, score in rows:
        try:
            x,y,w,h = box
            b = [max(0,min(1000,round(v*1000))) for v in (x,y,x+w,y+h)]
            if score >= .85 and _rect(b,1000,1000) is not None:
                boxes.append(b)
        except (ValueError,TypeError):
            continue
    return boxes

def measured(region):
    return region.get("status")=="measured" and region.get("supported_edge_pct",0)>=2 and "edge_acuity_ridge_median" in region

def overlap_fraction(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1,(a[2]-a[0])*(a[3]-a[1]))

def audit_image(image,box,faces=()):
    if _rect(box,1000,1000) is None:return {"version":VERSION,"status":"no subject box","flags":[]}
    # Restrict face acuity comparison to similarly sized faces inside subject.
    faces=list(faces)[:12]
    inside=[b for b in faces if overlap_fraction(b,box)>=.8]
    outside=[b for b in faces if overlap_fraction(b,box)<.2 and
             (b[2]-b[0])*(b[3]-b[1])>=.5*max([1]+[(x[2]-x[0])*(x[3]-x[1]) for x in inside])]
    stats=measure(image,box,inside,detail_limit=12)
    flags=[]
    s,o=stats.get("subject",{}),stats.get("outside_subject",{})
    # These are review hints about visible edge structure, not verified focus defects.
    if measured(s) and measured(o) and o["edge_acuity_energy"]>=1.2*s["edge_acuity_energy"] and o["edge_acuity_ridge_median"]>=1.15*s["edge_acuity_ridge_median"]:
        flags.append(FLAGS[0])
    # Don't call differences in distant/small faces or weakly textured skin focus errors.
    regions=stats.get("details",[])
    comparable=[(inside[r["region"]-1],r) for r in regions if measured(r)]
    if len(comparable)>=2:
        areas=[(b[2]-b[0])*(b[3]-b[1]) for b,r in comparable]
        cover=[r["supported_edge_pct"] for b,r in comparable]
        energy=[r["edge_acuity_energy"] for b,r in comparable]
        ridge=[r["edge_acuity_ridge_median"] for b,r in comparable]
        if min(areas)>=.65*max(areas) and min(cover)>=.6*max(cover) and max(energy)>=1.2*min(energy) and max(ridge)>=1.15*min(ridge):
            flags.append(FLAGS[1])
    if inside and outside:flags.append(FLAGS[2])
    return {"version":VERSION,"status":"measured","face_boxes_in_subject":inside,
            "face_boxes_outside_subject":outside,"flags":flags,**stats}

def enrich_store(store, people_db, guard=lambda: None):
    """Backfill metadata in bounded pages without model inference or changing decisions."""
    extractor = RawThumbnailExtractor(enrich_exif=False)
    db = None
    if people_db and Path(people_db).is_file():
        try:
            db = open_reader(people_db, "people")
        except (sqlite3.Error, OSError, ValueError) as e:
            logging.getLogger(__name__).warning("Face geometry unavailable: %s", e)
    count = 0
    try:
        for path, payload, fingerprint in store._pages(
            "CASE WHEN length(result)<=1048576 THEN result END,source_fingerprint", "decision<>'Failed'"
        ):
            guard()
            result = store.read_result(path, payload, fingerprint)
            if result is None:
                continue
            previous = result.metrics.focus_audit
            try:
                if not source_matches(path, fingerprint):
                    continue
                if result.metrics.subject_box is None:
                    if previous.get("version") == VERSION:
                        continue
                    audit = {"version": VERSION, "status": "no subject box", "flags": []}
                else:
                    boxes = face_boxes(db, path, fingerprint)
                    provenance = {"status": "unavailable" if boxes is None else
                                  ("faces" if boxes else "no_faces"),
                                  "signature": geometry_signature(boxes)}
                    if previous.get("version") == VERSION and previous.get("geometry") == provenance:
                        continue
                    with phase("focus_audit_decode"):
                        image = extractor.extract(Path(path))
                    if image is None:
                        continue
                    audit = audit_image(image, result.metrics.subject_box, boxes or [])
                    audit["geometry"] = provenance
                result.metrics.focus_audit = audit
                if store.put(result, metadata_only=True):
                    count += 1
            except Exception as e:
                logging.getLogger(__name__).warning("Focus evidence skipped: %s (%s)", Path(path).name, e)
    finally:
        if db is not None:
            db.close()
    return count
