"""Experimental native eye evidence. Geometry only; never reads identities or embeddings."""
import hashlib, json, math, sqlite3, threading
from contextlib import closing, contextmanager
from pathlib import Path
try:
    from .focus_peaking import measure
    from .data_validation import strict_json
    from .database_output import open_reader
    from .provenance import source_fingerprint
except ImportError:
    from focus_peaking import measure
    from data_validation import strict_json
    from database_output import open_reader
    from provenance import source_fingerprint

VERSION="eye-native-v4"
MAX_PATCHES=3
MIN_EYE_DISTANCE=24
FOCUS_LEVELS=("sharp","acceptable","soft","unusable","uncertain")
DETAIL_TYPES=("eye","other_subject_detail","not_assessable")
EYE_FOCUS_SCHEMA={
    "type":"object","properties":{
        "context_focus":{"type":"string","enum":list(FOCUS_LEVELS)},
        "context_reason":{"type":"string"},
        "patches":{"type":"array","maxItems":MAX_PATCHES,"items":{
            "type":"object","properties":{
                "patch":{"type":"integer","minimum":1,"maximum":MAX_PATCHES},
                "detail":{"type":"string","enum":list(DETAIL_TYPES)},
                "focus":{"type":"string","enum":list(FOCUS_LEVELS)},
                "reason":{"type":"string"}},
            "required":["patch","detail","focus","reason"]}}},
    "required":["context_focus","context_reason","patches"]}

def geometry_signature(rows):
    if rows is None:
        return None
    encoded = json.dumps(sorted(rows), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def catalogue_rows(db, path, fingerprint, *, limit=-1):
    """Distinguish a missing scan from a completed scan with zero faces."""
    try:
        try:
            from .people import VERSION as FACE_VERSION
        except ImportError:
            from people import VERSION as FACE_VERSION
        original = str(Path(path).resolve())
        separate = db.execute("""SELECT CASE WHEN length(g.observations)<=1048576 THEN g.observations END
            FROM photos p JOIN current_geometry g ON p.id=g.photo_id WHERE p.path=?
            AND g.source_fingerprint=? AND g.version=?""", (original, fingerprint, FACE_VERSION)).fetchone()
        if separate is not None:
            geometry = strict_json(separate[0])
            if not isinstance(geometry, list) or len(geometry) > 5000 or any(
                not isinstance(item, list) or len(item) != 3 for item in geometry
            ):
                return None
            return sorted(geometry, key=lambda row: (-row[2], row[0], row[1] or []))[:limit if limit >= 0 else None]
        rows = db.execute("""SELECT f.box,f.landmarks,f.score FROM photos p
            LEFT JOIN faces f ON p.id=f.photo_id
            WHERE p.path=? AND p.source_fingerprint=? AND p.version=?
            ORDER BY f.score DESC,f.box,f.landmarks LIMIT ?""",
            (original, fingerprint, FACE_VERSION, limit)).fetchall()
        if not rows:
            return None
        return [(strict_json(box, 4096), strict_json(landmarks, 4096) if landmarks is not None else None, score)
                for box, landmarks, score in rows if box is not None]
    except (OSError, ValueError, TypeError, OverflowError, sqlite3.Error):
        return None


def read_geometry(db_path, path, fingerprint=None):
    """None means unavailable geometry. An empty list means no detected faces."""
    if db_path is None:
        return None
    try:
        fingerprint = fingerprint or source_fingerprint(path)
        with closing(open_reader(db_path, "people")) as db:
            return _read_geometry(db, path, fingerprint)
    except (OSError, ValueError, TypeError, OverflowError, sqlite3.Error):
        return None


def _read_geometry(db, path, fingerprint):
    try:
        rows = catalogue_rows(db, path, fingerprint, limit=65)
        if rows is None or len(rows) > 64 or any(landmarks is None for _, landmarks, _ in rows):
            return None
        geometry = [box + landmarks + [score] for box, landmarks, score in rows]
        return geometry if all(len(row) == 15 and all(math.isfinite(x) for x in row) for row in geometry) else None
    except (OSError, ValueError, TypeError, OverflowError, sqlite3.Error):
        return None


class EyeGeometry:
    def __init__(self,db_path=None):
        self.db_path=db_path
        self.local=threading.local()
    @contextmanager
    def read_session(self):
        reader = None
        self.local.reader_active = True
        try:
            if self.db_path is not None:
                identity = source_fingerprint(self.db_path).split(":")[:2]
                reader = open_reader(self.db_path, "people")
                self.local.reader = reader
                self.local.database_identity = identity
        except (OSError, ValueError, sqlite3.Error):
            self.local.reader = None
        try:
            yield
        finally:
            self.local.reader_active = False
            self.local.reader = None
            if reader is not None:
                reader.close()

    def read(self, path, fingerprint):
        reader = getattr(self.local, "reader", None)
        if reader is None:
            if getattr(self.local, "reader_active", False):
                return None
            return read_geometry(self.db_path, path, fingerprint)
        try:
            identity = source_fingerprint(self.db_path).split(":")[:2]
            if identity == self.local.database_identity:
                return _read_geometry(reader, path, fingerprint)
        except OSError:
            pass
        return None

    def needs_refresh(self, provenance, path, fingerprint):
        if not provenance or provenance.get("status") == "unavailable":
            return True
        current = self.read(path, fingerprint)
        return current is not None and provenance.get("signature") != geometry_signature(current)

    def get(self,image,path=None,fingerprint=None):
        cached=self.read(path,fingerprint) if path is not None else None
        if cached is not None:return cached,"catalogue"
        if not hasattr(self.local,"detector"):
            try:
                from .people import FaceGeometryDetector
            except ImportError:
                from people import FaceGeometryDetector
            try:
                self.local.detector = FaceGeometryDetector()
            except (OSError, RuntimeError):
                self.local.detector = None
                raise
        if self.local.detector is None:
            return None, None
        return [row.tolist() for row in self.local.detector.detect_boxes(image)], "geometry-only"

def _bounds(cx,cy,w,h,iw,ih):
    w=min(iw,int(w));h=min(ih,int(h))
    x=max(0,min(iw-w,round(cx-w/2)));y=max(0,min(ih-h,round(cy-h/2)))
    return (x,y,x+w,y+h)

def eye_patches(image,rows,subject_box):
    """Native JPEG-preview pixels. No resizing, face alignment, or generated detail.
    Only high-confidence, sufficiently large eyes within the intended subject.
    Allocate one crop per important face before using spare slots for the other eye.
    """
    if not isinstance(subject_box,(tuple,list)) or len(subject_box)!=4:return []
    w,h=image.size
    x0,y0,x1,y1=[v/1000 for v in subject_box]
    faces=[]
    for r in rows:
        if len(r)!=15 or not all(math.isfinite(float(v)) for v in r) or r[-1]<.85:continue
        x,y,bw,bh=map(float,r[:4]); ex,ey,fx,fy=map(float,r[4:8])
        if min(bw,bh)<=0 or not all(0<=v<=1 for v in (ex,ey,fx,fy)):continue
        if not (x0<=((ex+fx)/2)<=x1 and y0<=((ey+fy)/2)<=y1):continue
        if not all(x-.10*bw<=a<=x+1.10*bw and y-.15*bh<=b<=y+1.10*bh for a,b in ((ex,ey),(fx,fy))):continue
        d=math.hypot((fx-ex)*w,(fy-ey)*h)
        if d<MIN_EYE_DISTANCE or d>1.3*bw*w:continue
        # A nose outside the interocular span or a foreshortened eye pair
        # makes narrow eye crops unreliable. Inspect a native face/head region
        # instead. This is a geometry heuristic, not a visibility classifier.
        dx,dy=(fx-ex)*w,(fy-ey)*h
        nx,ny=(float(r[8])-ex)*w,(float(r[9])-ey)*h
        nose_along=(nx*dx+ny*dy)/(d*d)
        profile=(d/(bw*w)<.26 or not .10<=nose_along<=.90)
        if profile or d<100:
            bounds=[_bounds((x+bw*.5)*w,(y+bh*.37)*h,
                            min(768,max(160,1.2*bw*w)),min(768,max(160,1.1*bh*h)),w,h)]
            kind="face_detail"
        elif d<=320:
            bounds=[_bounds((ex+fx)*w/2,(ey+fy)*h/2,max(128,2.2*d),max(96,1.35*d),w,h)]
            kind="eye_pair"
        else:
            bounds=[_bounds(a*w,b*h,min(512,max(192,.85*d)),min(448,max(144,.65*d)),w,h) for a,b in ((ex,ey),(fx,fy))]
            kind="single_eye"
        faces.append((bw*bh,float(r[-1]),d,bounds,kind))
    faces.sort(key=lambda f:(f[0],f[1]),reverse=True)
    chosen=faces[:MAX_PATCHES]; specs=[(i,f,b,0) for i,f in enumerate(chosen,1) for b in f[3][:1]]
    for i,f in enumerate(chosen,1):
        if len(specs)<MAX_PATCHES and len(f[3])>1:specs.append((i,f,f[3][1],1))
    out=[]
    for i,f,b,other in specs:
        crop=image.crop(b)
        if min(crop.size)<32:continue
        stats=measure(crop,[0,0,1000,1000]).get("subject",{})
        out.append((crop,dict(face=i,other_eye=bool(other),bounds=list(b),size=list(crop.size),
                    eye_separation_px=round(f[2],1),confidence=round(f[1],3),kind=f[4],edge_evidence=stats)))
    return out

def eye_views(analyzer,image,subject_box,subject,geometry):
    patches=eye_patches(image,geometry,subject_box)
    if not patches:
        return None
    crop=analyzer.subject_crop(image,subject_box)
    if crop is None:
        return None
    views=[analyzer._encode(crop,1536)]+[analyzer._encode(im,0) for im,_ in patches]
    evidence=[m for _,m in patches]
    mapping=", ".join(f"patch {j+1} (image {j+2}): face {m['face']}, {m['kind']}" for j,m in enumerate(evidence))
    prompt=("All images come from one photograph. Image 1 shows the intended subject in context. "
      "Other images are native-pixel detail crops, not aligned or enlarged: "+mapping+". "
      "First give context_focus and context_reason based on image 1 alone. Then return exactly one patch record per detail image, "
      "using the supplied patch numbers. Before rating each patch, identify whether there is an actual visible eye or other "
      "recognizable intended subject detail such as eyelashes on a closed eye, hair strands, a facial edge or ear. "
      "Use detail=eye for a visible eye or identifiable eyelid/eyelashes, other_subject_detail for alternative visible detail, "
      "not_assessable for skin-only, hidden, tiny, featureless, misplaced or too-dark crops. For not_assessable set focus=uncertain; "
      "missing eye detail is NEVER evidence of blur. For a profile or downward glance, judge visible lashes, hair or facial edges. "
      "Inspect visible iris boundaries and other actual edges, not mere recognizability. "
      "Sharp means resolved fine detail; acceptable means usable detail, including slight softness; soft means visibly missed focus "
      "or smearing that compromises the intended subject; unusable means severe blur; uncertain means insufficient evidence. "
      "Do not demand individual eyelashes in a small face or a closed eye. For a pair of eyes at different distances, judge the "
      "best visible intended eye. One sharp eye and a softer far eye can be normal shallow depth of field. "
      "For group portraits consider the important faces, but usable detail is enough; not every person must be critically sharp. "
      "Do not infer focus from brightness, noise, aperture or focus distance. Do not penalize intentional background blur. "
      "Report concise observed evidence, not guesses about camera shake. Intended subject: "+str(subject))
    return views,prompt,evidence

def resolve_eye_focus(reply,evidence):
    """Visibility is a mandatory gate. One resolved eye can support a face.
    Model judgments remain advisory, not a calibrated optical classifier.
    """
    context=reply.get("context_focus","uncertain")
    if context not in FOCUS_LEVELS:context="uncertain"
    context_reason=str(reply.get("context_reason",""))
    records=reply.get("patches",[])
    if not isinstance(records,list):records=[]
    by_patch={}
    for rec in records:
        if isinstance(rec,dict) and type(rec.get("patch")) is int:
            by_patch.setdefault(rec["patch"],[]).append(rec)
    faces={}
    for i,m in enumerate(evidence,1):
        candidates=by_patch.get(i,[])
        rec=candidates[0] if len(candidates)==1 else {}
        kind=rec.get("detail","not_assessable")
        f=rec.get("focus","uncertain")
        if kind not in DETAIL_TYPES:kind="not_assessable"
        if f not in FOCUS_LEVELS or kind=="not_assessable":f="uncertain"
        m["observation"]={"detail":kind,"focus":f,"reason":str(rec.get("reason",""))}
        if f!="uncertain":faces.setdefault(m["face"],[]).append(f)
    if not faces:return {"subject_sharpness":context,"reason":"No assessable detail crops. Subject context: "+context_reason}
    per_face=[]
    for ratings in faces.values():
        if "sharp" in ratings:per_face.append("sharp" if all(x=="sharp" for x in ratings) else "acceptable")
        elif "acceptable" in ratings:per_face.append("acceptable")
        elif "soft" in ratings:per_face.append("soft")
        else:per_face.append("unusable")
    usable={"sharp","acceptable"}
    if all(f=="sharp" for f in per_face) and context in usable:
        focus="sharp"
    elif any(f in usable for f in per_face):
        # A resolved eye is stronger than an overview's soft appearance for a
        # single face; retain Review for severe conflicting subject context.
        eye_supported=any(m["observation"]["detail"]=="eye" and
                          m["observation"]["focus"] in usable for m in evidence)
        single_face=len({m["face"] for m in evidence})==1
        focus="acceptable" if (context in usable or context=="uncertain" or
                              (single_face and eye_supported and context=="soft")) else context
    else:
        focus="unusable" if all(f=="unusable" for f in per_face) and context=="unusable" else "soft"
    reason="Context: "+context_reason+"; "+ "; ".join(
        "patch "+str(i+1)+": "+m["observation"]["detail"]+"/"+m["observation"]["focus"]+" "+m["observation"]["reason"]
        for i,m in enumerate(evidence))
    return {"subject_sharpness":focus,"reason":reason}

def assess_eye_focus(analyzer,views,prompt,evidence):
    # No optical EXIF estimates in this request: they cannot prove eye focus.
    reply=analyzer._generate_json(prompt,views,EYE_FOCUS_SCHEMA)
    return resolve_eye_focus(reply,evidence)
