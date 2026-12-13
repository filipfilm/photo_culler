"""Private, local face catalogue. Similarity groups are suggestions, never identities."""
import logging
from pathlib import Path
import argparse
import hashlib
import io
import json
import time
import numpy as np
import cv2
from PIL import Image, ImageOps
try:
    from .database_output import ROLE_IDS, database_path, initialize_database
    from .telemetry import enabled, phase, span
    from .extractor import RawThumbnailExtractor
    from .batch import DEFAULT_EXTENSIONS
    from .provenance import source_fingerprint, source_matches, SourceChanged
except ImportError:
    from database_output import ROLE_IDS, database_path, initialize_database
    from telemetry import enabled, phase, span
    from extractor import RawThumbnailExtractor
    from batch import DEFAULT_EXTENSIONS
    from provenance import source_fingerprint, source_matches, SourceChanged

BASE = Path.home() / "Library/Application Support/PhotoCuller"
MODELS = BASE / "face_models"
_PIXEL_CAPABILITIES = RawThumbnailExtractor(enrich_exif=False).capabilities(metadata=False)
VERSION = "yunet2023-sface2021-v4-" + hashlib.sha256(
    json.dumps(_PIXEL_CAPABILITIES, sort_keys=True).encode()
).hexdigest()[:16]
DEFAULT_DB = BASE / ("people_archive.sqlite3" if (BASE / "people_archive.sqlite3").exists() else "people.sqlite3")
THRESHOLD = .62
MARGIN = .08
MIN_FACE = 32
MODEL_HASHES = {
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "sface.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}

def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError("invalid feature vector")
    return v / n

def jpeg(image):
    b = io.BytesIO()
    image.save(b, format="JPEG", quality=86)
    return b.getvalue()

class FaceGeometryDetector:
    def __init__(self, models=MODELS):
        for name, digest in (("yunet.onnx", MODEL_HASHES["yunet.onnx"]),):
            f = Path(models)/name
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Missing or invalid face model: {f}")
        self.det = cv2.FaceDetectorYN.create(str(Path(models)/"yunet.onnx"), "", (320,320), .70, .3, 5000)

    @staticmethod
    def _iou(a,b):
        x1,y1=max(a[0],b[0]),max(a[1],b[1])
        x2,y2=min(a[0]+a[2],b[0]+b[2]),min(a[1]+a[3],b[1]+b[3])
        inter=max(0,x2-x1)*max(0,y2-y1)
        return inter/max(1e-9,a[2]*a[3]+b[2]*b[3]-inter)

    def detect_boxes(self,image):
        # Multiscale detection, with stronger evidence for small isolated boxes.
        candidates=[]
        dimensions=set()
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        for edge in (640, 1024, 2048):
            view = rgb
            if max(rgb.size) > edge:
                view = rgb.copy()
                view.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            w, h = view.size
            if (w, h) in dimensions:
                continue
            dimensions.add((w, h))
            self.det.setInputSize((w, h))
            with phase("face_detection", edge=edge, width=w, height=h):
                _, rows = self.det.detect(cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2BGR))
            if rows is None: continue
            for row in rows:
                if not np.isfinite(row).all() or min(row[2:4])<MIN_FACE: continue
                r=row.copy()
                r[:14:2]/=w; r[1:14:2]/=h
                candidates.append((edge,r))
        clusters=[]
        for edge,row in sorted(candidates,key=lambda x:float(x[1][-1]),reverse=True):
            cluster=next((c for c in clusters if self._iou(c[0][1],row)>=.4),None)
            if cluster is None: clusters.append([(edge,row)])
            else: cluster.append((edge,row))
        result=[]
        for cluster in clusters:
            best=cluster[0][1]
            votes=len({edge for edge,r in cluster})
            if votes>=2 or float(best[-1])>=.93:
                result.append(best)
        return result

class FaceAnalyzer(FaceGeometryDetector):
    def __init__(self, models=MODELS):
        super().__init__(models)
        f=Path(models)/"sface.onnx"
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=MODEL_HASHES["sface.onnx"]:
            raise RuntimeError(f"Missing or invalid face model: {f}")
        self.rec=cv2.FaceRecognizerSF.create(str(f),"")

    def analyze(self, image):
        image = image if image.mode == "RGB" else image.convert("RGB")
        faces = self.detect_boxes(image)
        if not faces:
            return []
        w, h = image.size
        full = None
        out=[]
        for norm in sorted(faces,key=lambda a:(float(a[0]),float(a[1]))):
            row=norm.copy()
            row[:14:2]*=w; row[1:14:2]*=h
            x,y,bw,bh=map(float,row[:4])
            x0, y0 = max(0, int(x-.15*bw)), max(0, int(y-.18*bh))
            x1, y1 = min(w, int(x+1.15*bw)), min(h, int(y+1.18*bh))
            if x1 <= x0 or y1 <= y0:
                continue
            if full is None:
                full = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            with phase("face_embedding"):
                aligned = self.rec.alignCrop(full, row)
                feat = unit(self.rec.feature(aligned))
            crop=image.crop((x0,y0,x1,y1))
            crop.thumbnail((200,200), Image.Resampling.LANCZOS)
            gray=cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)
            # Diagnostic only: a 112 px aligned face is not proof of optical focus.
            eye_detail=float(cv2.Laplacian(gray[25:60,15:97],cv2.CV_32F).var())
            out.append(dict(box=[x/w,y/h,bw/w,bh/h],score=float(row[-1]),feature=feat,
                            thumb=jpeg(crop),eye_detail=eye_detail,landmarks=[float(v) for v in norm[4:14]]))
        return out

class Catalogue:
    def __init__(self,path=DEFAULT_DB):
        self.path = database_path(path)
        with initialize_database(self.path, "people") as (self.db, _):
            self._initialize()
            self.reload()

    def _initialize(self):
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS photos(id INTEGER PRIMARY KEY,path TEXT UNIQUE NOT NULL,
            mtime INTEGER NOT NULL,size INTEGER NOT NULL,version TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS groups(id INTEGER PRIMARY KEY, label TEXT DEFAULT NULL);
        CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY,photo_id INTEGER NOT NULL REFERENCES photos(id),
            group_id INTEGER NOT NULL REFERENCES groups(id),box TEXT NOT NULL,score REAL NOT NULL,
            feature BLOB NOT NULL,thumb BLOB NOT NULL,eye_detail REAL,confirmed_name TEXT);
        CREATE INDEX IF NOT EXISTS face_group ON faces(group_id);
        CREATE INDEX IF NOT EXISTS face_photo ON faces(photo_id);
        CREATE INDEX IF NOT EXISTS face_name ON faces(confirmed_name);
        CREATE TABLE IF NOT EXISTS current_geometry (
            photo_id INTEGER PRIMARY KEY REFERENCES photos(id), source_fingerprint TEXT NOT NULL,
            version TEXT NOT NULL, observations TEXT NOT NULL
        );
        """)
        # Serialize schema checks with other openers. Legacy rows remain available
        # for identity review but lack the source proof required for focus reuse.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if "landmarks" not in {r[1] for r in self.db.execute("PRAGMA table_info(faces)")}:
                self.db.execute("ALTER TABLE faces ADD COLUMN landmarks TEXT")
            if "source_fingerprint" not in {r[1] for r in self.db.execute("PRAGMA table_info(photos)")}:
                self.db.execute("ALTER TABLE photos ADD COLUMN source_fingerprint TEXT")
            self.db.execute("CREATE TABLE IF NOT EXISTS face_sequence (last_id INTEGER NOT NULL)")
            self.db.execute("""INSERT INTO face_sequence SELECT (SELECT COALESCE(MAX(id),0) FROM faces)
                WHERE NOT EXISTS (SELECT 1 FROM face_sequence)""")
        self.db.execute(f"PRAGMA application_id={ROLE_IDS['people']}")
        if self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise ValueError(f"People database requires WAL support: {self.path}")

    def reload(self):
        self._data_version = self.db.execute("PRAGMA data_version").fetchone()[0]
        rows = self.db.execute("""SELECT f.group_id,f.feature FROM faces f JOIN groups g ON f.group_id=g.id
            WHERE g.label IS NULL ORDER BY f.group_id,f.id""")
        sums, counts = {}, {}
        for gid, raw in rows:
            vector = np.frombuffer(raw, dtype=np.float32)
            sums[gid] = sums[gid] + vector if gid in sums else vector.copy()
            counts[gid] = counts.get(gid, 0) + 1
        self.ids = list(sums)
        self.counts = [counts[gid] for gid in self.ids]
        self._indices = {gid: index for index, gid in enumerate(self.ids)}
        self._sums = np.empty((max(256, 2 * len(self.ids)), 128), np.float32)
        self._matrix = np.empty_like(self._sums)
        for index, gid in enumerate(self.ids):
            self._sums[index] = sums[gid]
            self._matrix[index] = unit(sums[gid])

    def _append_group(self, gid, vector, count=1):
        index = len(self.ids)
        if index == len(self._matrix):
            larger = np.empty((index * 2, 128), np.float32)
            sums = np.empty_like(larger)
            larger[:index] = self._matrix
            sums[:index] = self._sums
            self._matrix, self._sums = larger, sums
        self.ids.append(gid)
        self.counts.append(count)
        self._indices[gid] = index
        self._sums[index] = vector
        self._matrix[index] = unit(vector)

    def _remove_group(self, gid):
        index = self._indices.pop(gid)
        last_id = self.ids.pop()
        last_count = self.counts.pop()
        if index < len(self.ids):
            self.ids[index] = last_id
            self.counts[index] = last_count
            self._indices[last_id] = index
            self._matrix[index] = self._matrix[len(self.ids)]
            self._sums[index] = self._sums[len(self.ids)]

    def _recount_group(self, gid):
        self._remove_group(gid)
        total, count = None, 0
        for (raw,) in self.db.execute("SELECT feature FROM faces WHERE group_id=? ORDER BY id", (gid,)):
            vector = np.frombuffer(raw, dtype=np.float32)
            total = vector.copy() if total is None else total + vector
            count += 1
        if count:
            self._append_group(gid, total, count)

    def _suggest(self, v, used):
        if not len(self.ids):
            return None
        scores=self._matrix[:len(self.ids)] @ v
        for g in used:
            i=self._indices.get(g)
            if i is not None: scores[i]=-np.inf
        best=int(np.argmax(scores))
        if scores[best]<THRESHOLD:
            return None
        first=float(scores[best]);scores[best]=-np.inf
        if first-float(np.max(scores))<MARGIN:
            return None
        return best

    def already_scanned(self, path, fingerprint=None):
        fingerprint = fingerprint if fingerprint is not None else source_fingerprint(path)
        return self.db.execute(
            """SELECT 1 FROM photos p WHERE p.path=? AND (
                (p.source_fingerprint=? AND p.version=?) OR EXISTS (
                    SELECT 1 FROM current_geometry g WHERE g.photo_id=p.id
                        AND g.source_fingerprint=? AND g.version=?
                        AND EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.confirmed_name IS NOT NULL)
                ))""",
            (str(path.resolve()), fingerprint, VERSION, fingerprint, VERSION),
        ).fetchone() is not None

    def stale_named(self, path, fingerprint):
        return self.db.execute("""SELECT 1 FROM photos p WHERE p.path=?
            AND (p.source_fingerprint IS NOT ? OR p.version<>?)
            AND EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.confirmed_name IS NOT NULL)""",
            (str(path.resolve()), fingerprint, VERSION)).fetchone() is not None

    def add_photo(self, path, faces, *, fingerprint):
        resolved = str(path.resolve())
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if not source_matches(path, fingerprint):
                    raise SourceChanged(f"Photo changed during face scan: {path}")
                if self.already_scanned(path, fingerprint):
                    return False
                if self._data_version != self.db.execute("PRAGMA data_version").fetchone()[0]:
                    self.reload()
                old = self.db.execute("SELECT id FROM photos WHERE path=?", (resolved,)).fetchone()
                if old and self.stale_named(path, fingerprint):
                    observations = [[face["box"], face.get("landmarks"), face["score"]] for face in faces]
                    self.db.execute("""INSERT INTO current_geometry VALUES(?,?,?,?)
                        ON CONFLICT(photo_id) DO UPDATE SET source_fingerprint=excluded.source_fingerprint,
                            version=excluded.version, observations=excluded.observations""",
                        (old[0], fingerprint, VERSION, json.dumps(observations, allow_nan=False)))
                    if not source_matches(path, fingerprint):
                        raise SourceChanged(f"Photo changed during face scan: {path}")
                    return False
                if old:
                    pid = old[0]
                    affected = [gid for (gid,) in self.db.execute(
                        "SELECT DISTINCT group_id FROM faces WHERE photo_id=?", (pid,)
                    ) if gid in self._indices]
                    self.db.execute("DELETE FROM current_geometry WHERE photo_id=?", (pid,))
                    self.db.execute("DELETE FROM faces WHERE photo_id=?", (pid,))
                    for gid in affected:
                        self._recount_group(gid)
                else:
                    pid = self.db.execute(
                        "INSERT INTO photos(path,mtime,size,version) VALUES(?,?,?,?)",
                        (resolved, 0, 0, ""),
                    ).lastrowid

                used = set()
                last_id = self.db.execute("SELECT last_id FROM face_sequence").fetchone()[0]
                for face in faces:
                    vector = unit(face["feature"])
                    index = self._suggest(vector, used)
                    if index is None:
                        gid = self.db.execute("INSERT INTO groups DEFAULT VALUES").lastrowid
                        self._append_group(gid, vector)
                    else:
                        gid = self.ids[index]
                        self._sums[index] += vector
                        self._matrix[index] = unit(self._sums[index])
                        self.counts[index] += 1
                    used.add(gid)
                    last_id += 1
                    self.db.execute("""INSERT INTO faces(
                        id,photo_id,group_id,box,score,feature,thumb,eye_detail,landmarks)
                        VALUES(?,?,?,?,?,?,?,?,?)""",
                        (last_id,pid,gid,json.dumps(face["box"]),face["score"],vector.tobytes(),
                         face["thumb"],face["eye_detail"],
                         json.dumps(face["landmarks"]) if face.get("landmarks") is not None else None))
                self.db.execute("UPDATE face_sequence SET last_id=?", (last_id,))
                _, _, size, mtime, _ = fingerprint.split(":")
                self.db.execute("""UPDATE photos SET mtime=?,size=?,version=?,source_fingerprint=?
                    WHERE id=?""", (int(mtime), int(size), VERSION, fingerprint, pid))
                if not source_matches(path, fingerprint):
                    raise SourceChanged(f"Photo changed during face scan: {path}")
        except BaseException:
            self.reload()
            raise
        return True

    def groups(self):
        return self.db.execute("""SELECT g.id,g.label,COUNT(f.id),SUM(f.confirmed_name IS NOT NULL)
            FROM groups g JOIN faces f ON f.group_id=g.id GROUP BY g.id
            ORDER BY COUNT(f.id) DESC,g.id""").fetchall()

    def face_count(self, gid):
        return self.db.execute("SELECT COUNT(*) FROM faces WHERE group_id=?", (gid,)).fetchone()[0]

    def faces(self, gid, *, limit=-1, offset=0):
        return self.db.execute("""SELECT f.id,f.thumb,f.confirmed_name,p.path,f.score,f.eye_detail
            FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.group_id=?
            ORDER BY f.id LIMIT ? OFFSET ?""", (gid, limit, offset)).fetchall()

    def name_faces(self,ids,name):
        name=name.strip()
        if not ids or not name:
            raise ValueError("Select faces and enter a name")
        # Only the individual faces explicitly selected by the user get a name.
        with self.db:
            updated = self.db.executemany(
                "UPDATE faces SET confirmed_name=? WHERE id=?", [(name, i) for i in set(ids)]
            )
            if updated.rowcount != len(set(ids)):
                raise ValueError("Selected face rows changed. Refresh the catalogue and select again.")
            self.db.execute("""UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)
            WHERE id IN (SELECT DISTINCT group_id FROM faces WHERE confirmed_name IS NOT NULL)""")
        self.reload()

    def split(self,ids):
        if not ids: raise ValueError("Select faces first")
        with self.db:
            gid=self.db.execute("INSERT INTO groups DEFAULT VALUES").lastrowid
            self.db.executemany("UPDATE faces SET group_id=? WHERE id=?",[(gid,i) for i in ids])
            self.db.execute("UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)")
        self.reload()
        return gid

    def merge(self,source,target):
        if source == target:
            raise ValueError("Choose different groups")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT COUNT(*) FROM groups WHERE id IN (?,?)", (source, target)).fetchone()[0] != 2:
                raise ValueError("Source or target group not found")
            if self.db.execute("SELECT 1 FROM faces a JOIN faces b ON a.photo_id=b.photo_id WHERE a.group_id=? AND b.group_id=?",(source,target)).fetchone():
                raise ValueError("Groups contain separate faces from the same photo")
            self.db.execute("UPDATE faces SET group_id=? WHERE group_id=?",(target,source))
            self.db.execute("UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)")
        self.reload()

    def clear_names(self,ids):
        with self.db:
            self.db.executemany("UPDATE faces SET confirmed_name=NULL WHERE id=?",[(i,) for i in ids])
            self.db.execute("UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)")
        self.reload()

    def summary(self):
        return {k:self.db.execute(q).fetchone()[0] for k,q in {
            "photos":"SELECT COUNT(*) FROM photos WHERE version<>''",
            "faces":"SELECT COUNT(*) FROM faces",
            "groups":"SELECT COUNT(DISTINCT group_id) FROM faces",
            "confirmed_faces":"SELECT COUNT(*) FROM faces WHERE confirmed_name IS NOT NULL"}.items()}

def scan(folder,db,limit=None,guard=None,progress_every=10,paths=None,total=None):
    catalogue=Catalogue(db); analyzer=None; extractor=RawThumbnailExtractor(enrich_exif=False)
    try:
        if paths is None:
            paths=sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in DEFAULT_EXTENSIONS and not p.is_symlink() and p.is_file()
                         and "cull_runs" not in p.relative_to(folder).parts)
            if limit is not None: paths=paths[:limit]
            total=len(paths)
        skipped=failed=done=stale=0
        print(f"Face catalogue: {total} candidate photographs",flush=True)
        for i,p in enumerate(paths,1):
            if guard and (i==1 or i%25==0): guard()
            try:
                fingerprint = source_fingerprint(p)
                named_history = catalogue.stale_named(p, fingerprint)
                if named_history:
                    stale += 1
                if catalogue.already_scanned(p, fingerprint):
                    skipped += 1
                else:
                    if analyzer is None:
                        try:
                            analyzer = FaceAnalyzer()
                        except (OSError, RuntimeError, cv2.error) as exc:
                            logging.getLogger(__name__).warning("People scan paused: %s", exc)
                            return 1
                    with span("people_photo", p, enabled.get()):
                        with phase("people_decode"):
                            im = extractor.extract(p)
                        if im is None:
                            raise ValueError("Unreadable image")
                        faces = analyzer.analyze(im)
                        with phase("people_commit"):
                            written = catalogue.add_photo(p, faces, fingerprint=fingerprint)
                    if written:
                        done += 1
                    elif not named_history:
                        skipped += 1
            except Exception as e:
                failed+=1; logging.getLogger(__name__).warning("Face analysis failed: %s: %s",p.name,e)
            if i%progress_every==0 or i==total: print(f"{i}/{total} processed={done} cached={skipped} failed={failed} historical_names={stale}",flush=True)
        print(json.dumps({"processed":done,"cached":skipped,"failed":failed,"historical_named_photos":stale,**catalogue.summary()}),flush=True)
        return int(failed>0)
    finally:
        catalogue.db.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=DEFAULT_DB)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("scan");p.add_argument("folder",type=Path);p.add_argument("--limit",type=int)
    sub.add_parser("stats");sub.add_parser("review")
    p=sub.add_parser("export");p.add_argument("destination",type=Path);p.add_argument("--folder",type=Path)
    p=sub.add_parser("publish");p.add_argument("folder",type=Path);p.add_argument("--style",choices=("xmp","on1"),default="xmp")
    p.add_argument("--confirm",action="store_true",help="Explicitly authorize reserved People keyword synchronization")
    args=parser.parse_args()
    if args.action=="scan": return scan(args.folder,args.db,args.limit)
    if args.action=="stats": print(json.dumps(Catalogue(args.db).summary(),indent=2));return 0
    if args.action in ("export","publish"):
        from people_archive import PeopleArchive
        if args.action=="publish" and not args.confirm:
            parser.error("Publishing requires --confirm")
        cat=PeopleArchive(args.db)
        try:
            result=cat.export_csv(args.destination,args.folder) if args.action=="export" else cat.publish(args.folder,args.style)
            print(json.dumps(result,indent=2));return int(bool(result.get("failed")))
        finally:cat.db.close()
    from people_ui import run
    run(args.db);return 0
if __name__=="__main__":
    raise SystemExit(main())
