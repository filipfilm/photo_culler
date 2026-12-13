"""Private persistent People archive. Similarity suggestions are never names.

All matching uses local, previously computed face vectors; no model inference or
cloud service. Only explicitly confirmed observations may enter photo metadata.
"""
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import csv
import json
import unicodedata
import sqlite3

import numpy as np

from people import Catalogue, VERSION, DEFAULT_DB, unit
from provenance import source_matches
from safe_output import atomic_output

PERSON_PREFIX = "CullerPerson:"
MAX_EXAMPLES = 32
SUGGEST_THRESHOLD = .62
SUGGEST_MARGIN = .08


def person_name(value):
    name = " ".join(unicodedata.normalize("NFC", value).split())
    if not name or len(name) > 100 or any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("Enter a nonempty name (up to 100 characters)")
    return name


def name_key(value):
    return person_name(value).casefold()


def feature(raw):
    if not isinstance(raw, bytes) or len(raw) != 128 * 4:
        raise ValueError("Invalid face embedding")
    return unit(np.frombuffer(raw, dtype=np.float32))


class PeopleArchive(Catalogue):
    def __init__(self, path=DEFAULT_DB):
        super().__init__(path)
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS rejected_people (
                face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
                name_key TEXT NOT NULL, PRIMARY KEY(face_id,name_key))""")
            self._init_pending_metadata()

    def _init_pending_metadata(self):
        self.db.execute("""CREATE TABLE IF NOT EXISTS people_metadata_pending (
            path TEXT NOT NULL, fingerprint TEXT NOT NULL, style TEXT NOT NULL,
            PRIMARY KEY(path,style))""")

    def available_groups(self, minimum=2):
        """Show only unfinished groups; occurrence count includes confirmed faces."""
        return [r for r in self.visible_groups(minimum) if r[2]>r[3]]

    def available_faces(self, gid, *, limit=20, offset=0):
        return self.db.execute("""SELECT f.id,f.thumb,f.confirmed_name,p.path,f.score,f.eye_detail
            FROM faces f JOIN photos p ON p.id=f.photo_id
            WHERE f.group_id=? AND f.confirmed_name IS NULL ORDER BY f.id LIMIT ? OFFSET ?""",
            (gid,limit,offset)).fetchall()

    def available_ids(self,gid):
        return [r[0] for r in self.db.execute(
            "SELECT id FROM faces WHERE group_id=? AND confirmed_name IS NULL ORDER BY id",(gid,))]

    def identity_ids(self,name):
        key=name_key(name)
        labels=[r[0] for r in self.db.execute("SELECT DISTINCT confirmed_name FROM faces WHERE confirmed_name IS NOT NULL")
                if name_key(r[0])==key]
        if not labels:return []
        marks=",".join("?" for _ in labels)
        return [r[0] for r in self.db.execute(
            f"SELECT id FROM faces WHERE confirmed_name IN ({marks}) ORDER BY id",labels)]

    def available_count(self,gid):
        return self.db.execute("SELECT COUNT(*) FROM faces WHERE group_id=? AND confirmed_name IS NULL",(gid,)).fetchone()[0]

    def _queue_metadata(self,path,fp):
        p=Path(path)
        # XMP is the standard portable sidecar. Also update an existing ON1 sidecar.
        styles=["xmp"]+ (["on1"] if p.with_suffix(".on1").exists() else [])
        for style in styles:
            self.db.execute("""INSERT INTO people_metadata_pending VALUES(?,?,?)
                ON CONFLICT(path,style) DO UPDATE SET fingerprint=excluded.fingerprint""",(str(p),fp or "",style))

    def pending_count(self):
        return self.db.execute("SELECT COUNT(*) FROM people_metadata_pending").fetchone()[0]

    def clear_and_queue(self,ids):
        ids=sorted(set(ids))
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for fid in ids:
                row=self.db.execute("""SELECT p.path,p.source_fingerprint FROM faces f JOIN photos p
                    ON p.id=f.photo_id WHERE f.id=? AND f.confirmed_name IS NOT NULL""",(fid,)).fetchone()
                if not row:raise ValueError("Selected confirmed face changed. Refresh first.")
                self.db.execute("UPDATE faces SET confirmed_name=NULL WHERE id=?",(fid,))
                self._queue_metadata(*row)
            self.db.execute("UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)")
        self.reload()

    def sync_pending(self):
        """Retry only explicitly queued names; preserve unrelated metadata and fail closed."""
        from sidecars import plan_sidecars,write_sidecar,WriteOptions
        from models import CullResult,ImageMetrics
        pending=self.db.execute("SELECT path,fingerprint,style FROM people_metadata_pending ORDER BY style,path").fetchall()
        counts={"written":0,"failed":0,"remaining":0}
        for path,fp,style in pending:
            p=Path(path)
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                current=self.db.execute("SELECT fingerprint FROM people_metadata_pending WHERE path=? AND style=?",(path,style)).fetchone()
                if not current or current[0]!=fp:continue
                if not source_matches(p,fp):
                    counts["failed"]+=1;continue
                row=self.db.execute("SELECT id FROM photos WHERE path=? AND source_fingerprint=?",(path,fp)).fetchone()
                if not row:counts["failed"]+=1;continue
                labels=sorted({person_name(n) for (n,) in self.db.execute(
                    "SELECT confirmed_name FROM faces WHERE photo_id=? AND confirmed_name IS NOT NULL",(row[0],))},key=str.casefold)
                destinations,errors=plan_sidecars([p],style)
                if p not in destinations:counts["failed"]+=1;continue
                # Clearing a name need not create an empty sidecar.
                if not labels and not destinations[p].exists():
                    ok=True
                else:
                    result=CullResult(p,"Review",0.,ImageMetrics(0.,0.,0.,0.),source_fingerprint=fp)
                    opts=WriteOptions(keywords=False,culler_keywords=False,description=False,analysis=False,
                        person_keywords=tuple(PERSON_PREFIX+n for n in labels))
                    ok=write_sidecar(result,style,options=opts,destination=destinations[p])
                if ok:
                    self.db.execute("DELETE FROM people_metadata_pending WHERE path=? AND style=?",(path,style))
                    counts["written"]+=1
                else:counts["failed"]+=1
        counts["remaining"]=self.pending_count()
        return counts

    def visible_groups(self, minimum=2):
        """One-off anonymous faces are hidden, never discarded."""
        if type(minimum) is not int or minimum < 1:
            raise ValueError("Minimum group size must be a positive integer")
        return [r for r in self.groups() if r[3] or r[2] >= minimum]

    def consolidate(self, profile="balanced", *, apply=False, similarity=None):
        from people_consolidation import consolidate
        return consolidate(self,profile,apply=apply,similarity=similarity)

    def identities(self):
        names = {}
        for label, faces, photos in self.db.execute(
            """SELECT confirmed_name,COUNT(*),COUNT(DISTINCT photo_id)
            FROM faces WHERE confirmed_name IS NOT NULL GROUP BY confirmed_name
            ORDER BY confirmed_name COLLATE NOCASE"""):
            key = name_key(label)
            if key not in names:
                names[key] = [label,0,0]
            names[key][1] += faces
            names[key][2] += photos
        return sorted(names.values(), key=lambda row: row[0].casefold())

    def identity_rows(self, name, limit=20, offset=0):
        # Labels created through this manager use one canonical spelling.
        labels = [r[0] for r in self.db.execute("SELECT DISTINCT confirmed_name FROM faces WHERE confirmed_name IS NOT NULL")
                  if name_key(r[0]) == name_key(name)]
        if not labels:
            return []
        marks = ",".join("?" for _ in labels)
        return self.db.execute(f"""SELECT f.id,f.thumb,f.confirmed_name,p.path,f.score,f.eye_detail
            FROM faces f JOIN photos p ON p.id=f.photo_id WHERE confirmed_name IN ({marks})
            ORDER BY f.id LIMIT ? OFFSET ?""", (*labels,limit,offset)).fetchall()

    def confirm(self, ids, name, *, queue_metadata=False):
        """One transaction, explicit IDs only; reject stale and conflicting labels."""
        ids = sorted(set(ids))
        if not ids or any(type(i) is not int or i <= 0 for i in ids):
            raise ValueError("Select faces first")
        name = person_name(name)
        key = name_key(name)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing = self.identities()
            name = next((r[0] for r in existing if name_key(r[0])==key),name)
            selected = []
            seen_photos = set()
            for fid in ids:
                row = self.db.execute("""SELECT f.photo_id,f.confirmed_name,p.path,p.source_fingerprint,p.version
                    FROM faces f JOIN photos p ON f.photo_id=p.id WHERE f.id=?""",(fid,)).fetchone()
                if not row:
                    raise ValueError("Selected face changed. Refresh first.")
                pid,old,path,fp,version = row
                if version != VERSION or not source_matches(path,fp):
                    raise ValueError("Photo or face version changed. Refresh/rescan before naming.")
                if old and name_key(old) != key:
                    raise ValueError("Clear a conflicting confirmed name before relabelling.")
                if pid in seen_photos:
                    raise ValueError("Two selected faces are from the same photograph; confirm them separately.")
                seen_photos.add(pid)
                other = self.db.execute("SELECT confirmed_name FROM faces WHERE photo_id=? AND id<>? AND confirmed_name IS NOT NULL",(pid,fid))
                if any(name_key(x[0])==key for x in other):
                    raise ValueError("This photograph already has a different face confirmed with that name.")
                selected.append((fid,path,fp))
            for fid,path,fp in selected:
                if not source_matches(path,fp):
                    raise ValueError("Source changed during confirmation.")
                self.db.execute("UPDATE faces SET confirmed_name=? WHERE id=?",(name,fid))
                self.db.execute("DELETE FROM rejected_people WHERE face_id=? AND name_key=?",(fid,key))
                if queue_metadata:self._queue_metadata(path,fp)
            self.db.execute("""UPDATE groups SET label=(SELECT MIN(confirmed_name) FROM faces WHERE group_id=groups.id)""")
        self.reload()
        return len(selected)

    def reject_suggestions(self, ids, name):
        key = name_key(name)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for fid in set(ids):
                if self.db.execute("SELECT 1 FROM faces WHERE id=? AND confirmed_name IS NULL",(fid,)).fetchone():
                    self.db.execute("INSERT OR IGNORE INTO rejected_people VALUES(?,?)",(fid,key))

    def _exemplars(self):
        # Use bounded, distributed examples per identity rather than a single
        # average. Children and changing poses need more than one example.
        grouped = defaultdict(list)
        for label,raw,path,fp in self.db.execute("""SELECT f.confirmed_name,f.feature,p.path,p.source_fingerprint
            FROM faces f JOIN photos p ON f.photo_id=p.id
            WHERE f.confirmed_name IS NOT NULL AND p.version=? ORDER BY f.id""",(VERSION,)):
            if not source_matches(path,fp):
                continue
            try:
                grouped[name_key(label)].append(feature(raw))
            except ValueError:
                continue
        exemplars = {}
        for key, vectors in grouped.items():
            idx = np.linspace(0,len(vectors)-1,min(MAX_EXAMPLES,len(vectors)),dtype=int)
            exemplars[key] = np.stack([vectors[i] for i in idx])
        return exemplars

    def suggestions(self, name, *, limit=100, threshold=SUGGEST_THRESHOLD, margin=SUGGEST_MARGIN):
        """Rank unlabelled observations against confirmed examples. Never write names.

        Exact dot-product matching with bounded chunks; compare other known
        people for ambiguity, and suppress multiple candidates in one photo.
        Scores are similarities, not calibrated identity probabilities.
        """
        key = name_key(name)
        if not 1 <= limit <= 500 or not 0 <= threshold <= 1 or not 0 <= margin <= 1:
            raise ValueError("Invalid suggestion bounds")
        examples = self._exemplars()
        if key not in examples:
            return []
        target = examples.pop(key)
        others = np.concatenate(list(examples.values())) if examples else None
        occupied = {pid for pid,n in self.db.execute(
            "SELECT photo_id,confirmed_name FROM faces WHERE confirmed_name IS NOT NULL") if name_key(n)==key}
        # Only load vectors first; thumbnails are fetched for the returned page.
        cursor = self.db.execute("""SELECT f.id,f.photo_id,f.feature,p.path,p.source_fingerprint
            FROM faces f JOIN photos p ON f.photo_id=p.id
            WHERE f.confirmed_name IS NULL AND p.version=?
            AND NOT EXISTS(SELECT 1 FROM rejected_people r WHERE r.face_id=f.id AND r.name_key=?)
            ORDER BY f.id""",(VERSION,key))
        best_by_photo = {}
        while chunk := cursor.fetchmany(512):
            valid = []
            for fid,pid,raw,path,fp in chunk:
                if pid in occupied: continue
                try: v = feature(raw)
                except ValueError: continue
                valid.append((fid,pid,v,path,fp))
            if not valid: continue
            mat = np.stack([v[2] for v in valid])
            scores = (mat @ target.T).max(axis=1)
            candidates = np.flatnonzero(scores >= threshold)
            if not len(candidates): continue
            if others is not None:
                rival = np.full(len(candidates),-1.,dtype=np.float32)
                for start in range(0,len(others),512):
                    rival = np.maximum(rival,(mat[candidates] @ others[start:start+512].T).max(axis=1))
            else: rival = np.full(len(candidates),-1.)
            for i,comp in zip(candidates,rival):
                fid,pid,_,path,fp=valid[i]
                score=float(scores[i])
                if score-float(comp)<margin or not source_matches(path,fp): continue
                previous=best_by_photo.get(pid)
                # If two distinct faces in one image match similarly, abstain.
                if previous is None:
                    best_by_photo[pid]=[(score,fid)]
                else:
                    previous.append((score,fid));previous.sort(reverse=True);del previous[2:]
        candidates=sorted((xs[0] for xs in best_by_photo.values()
            if len(xs)==1 or xs[0][0]-xs[1][0]>=margin),reverse=True)[:limit]
        rows=[]
        for score,fid in candidates:
            row=self.db.execute("""SELECT f.id,f.thumb,f.confirmed_name,p.path,f.score,f.eye_detail
                FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.id=? AND f.confirmed_name IS NULL""",(fid,)).fetchone()
            if row:rows.append((*row,score))
        return rows

    def keyword_rows(self, folder=None):
        """Snapshot confirmed names for current original files, including empty sets."""
        root = Path(folder).expanduser().resolve() if folder else None
        # A stable SQLite read transaction prevents mixing two naming revisions.
        with self.db:
            self.db.execute("BEGIN")
            for pid,path,fp,version in self.db.execute("SELECT id,path,source_fingerprint,version FROM photos ORDER BY path"):
                p=Path(path)
                if root is not None and not p.is_relative_to(root):continue
                if not source_matches(p,fp):continue
                labels = {}
                for (n,) in self.db.execute("SELECT confirmed_name FROM faces WHERE photo_id=? AND confirmed_name IS NOT NULL",(pid,)):
                    labels[name_key(n)]=person_name(n)
                names=sorted(labels.values(),key=str.casefold)
                yield p,fp,names

    def export_csv(self, destination, folder=None):
        path=Path(destination)
        count=tagged=0
        with atomic_output(path,".csv",expected=None) as handle:
            writer=csv.writer(handle);writer.writerow(["filepath","source_fingerprint","confirmed_people_json","people_keywords_json"])
            from cli import _spreadsheet_text
            for photo,fp,names in self.keyword_rows(folder):
                writer.writerow([_spreadsheet_text(str(photo)),fp,json.dumps(names,ensure_ascii=False),json.dumps([PERSON_PREFIX+n for n in names],ensure_ascii=False)])
                count+=1;tagged+=bool(names)
        return {"photos":count,"tagged":tagged}

    def publish(self, folder, style="xmp"):
        """Explicitly requested sidecar sync, restricted to a selected folder."""
        from sidecars import plan_sidecars,write_sidecar,WriteOptions
        from models import CullResult,ImageMetrics
        if not folder or style not in ("xmp","on1"):raise ValueError("Select a folder and sidecar style")
        # No writes to originals, no new empty XMP files, and no guessing shared ownership.
        rows=list(self.keyword_rows(folder))
        selected=[(p,fp,names) for p,fp,names in rows if names or
            (p.with_suffix(".on1").exists() if style=="on1" else
             p.with_suffix(".xmp").exists() or p.with_name(p.name+".xmp").exists())]
        destinations,errors=plan_sidecars([p for p,_,_ in selected],style)
        counts={"written":0,"failed":len(errors),"skipped_empty":len(rows)-len(selected)}
        for p,fp,names in selected:
            if p not in destinations:continue
            # Serialize naming changes with the actual metadata publication.
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                current={person_name(n) for (n,) in self.db.execute("""SELECT f.confirmed_name FROM faces f JOIN photos p
                    ON p.id=f.photo_id WHERE p.path=? AND p.source_fingerprint=? AND f.confirmed_name IS NOT NULL""",(str(p),fp))}
                if current!=set(names) or not source_matches(p,fp):
                    counts["failed"]+=1;continue
                result=CullResult(p,"Review",0.,ImageMetrics(0.,0.,0.,0.),source_fingerprint=fp)
                opts=WriteOptions(keywords=False,culler_keywords=False,description=False,analysis=False,
                                  person_keywords=tuple(PERSON_PREFIX+n for n in names))
                ok=write_sidecar(result,style,options=opts,destination=destinations[p])
            counts["written" if ok else "failed"]+=1
        return counts
