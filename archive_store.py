"""Disk-backed, resumable archive results. No image pixels are persisted here."""
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from collections import Counter
import shutil
import os

try:
    from .models import CullResult, ImageMetrics
    from .grouping import iter_ordered_groups, annotate_group
    from .provenance import source_fingerprint, source_matches
except ImportError:
    from models import CullResult, ImageMetrics
    from grouping import iter_ordered_groups, annotate_group
    from provenance import source_fingerprint, source_matches

def result_to_json(result):
    data=asdict(result)
    data["filepath"]=str(result.filepath)
    data["capture_time"]=result.capture_time.isoformat() if result.capture_time else None
    return json.dumps(data,ensure_ascii=False,separators=(",",":"))

def result_from_json(payload):
    data=json.loads(payload)
    data["filepath"]=Path(data["filepath"])
    data["capture_time"]=datetime.fromisoformat(data["capture_time"]) if data["capture_time"] else None
    data["metrics"]=ImageMetrics(**data["metrics"])
    return CullResult(**data)

class DiskLimit(RuntimeError):
    pass

def check_space(paths,min_free_bytes):
    for p in paths:
        p=Path(p).expanduser()
        while not p.exists() and p!=p.parent: p=p.parent
        free=shutil.disk_usage(p).free
        if free<min_free_bytes:
            raise DiskLimit(f"Low disk space at {p}: {free/2**30:.1f} GiB free; checkpoint retained.")

class ArchiveStore:
    """One immutable analysis configuration per DB; commit every photograph."""
    def __init__(self,path,identity):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=30)
        encoded = json.dumps(identity, sort_keys=True)
        existing = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if existing:
            saved = self.db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if saved is None or saved[0] != encoded:
                self.db.close()
                raise ValueError("Archive provenance differs or is unverified. Choose a new --run-db.")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA temp_store=FILE")
        self.db.execute("PRAGMA cache_size=-8192")
        self.db.execute("PRAGMA journal_size_limit=8388608")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs (
            path TEXT PRIMARY KEY, name TEXT NOT NULL, size INTEGER NOT NULL,
            mtime INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1,
            result TEXT, decision TEXT, capture_time TEXT, source_fingerprint TEXT,
            tags_pending INTEGER NOT NULL DEFAULT 0, eye_pending INTEGER NOT NULL DEFAULT 0,
            attempt_order INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS job_pending ON jobs(active,decision,path);
        CREATE INDEX IF NOT EXISTS job_order ON jobs(active,capture_time,name,path);
        """)
        with self.db:
            # Old results have no trustworthy fingerprint. A subsequent registration
            # replaces their NULL identity and queues them again.
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
            for name, kind in (("source_fingerprint", "TEXT"), ("tags_pending", "INTEGER NOT NULL DEFAULT 0"),
                               ("eye_pending", "INTEGER NOT NULL DEFAULT 0"),
                               ("attempt_order", "INTEGER NOT NULL DEFAULT 0")):
                if name not in columns:
                    self.db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
            self.db.execute("CREATE INDEX IF NOT EXISTS tags_pending ON jobs(active,tags_pending,path)")
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (encoded,))
        self._counts = None
        self._attempt_order = self.db.execute("SELECT COALESCE(MAX(attempt_order),0) FROM jobs").fetchone()[0]

    def close(self):
        self.db.close()

    def register(self, paths):
        # A failed inventory transaction leaves the previous inventory intact.
        with self.db:
            self.db.execute("UPDATE jobs SET active=0")
            for path in paths:
                photo = Path(path).resolve()
                try:
                    fingerprint = source_fingerprint(photo)
                except OSError:
                    continue
                _, _, size, mtime, _ = fingerprint.split(":")
                self.db.execute("""
                INSERT INTO jobs(path,name,size,mtime,active,source_fingerprint) VALUES(?,?,?,?,1,?)
                ON CONFLICT(path) DO UPDATE SET active=1,
                    result=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.result END,
                    decision=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.decision END,
                    capture_time=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.capture_time END,
                    tags_pending=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.tags_pending ELSE 0 END,
                    eye_pending=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.eye_pending ELSE 0 END,
                    size=excluded.size,mtime=excluded.mtime,source_fingerprint=excluded.source_fingerprint
                """, (str(photo), photo.name, int(size), int(mtime), fingerprint))
        self._counts = None

    def active_paths(self):
        for (path,) in self.db.execute("SELECT path FROM jobs WHERE active=1 ORDER BY path"):
            yield Path(path)

    def _pages(self, fields, condition, parameters=()):
        after = ""
        while True:
            rows = self.db.execute(
                f"SELECT path,{fields} FROM jobs WHERE active=1 AND ({condition}) AND path>?"
                " ORDER BY path LIMIT 128", (*parameters, after),
            ).fetchall()
            if not rows:
                return
            for row in rows:
                after = row[0]
                yield row

    def retry_cutoff(self):
        return self._attempt_order + 1

    def pending(self):
        # Retry work already present at the start after untouched jobs. Each job
        # gets at most one attempt in this pass.
        cutoff = self.retry_cutoff()
        for condition, params in (("decision IS NULL", ()), ("decision='Failed' AND attempt_order<?", (cutoff,))):
            for path, _ in self._pages("decision", condition, params):
                yield Path(path)

    def pending_tags(self, cutoff):
        for _, payload in self._pages("result", "tags_pending=1 AND attempt_order<?", (cutoff,)):
            yield result_from_json(payload)

    def pending_eyes(self, cutoff):
        for _, payload in self._pages("result", "eye_pending=1 AND attempt_order<?", (cutoff,)):
            yield result_from_json(payload)

    def refresh_eye_jobs(self, geometry, guard=lambda: None):
        counts = self._read_counts()
        for path, payload, fingerprint in self._pages(
            "result,source_fingerprint", "decision<>'Failed' AND eye_pending=0"
        ):
            guard()
            result = result_from_json(payload)
            if geometry.needs_refresh(result.metrics.eye_geometry, result.filepath, fingerprint):
                with self.db:
                    updated = self.db.execute(
                        "UPDATE jobs SET eye_pending=1 WHERE path=? AND eye_pending=0", (path,)
                    ).rowcount
                counts["Eye geometry pending"] += updated

    def _read_counts(self):
        if self._counts is None:
            self._counts = Counter()
            for decision, tags, eye, count in self.db.execute("""SELECT
                COALESCE(decision,'Pending'),tags_pending,eye_pending,COUNT(*)
                FROM jobs WHERE active=1 GROUP BY decision,tags_pending,eye_pending"""):
                self._counts.update({decision: count, "Tags pending": tags * count, "Eye geometry pending": eye * count})
        return self._counts

    def _mark_pending(self, path):
        return self._publish(path, None)

    def put(self, result, *, metadata_only=False):
        return self._publish(os.path.abspath(result.filepath), result, metadata_only=metadata_only)

    def _publish(self, path, result, *, metadata_only=False):
        counts = self._read_counts()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            old = self.db.execute("""SELECT decision,tags_pending,eye_pending,source_fingerprint
                FROM jobs WHERE path=? AND active=1""", (path,)).fetchone()
            if old is None:
                raise ValueError("Result does not belong to active inventory")
            fingerprint = old[3]
            if result is not None:
                if result.source_fingerprint != fingerprint or not source_matches(path, fingerprint):
                    if source_matches(path, fingerprint):
                        return False
                    result = None
                elif result.failure_kind == "source":
                    result = None
            if result is None:
                state = (None, 0, 0)
                data = (None, None)
            else:
                state = (result.decision, int(result.tags_pending),
                         int(result.metrics.eye_geometry.get("status") == "unavailable" or (metadata_only and old[2])))
                data = (result_to_json(result), result.capture_time.isoformat() if result.capture_time else None)
                if not source_matches(path, fingerprint):
                    state = (None, 0, 0)
                    data = (None, None)
                    result = None
            attempt = self.retry_cutoff()
            self.db.execute("""UPDATE jobs SET decision=?,tags_pending=?,eye_pending=?,
                result=?,capture_time=?,attempt_order=? WHERE path=?""", (*state, *data, attempt, path))
        self._attempt_order = attempt
        old_status, old_tags, old_eye = old[:3]
        counts[old_status or "Pending"] -= 1
        counts[state[0] or "Pending"] += 1
        counts["Tags pending"] += state[1] - old_tags
        counts["Eye geometry pending"] += state[2] - old_eye
        return result is not None

    def counts(self):
        return {key: count for key, count in self._read_counts().items() if count}

    def total(self):
        return sum(count for key, count in self._read_counts().items()
                   if key not in ("Tags pending", "Eye geometry pending"))

    def _results(self,failed=False):
        condition="decision='Failed'" if failed else "decision<>'Failed'"
        rows=self.db.execute(f"""SELECT path,result,source_fingerprint FROM jobs WHERE active=1 AND result IS NOT NULL AND {condition}
            ORDER BY capture_time IS NULL,capture_time,name,path""")
        for path, payload, fingerprint in rows:
            if source_matches(path, fingerprint):
                yield result_from_json(payload)
            else:
                self._mark_pending(path)

    def export_results(self,grouping=True,gap=3.0,use_peaking=True):
        if grouping:
            for group in iter_ordered_groups(self._results(),burst_gap_seconds=gap,max_group_size=256,use_peaking=use_peaking):
                annotate_group(group)
                yield from group.members
        else:
            yield from self._results()
        yield from self._results(failed=True)
