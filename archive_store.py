"""Disk-backed, resumable archive results. No image pixels are persisted here."""
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from collections import Counter
import shutil

try:
    from .models import CullResult, ImageMetrics
    from .grouping import iter_ordered_groups, annotate_group
except ImportError:
    from models import CullResult, ImageMetrics
    from grouping import iter_ordered_groups, annotate_group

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
            result TEXT, decision TEXT, capture_time TEXT
        );
        CREATE INDEX IF NOT EXISTS job_pending ON jobs(active,decision,path);
        CREATE INDEX IF NOT EXISTS job_order ON jobs(active,capture_time,name,path);
        """)
        encoded=json.dumps(identity,sort_keys=True)
        existing=self.db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if existing and existing[0]!=encoded:
            self.db.close()
            raise ValueError("Archive database belongs to different settings or library. Choose a new --run-db.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)",(encoded,))

    def close(self):
        self.db.close()

    def register(self,paths):
        # A failed inventory transaction leaves the previous inventory intact.
        with self.db:
            self.db.execute("UPDATE jobs SET active=0")
            for p in paths:
                p=Path(p).resolve()
                try: st=p.stat()
                except OSError: continue
                self.db.execute("""
                INSERT INTO jobs(path,name,size,mtime,active) VALUES(?,?,?,?,1)
                ON CONFLICT(path) DO UPDATE SET active=1,
                    result=CASE WHEN jobs.size=excluded.size AND jobs.mtime=excluded.mtime THEN jobs.result ELSE NULL END,
                    decision=CASE WHEN jobs.size=excluded.size AND jobs.mtime=excluded.mtime THEN jobs.decision ELSE NULL END,
                    capture_time=CASE WHEN jobs.size=excluded.size AND jobs.mtime=excluded.mtime THEN jobs.capture_time ELSE NULL END,
                    size=excluded.size,mtime=excluded.mtime
                """,(str(p),p.name,st.st_size,st.st_mtime_ns))

    def active_paths(self):
        for (p,) in self.db.execute("SELECT path FROM jobs WHERE active=1 ORDER BY path"):
            yield Path(p)

    def pending(self):
        # Keyset pagination: no outstanding long-lived read transaction while writing.
        after=""
        while True:
            rows=self.db.execute("""SELECT path FROM jobs WHERE active=1 AND
                (result IS NULL OR decision='Failed') AND path>? ORDER BY path LIMIT 128""",(after,)).fetchall()
            if not rows: return
            for (p,) in rows:
                after=p
                yield Path(p)

    def put(self,result):
        with self.db:
            cursor=self.db.execute("""UPDATE jobs SET result=?,decision=?,capture_time=? WHERE path=? AND active=1""",
                (result_to_json(result),result.decision,result.capture_time.isoformat() if result.capture_time else None,str(result.filepath.resolve())))
            if cursor.rowcount!=1:
                raise ValueError("Result does not belong to active inventory")

    def counts(self):
        return dict(self.db.execute("SELECT COALESCE(decision,'Pending'),count(*) FROM jobs WHERE active=1 GROUP BY decision"))

    def total(self):
        return self.db.execute("SELECT COUNT(*) FROM jobs WHERE active=1").fetchone()[0]

    def _results(self,failed=False):
        condition="decision='Failed'" if failed else "decision<>'Failed'"
        rows=self.db.execute(f"""SELECT result FROM jobs WHERE active=1 AND result IS NOT NULL AND {condition}
            ORDER BY capture_time IS NULL,capture_time,name,path""")
        for (r,) in rows:
            yield result_from_json(r)

    def export_results(self,grouping=True,gap=3.0):
        if grouping:
            for group in iter_ordered_groups(self._results(),burst_gap_seconds=gap,max_group_size=256):
                annotate_group(group)
                yield from group.members
        else:
            yield from self._results()
        yield from self._results(failed=True)
