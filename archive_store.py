"""Disk-backed, resumable archive results. No image pixels are persisted here."""
import json
from pathlib import Path
from contextlib import closing
from dataclasses import asdict
from collections import Counter
import shutil
import os
import logging

try:
    from .database_output import ROLE_IDS, database_path, initialize_database, open_reader
    from .models import validated_result
    from .data_validation import strict_json
    from .telemetry import phase
    from .grouping import iter_ordered_groups, annotate_group
    from .provenance import SourceChanged, source_fingerprint, source_matches
except ImportError:
    from database_output import ROLE_IDS, database_path, initialize_database, open_reader
    from models import validated_result
    from data_validation import strict_json
    from telemetry import phase
    from grouping import iter_ordered_groups, annotate_group
    from provenance import SourceChanged, source_fingerprint, source_matches

def result_to_json(result):
    data=asdict(result)
    data["filepath"]=str(result.filepath.absolute())
    data["capture_time"]=result.capture_time.isoformat() if result.capture_time else None
    return json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)

def result_from_json(payload, path=None, fingerprint=None):
    return validated_result(strict_json(payload), path=path, fingerprint=fingerprint)


class DiskLimit(RuntimeError):
    pass

def check_space(paths,min_free_bytes):
    devices = set()
    for p in paths:
        p=Path(p).expanduser()
        while not p.exists() and p!=p.parent: p=p.parent
        device = p.stat().st_dev
        if device in devices:
            continue
        devices.add(device)
        free=shutil.disk_usage(p).free
        if free<min_free_bytes:
            raise DiskLimit(f"Low disk space at {p}: {free/2**30:.1f} GiB free; checkpoint retained.")

class ArchiveStore:
    """One immutable analysis configuration per DB; commit every photograph."""
    def __init__(self, path, identity):
        self.path = database_path(path)
        encoded = json.dumps(identity, sort_keys=True)
        self.require_overview = identity.get("analysis", {}).get("mode") == "accurate"
        with initialize_database(self.path, "archive", identity=encoded, exclusive=True) as (self.db, self._lease):
            self._initialize(encoded)
            self._attempt_order = self.db.execute("SELECT COALESCE(MAX(attempt_order),0) FROM jobs").fetchone()[0]
        self._counts = None
        self.runtime_omissions = Counter()

    def _initialize(self, encoded):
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
        CREATE INDEX IF NOT EXISTS job_export_order
            ON jobs(active,(capture_time IS NULL),capture_time,name,path)
            WHERE result IS NOT NULL;
        CREATE TABLE IF NOT EXISTS model_stages (
            path TEXT NOT NULL, stage TEXT NOT NULL, fingerprint TEXT NOT NULL,
            evidence_key TEXT NOT NULL, reply TEXT NOT NULL, PRIMARY KEY(path,stage)
        );
        CREATE TABLE IF NOT EXISTS burst_measurements (
            path TEXT PRIMARY KEY, evidence_key TEXT NOT NULL, payload TEXT NOT NULL
        );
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
            self.db.execute("CREATE INDEX IF NOT EXISTS job_eye_pending ON jobs(active,eye_pending,path)")
            self.db.execute("DROP INDEX IF EXISTS job_order")
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (encoded,))
        # For new databases, the role and identity reach the main file before WAL.
        self.db.execute(f"PRAGMA application_id={ROLE_IDS['archive']}")
        if self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise ValueError(f"Archive database requires WAL support: {self.path}")

    def close(self):
        try:
            self.db.close()
        finally:
            os.close(self._lease)

    def register(self, paths, *, root=None):
        # A failed inventory transaction leaves the previous inventory intact.
        with self.db:
            self.db.execute("CREATE TEMP TABLE IF NOT EXISTS inventory_seen (path TEXT PRIMARY KEY)")
            self.db.execute("DELETE FROM inventory_seen")
            for path in paths:
                photo = Path(os.path.abspath(path))
                if root is not None and (not photo.is_relative_to(root) or photo.resolve(strict=True) != photo):
                    raise ValueError(f"Inventory source now resolves outside its selected path: {photo}")
                fingerprint = source_fingerprint(photo)
                _, _, size, mtime, _ = fingerprint.split(":")
                self.db.execute("INSERT OR IGNORE INTO inventory_seen VALUES(?)", (str(photo),))
                self.db.execute("""
                INSERT INTO jobs(path,name,size,mtime,active,source_fingerprint) VALUES(?,?,?,?,1,?)
                ON CONFLICT(path) DO UPDATE SET active=1,
                    result=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.result END,
                    decision=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.decision END,
                    capture_time=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.capture_time END,
                    tags_pending=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.tags_pending ELSE 0 END,
                    eye_pending=CASE WHEN jobs.source_fingerprint=excluded.source_fingerprint THEN jobs.eye_pending ELSE 0 END,
                    size=excluded.size,mtime=excluded.mtime,source_fingerprint=excluded.source_fingerprint
                WHERE jobs.active=0 OR jobs.source_fingerprint IS NOT excluded.source_fingerprint
                """, (str(photo), photo.name, int(size), int(mtime), fingerprint))
            self.db.execute("""UPDATE jobs SET active=0 WHERE active=1
                AND NOT EXISTS (SELECT 1 FROM inventory_seen WHERE inventory_seen.path=jobs.path)""")
            self.db.execute("""DELETE FROM model_stages
                WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.path=model_stages.path
                    AND jobs.active=1 AND jobs.source_fingerprint=model_stages.fingerprint)""")
            self.db.execute("""DELETE FROM burst_measurements
                WHERE NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.path=burst_measurements.path AND jobs.active=1)""")
        self._counts = None
        self.runtime_omissions.clear()

    def load_stage(self, path, fingerprint, stage, key):
        row = self.db.execute("""SELECT reply FROM model_stages WHERE path=? AND stage=?
            AND fingerprint=? AND evidence_key=? AND length(reply)<=131072""",
            (os.path.abspath(path), stage, fingerprint, key)).fetchone()
        return row[0] if row else None

    def save_stage(self, path, fingerprint, stage, key, reply):
        path = os.path.abspath(path)
        with phase("stage_commit", stage=stage), self.db:
            row = self.db.execute(
                "SELECT source_fingerprint FROM jobs WHERE active=1 AND path=?", (path,)
            ).fetchone()
            if row != (fingerprint,) or not source_matches(path, fingerprint):
                raise SourceChanged(f"Photo changed before checkpointing {stage}: {path}")
            self.db.execute("""INSERT INTO model_stages VALUES(?,?,?,?,?)
                ON CONFLICT(path,stage) DO UPDATE SET fingerprint=excluded.fingerprint,
                    evidence_key=excluded.evidence_key, reply=excluded.reply""",
                (path, stage, fingerprint, key, reply))

    def load_burst_measurement(self, path, key):
        row = self.db.execute("""SELECT payload FROM burst_measurements WHERE path=?
            AND evidence_key=? AND length(payload)<=16384""", (os.path.abspath(path), key)).fetchone()
        if row is None:
            return None
        try:
            size, stats = strict_json(row[0], 16384)
            subject = stats["subject"]
            if (not isinstance(size, list) or len(size) != 2 or not all(type(v) is int and v > 0 for v in size)
                    or subject["status"] != "measured"
                    or any(type(subject[k]) not in (int, float) or not 0 <= subject[k] <= 10000
                           for k in ("supported_edge_pct", "edge_acuity_ridge_median", "edge_acuity_energy"))
                    or ("flat_area_residual_255" in stats and not 0 <= stats["flat_area_residual_255"] <= 255)):
                raise ValueError("Invalid cached burst measurement")
        except (ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning("Ignoring cached burst measurement for %s: %s", path, exc)
            return None
        return tuple(size), stats

    def save_burst_measurements(self, fresh):
        # Derived evidence can be replayed independently. Commit one bounded group.
        with self.db:
            self.db.executemany("""INSERT INTO burst_measurements VALUES(?,?,?)
                ON CONFLICT(path) DO UPDATE SET evidence_key=excluded.evidence_key,payload=excluded.payload""",
                [(os.path.abspath(path), key, json.dumps(payload, allow_nan=False)) for path, key, payload in fresh])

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

    def _retry_results(self, condition, cutoff):
        for path, payload, fingerprint, decision in self._pages(
            "CASE WHEN length(result)<=1048576 THEN result END,source_fingerprint,decision",
            f"{condition} AND attempt_order<?", (cutoff,),
        ):
            result = self.read_result(path, payload, fingerprint, decision)
            if result is not None:
                yield result

    def pending_tags(self, cutoff):
        yield from self._retry_results("tags_pending=1", cutoff)

    def pending_eyes(self, cutoff):
        yield from self._retry_results("eye_pending=1", cutoff)

    def read_result(self, path, payload, fingerprint, decision=None):
        if not source_matches(path, fingerprint):
            self._invalidate(path, "source changed or unavailable")
            return None
        try:
            result = result_from_json(payload, path, fingerprint)
            if decision is not None and result.decision != decision:
                raise ValueError("Result decision differs from the job")
            if self.require_overview and result.decision != "Failed" and not result.metrics.overview:
                raise ValueError("Accurate result has no validated overview")
            return result
        except (ValueError, KeyError, TypeError) as exc:
            self._invalidate(path, f"invalid checkpoint payload ({exc})")
            return None

    def _invalidate(self, path, reason):
        logging.getLogger(__name__).warning("Requeued %s: %s", path, reason)
        self.runtime_omissions[reason.split(" (")[0]] += 1
        self._mark_pending(path)

    def refresh_eye_jobs(self, geometry, guard=lambda: None):
        counts = self._read_counts()
        for path, payload, fingerprint in self._pages(
            "CASE WHEN length(result)<=1048576 THEN result END,source_fingerprint",
            "decision<>'Failed' AND eye_pending=0"
        ):
            guard()
            result = self.read_result(path, payload, fingerprint)
            if result is not None and geometry.needs_refresh(result.metrics.eye_geometry, result.filepath, fingerprint):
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
        with phase("result_commit"), self.db:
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
                         int(result.eye_pending or result.metrics.eye_geometry.get("status") == "unavailable"
                             or (metadata_only and old[2])))
                payload = result_to_json(result)
                if len(payload.encode("utf-8")) > 1024 * 1024:
                    raise ValueError("Analysis result exceeds checkpoint limits")
                data = (payload, result.capture_time.isoformat() if result.capture_time else None)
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

    def _results(self, failed=False):
        condition = "decision='Failed'" if failed else "decision<>'Failed'"
        # A separate read snapshot keeps the ordered cursor stable while invalidated
        # rows and derived measurements are written through the owning connection.
        with closing(open_reader(self.path, "archive")) as reader:
            rows = reader.execute(f"""SELECT path,CASE WHEN length(result)<=1048576 THEN result END,
                source_fingerprint,decision FROM jobs WHERE active=1 AND result IS NOT NULL AND {condition}
                ORDER BY capture_time IS NULL,capture_time,name,path""")
            for path, payload, fingerprint, decision in rows:
                result = self.read_result(path, payload, fingerprint, decision)
                if result is not None:
                    yield result

    def export_results(self, grouping=True, gap=3.0, use_peaking=True):
        if grouping:
            from contextlib import closing
            with closing(self._results()) as results:
                groups = iter_ordered_groups(
                    results, burst_gap_seconds=gap, max_group_size=256, use_peaking=use_peaking,
                    peaking_cache=self if use_peaking else None,
                )
                for group in groups:
                    unstable = [row for row in group.members if not source_matches(row.filepath, row.source_fingerprint)]
                    if unstable:
                        # Keep surviving quality judgments but abstain from burst
                        # comparisons that included the changed evidence.
                        for row in unstable:
                            self._invalidate(str(row.filepath), "source changed or unavailable")
                        for row in group.members:
                            if row not in unstable:
                                row.metrics.burst_peaking = {}
                                yield row
                    else:
                        annotate_group(group)
                        yield from group.members
        else:
            yield from self._results()
        yield from self._results(failed=True)

    def archive_summary(self, exported):
        inactive = self.db.execute("SELECT COUNT(*) FROM jobs WHERE active=0").fetchone()[0]
        return {
            "active": self.total(), "exported": exported, "omitted_active": self.total() - exported,
            "inactive_since_inventory": inactive, "counts": self.counts(),
            "export_requeues": dict(self.runtime_omissions),
        }
