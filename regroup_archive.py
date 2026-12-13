"""Repair capture timestamps and export burst selections without model inference."""
import argparse
from collections import Counter
from contextlib import closing
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess

from archive_store import ArchiveStore, result_to_json
from capture_settings import exiftool_path, read_original_times
from cli import write_csv
from database_output import database_path, inspect_database
from provenance import source_fingerprint, source_matches
from safe_output import atomic_output

logger = logging.getLogger(__name__)


def repair_capture_times(store, *, tool=None, guard=lambda: None):
    """Only alter capture_time and its provenance; retain raw analysis decisions."""
    tool = tool or exiftool_path()
    summary = Counter()
    if tool is None:
        summary["exiftool_unavailable"] = 1
        return dict(summary)
    tool = Path(tool).resolve()
    tool_fingerprint = source_fingerprint(tool)
    def apply(batch):
        guard()
        candidates = [r for r in batch if source_matches(r.filepath, r.source_fingerprint)]
        summary["source_changed"] += len(batch) - len(candidates)
        if not candidates:
            return
        if not source_matches(tool, tool_fingerprint):
            raise ValueError("ExifTool changed during capture timestamp repair")
        try:
            times = read_original_times([r.filepath for r in candidates], tool=tool)
        except (ValueError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
            # One malformed source must not suppress valid timestamps in the batch.
            if len(candidates) > 1:
                for r in candidates:
                    apply([r])
                return
            logger.warning("Capture timestamp unavailable for %s: %s", candidates[0].filepath, exc)
            summary["metadata_errors"] += 1
            return
        if not source_matches(tool, tool_fingerprint):
            raise ValueError("ExifTool changed during capture timestamp repair")
        with store.db:
            store.db.execute("BEGIN IMMEDIATE")
            for r in candidates:
                path = str(r.filepath.absolute())
                if not source_matches(path, r.source_fingerprint):
                    summary["source_changed"] += 1
                    continue
                stamp = times.get(path)
                if stamp is None:
                    summary["already_capture" if r.capture_time_source == "capture" else "no_original_timestamp"] += 1
                    continue
                if r.capture_time_source == "capture" and r.capture_time == stamp:
                    summary["already_capture"] += 1
                    continue
                # A reader that lacks fractions must not erase a better original timestamp.
                if (r.capture_time_source == "capture" and r.capture_time is not None
                        and r.capture_time.microsecond and not stamp.microsecond
                        and r.capture_time.replace(microsecond=0) == stamp):
                    summary["already_capture"] += 1
                    continue
                r.capture_time, r.capture_time_source = stamp, "capture"
                cursor = store.db.execute(
                    "UPDATE jobs SET capture_time=?, result=? WHERE path=? AND active=1 AND source_fingerprint=?",
                    (stamp.isoformat(), result_to_json(r), path, r.source_fingerprint))
                summary["repaired"] += cursor.rowcount
    batch = []
    # Keyset pagination, with no writes to the original files.
    for path, payload, fingerprint, decision in store._pages(
        "CASE WHEN length(result)<=1048576 THEN result END,source_fingerprint,decision",
        "decision IN ('Keep','Review','Delete') AND result IS NOT NULL",
    ):
        r = store.read_result(path, payload, fingerprint, decision)
        if r is None:
            summary["invalid_result"] += 1
            continue
        if r.capture_time_source == "capture" and r.capture_time is not None and r.capture_time.microsecond:
            summary["already_capture"] += 1
            continue
        batch.append(r)
        if len(batch) == 32:
            apply(batch)
            batch = []
    if batch:
        apply(batch)
    return dict(summary)


def snapshot_archive(source, destination):
    """SQLite online backup of the committed state, even during a live scan."""
    source = database_path(source)
    if inspect_database(source, "archive") is None:
        raise FileNotFoundError(source)
    # Destination is inside an exclusively created output directory.
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
    os.close(fd)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as reader:
        with closing(sqlite3.connect(destination)) as writer:
            reader.backup(writer, pages=128)
            identity = json.loads(writer.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
            if writer.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Snapshot integrity check failed")
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for independent snapshot and CSV")
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--no-peaking", action="store_true", help="Fast grouping-only comparison, without focus tie-break")
    args = parser.parse_args()
    if not 0 < args.gap <= 60:
        parser.error("Gap must be positive and no more than 60 seconds")
    if exiftool_path() is None:
        parser.error("ExifTool is required for capture timestamp repair")
    out = args.output.expanduser().absolute()
    out.mkdir(mode=0o700, exist_ok=False)
    copy = out / "regrouped.sqlite3"
    identity = snapshot_archive(args.checkpoint, copy)
    store = ArchiveStore(copy, identity)
    try:
        before = store.counts()
        baseline = Counter()
        for r in store.export_results(gap=args.gap, use_peaking=False):
            baseline["exported"] += 1
            baseline["bursts"] += int(r.group_size > 1 and r.is_best_of_group)
            baseline["burst_members"] += int(r.group_size > 1)
            baseline["near_duplicates"] += int(bool(r.duplicate_of))
            baseline["demoted"] += int(any(x.startswith("near-duplicate of ") for x in r.issues))
        summary = repair_capture_times(store)
        print("TIMESTAMP REPAIR", json.dumps(summary), flush=True)
        stats = Counter()
        def counted():
            for r in store.export_results(gap=args.gap, use_peaking=not args.no_peaking):
                stats["exported"] += 1
                stats["bursts"] += int(r.group_size > 1 and r.is_best_of_group)
                stats["burst_members"] += int(r.group_size > 1)
                stats["near_duplicates"] += int(bool(r.duplicate_of))
                stats["demoted"] += int(any(x.startswith("near-duplicate of ") for x in r.issues))
                yield r
        count = write_csv(out / "regrouped.csv", counted(), exclusive=True)
        result = {"source_checkpoint": str(args.checkpoint.absolute()), "snapshot_counts": before,
                  "timestamp_repair": summary, "baseline_no_peaking": dict(baseline), "grouping": dict(stats),
                  "peaking": not args.no_peaking, "archive_summary": store.archive_summary(count)}
        with atomic_output(out / "summary.json", ".json", expected=None) as handle:
            json.dump(result, handle, indent=2)
        print("SUMMARY", json.dumps(result), flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
