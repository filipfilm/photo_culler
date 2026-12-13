"""Resumable, disk-backed read-only archive scan. No originals or sidecars are written."""
from pathlib import Path
import argparse
import hashlib
import json
import logging
from datetime import datetime
import signal
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor

from people import scan, DEFAULT_DB
from batch import BatchCuller, ANALYSIS_VERSION, CONSECUTIVE_FAILURE_LIMIT
from config import Config
from cli import write_csv
from report import generate_report
from archive_store import ArchiveStore, DiskLimit, check_space
from telemetry import BoundedLog, HardwareMonitor, span, event
from database_output import database_path, distinct_databases, inspect_database
from vision import BackendUnavailable, ModelCannotSee, VisionUnavailable, validate_host
from provenance import SourceChanged
from safe_output import atomic_output
import sqlite3

def interrupt(signum,frame):
    raise KeyboardInterrupt

def image_paths(root,extensions,output):
    allowed={e.lower() if e.startswith(".") else "."+e.lower() for e in extensions}
    def inventory_error(error):
        raise error

    for folder, directories, names in os.walk(root, followlinks=False, onerror=inventory_error):
        parent = Path(folder)
        if parent.resolve() != parent:
            raise ValueError(f"Inventory directory changed or resolves outside its selected path: {parent}")
        directories[:] = [
            name for name in directories
            if name != "cull_runs" and parent / name != output and not (parent / name).is_symlink()
        ]
        for name in names:
            path = parent / name
            if path.suffix.casefold() in allowed and stat.S_ISREG(path.lstat().st_mode):
                yield path


def staggered_results(culler,paths,guard=lambda:None,prefetch=True,telemetry=False):
    """One inference on caller thread; at most one next image prepared in a worker."""
    def prepare(path):
        with span("prepare",path,telemetry):
            value = culler.prepare_image(path)
        return value, time.monotonic_ns()
    def analyze(path,prepared):
        value, ready = prepared
        with span("analyze",path,telemetry):
            if telemetry:
                event("prepared_wait", duration_ms=(time.monotonic_ns() - ready) / 1e6)
            return culler.analyze_prepared(path,value)
    if not prefetch:
        for path in paths:
            guard()
            if telemetry:
                yield path,analyze(path,prepare(path))
            else:
                yield path,culler.process_image(path)
        return
    paths=iter(paths)
    pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="photo-prefetch")
    future=None
    try:
        path=next(paths,None)
        if path is not None:
            guard()
            future=pool.submit(prepare,path)
        while path is not None:
            with span("prefetch_wait", path, telemetry):
                prepared=future.result()
            next_path=next(paths,None)
            if next_path is not None:
                guard()
                future=pool.submit(prepare,next_path)
            else: future=None
            result=analyze(path,prepared)
            del prepared
            yield path,result
            path=next_path
    finally:
        if future is not None: future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--model",help="Explicit Ollama vision model; must match resumed archive")
    parser.add_argument("--runtime-host",help="Alternate loopback Ollama endpoint, verified against configured model digest and server version")
    parser.add_argument("--allow-remote", action="store_true", help="Allow the configured Ollama host to receive photo pixels off-device")
    parser.add_argument("--db",type=Path,default=DEFAULT_DB,help="People database")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--run-db",type=Path,help="Resume a specific analysis database")
    parser.add_argument("--eye-focus",action="store_true",help="Experimental native-resolution landmark eye crops in the existing focus pass")
    parser.add_argument("--no-result-cache",action="store_true",help="Recompute pending quality jobs without reading per-photo JSON cache entries")
    parser.add_argument("--telemetry",action="store_true",help="Record 100ms macmon samples and timestamped per-photo stages")
    parser.add_argument("--no-prefetch",action="store_true",help="Disable one-image CPU lookahead")
    parser.add_argument("--ignore-exif",action="store_true",help="Ignore capture settings for digitized film")
    parser.add_argument("--html-report",action="store_true",help="Opt in to a limited visual report")
    parser.add_argument("--report-thumbnails",action="store_true",help="Save thumbnails for the opt-in HTML report")
    parser.add_argument("--report-limit",type=int,default=1000,help="Maximum photos in optional report")
    parser.add_argument("--min-free-gib",type=float,default=10,help="Pause below this available disk space")
    a=parser.parse_args()
    a.folder=a.folder.expanduser().resolve()
    a.output=a.output.expanduser().resolve()
    try:
        a.db = database_path(a.db)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not a.folder.is_dir(): parser.error("Photo folder does not exist")
    if a.min_free_gib<1: parser.error("Minimum free space must be at least 1 GiB")
    if not 1<=a.report_limit<=5000: parser.error("Report limit must be 1–5000")
    if a.report_thumbnails and not a.html_report: parser.error("--report-thumbnails requires --html-report")
    logger = logging.getLogger()
    handler = None
    guard_paths=[a.output,a.db,Path.home()]
    if a.run_db: guard_paths.append(a.run_db)
    last_space_check = -float("inf")
    def guard(force=False):
        nonlocal last_space_check
        now = time.monotonic()
        if force or now - last_space_check >= 1:
            check_space(guard_paths, int(a.min_free_gib * 2**30))
            last_space_check = now
    store=None
    monitor=None
    try:
        signal.signal(signal.SIGTERM,interrupt)
        guard(force=True)
        cfg=Config.load()
        artifact_suffixes = {".log", ".jsonl", ".json", ".lock", ".db", ".sqlite", ".sqlite3", ".csv", ".html"}
        if {ext.casefold() for ext in cfg.normalized_extensions()} & artifact_suffixes:
            raise ValueError("Photo extensions overlap archive output types")
        inspect_database(a.db, "people")
        if a.run_db:
            distinct_databases(a.run_db, a.db)
            inspect_database(a.run_db, "archive")
        configured_host = validate_host(cfg.host, a.allow_remote)
        runtime_host = configured_host
        if a.runtime_host:
            if not a.model:
                parser.error("--runtime-host requires --model")
            validate_host(configured_host)
            runtime_host = validate_host(a.runtime_host)
        # Compatible per-photo cache entries share the checkpoint analysis identity.
        c=BatchCuller(cache_dir=cfg.resolved_cache_dir(),mode="accurate",max_workers=1,
            ollama_model=a.model or cfg.model_name,ollama_host=runtime_host,timeout=cfg.timeout_seconds,
            context_tokens=cfg.context_tokens,with_tags=True,verify_vision=True,
            ignore_capture_settings=a.ignore_exif,retain_session_results=False,write_cache=False,read_cache=not a.no_result_cache,
            sharp_evidence_vetoes_delete=cfg.sharp_evidence_vetoes_delete,eye_focus=a.eye_focus,people_db=a.db,
            allow_remote=a.allow_remote, runtime_equivalent_host=configured_host if a.runtime_host else None)
        identity = dict(folder=str(a.folder), analysis=c.analysis_identity,
                        extensions=sorted(cfg.extensions))
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
        dbpath = database_path(a.run_db or a.output / f"archive_v{ANALYSIS_VERSION}_{key}.sqlite3")
        distinct_databases(dbpath, a.db)
        guard_paths.append(dbpath)
        guard(force=True)
        store = ArchiveStore(dbpath, identity)
        c.stage_store = store
        print(f"CHECKPOINT {dbpath}", flush=True)
        with span("inventory", a.folder, a.telemetry):
            store.register(image_paths(a.folder, cfg.extensions, a.output), root=a.folder)
        a.output.mkdir(parents=True, exist_ok=True)
        log_path = a.output / f"archive_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        handler = BoundedLog(log_path, 20 * 1024 * 1024)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        print(f"ARCHIVE LOG {log_path}", flush=True)
        if a.telemetry:
            stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            monitor=HardwareMonitor(a.output/f"hardware_{stamp}.jsonl").start()
            print(f"HARDWARE {monitor.path} interval_ms=100",flush=True)
            event("monitor_start",interval_ms=100,hardware_path=str(monitor.path))
        total=store.total()
        if total==0: raise ValueError("No matching photos found")
        guard(force=True)
        with span("people_scan", a.folder, a.telemetry):
            face_status=scan(a.folder,a.db,guard=guard,progress_every=100,paths=store.active_paths(),total=total)
        if c.eye_geometry is not None:
            with c.eye_geometry.read_session():
                store.refresh_eye_jobs(c.eye_geometry, guard)
        retry_cutoff = store.retry_cutoff()
        counts=store.counts()
        done=total-counts.get("Pending",0)-counts.get("Failed",0)
        print(f"QUALITY START {done}/{total} previously completed",flush=True)
        consecutive_failures=0
        processed=0
        from contextlib import closing
        stream=staggered_results(c,store.pending(),guard,prefetch=not a.no_prefetch,telemetry=a.telemetry)
        with closing(stream):
            for path,r in stream:
                with span("commit", path, a.telemetry):
                    committed = store.put(r)
                if a.telemetry and committed:
                    event("photo_committed",filepath=str(path),processing_ms=r.processing_ms,decision=r.decision)
                processed+=1
                if r.decision=="Failed":
                    logger.warning("Failed: %s (%s)",path.name,"; ".join(r.issues))
                consecutive_failures = consecutive_failures + 1 if r.failure_kind == "backend" else 0
                if processed%25==0 or processed==1:
                    counts=store.counts()
                    print(f"QUALITY {total-counts.get('Pending',0)}/{total} {counts}",flush=True)
                if r.failure_kind in ("model", "tags_model") or consecutive_failures >= CONSECUTIVE_FAILURE_LIMIT:
                    print("STOPPED: Ollama backend or model changed; restart to retry.",flush=True)
                    break
            else:
                backend_stopped = False
                for result in store.pending_eyes(retry_cutoff):
                    guard()
                    try:
                        with span("eye_refresh", result.filepath, a.telemetry):
                            updated = c.retry_eye(result)
                    except SourceChanged:
                        store.put(result)
                        continue
                    except BackendUnavailable as exc:
                        logger.warning("Eye refresh paused: %s", exc)
                        backend_stopped = True
                        break
                    except (ValueError, OSError, RuntimeError) as exc:
                        logger.warning("Eye refresh still pending for %s: %s", result.filepath, exc)
                        continue
                    if updated is not None and updated.decision != "Failed":
                        store.put(updated)
                    elif updated is not None and updated.failure_kind in ("backend", "model"):
                        backend_stopped = True
                        break
                if not backend_stopped and not c.metadata_paused:
                    for result in store.pending_tags(retry_cutoff):
                        guard()
                        try:
                            with span("tag_retry", result.filepath, a.telemetry):
                                store.put(c.retry_tags(result), metadata_only=True)
                        except SourceChanged:
                            store.put(result)
                        except BackendUnavailable as e:
                            logger.warning("Metadata retries paused: %s", e)
                            break
        guard(force=True)
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        from focus_audit import enrich_store
        with span("focus_audit", a.folder, a.telemetry):
            newly_measured = enrich_store(store, a.db, guard)
        print(f"FOCUS AUDIT {newly_measured} newly measured photographs", flush=True)
        if cfg.grouping_enabled and not a.ignore_exif:
            from regroup_archive import repair_capture_times
            with span("capture_timestamp_repair", a.folder, a.telemetry):
                timestamp_summary = repair_capture_times(store, guard=guard)
            print(f"CAPTURE TIMESTAMPS {timestamp_summary}", flush=True)
        csv_path = a.output / f"quality_{stamp}.csv"
        with span("export", a.folder, a.telemetry):
            exported = write_csv(csv_path, store.export_results(cfg.grouping_enabled, cfg.burst_gap_seconds),
                                 exclusive=True)
        print(f"QUALITY CSV {csv_path}", flush=True)
        summary = store.archive_summary(exported)
        summary["face_scan_errors"] = bool(face_status)
        summary_path = csv_path.with_suffix(".json")
        with atomic_output(summary_path, ".json", expected=None) as handle:
            json.dump(summary, handle, indent=2)
        print(f"QUALITY SUMMARY {summary_path}", flush=True)
        if a.html_report:
            guard()
            report_path = generate_report(csv_path, workers=2, thumbnails=a.report_thumbnails,
                                          limit=a.report_limit, summary=summary, exclusive=True)
            print(f"QUALITY HTML {report_path}", flush=True)
        counts = store.counts()
        print(f"FINISHED {total-counts.get('Pending',0)}/{total} {counts} face_scan_errors={bool(face_status)}",flush=True)
        return int(bool(face_status or any(counts.get(key) for key in
                       ("Failed", "Pending", "Tags pending", "Eye geometry pending"))))
    except (KeyboardInterrupt, DiskLimit, OSError, ValueError, sqlite3.Error, VisionUnavailable, ModelCannotSee) as e:
        print(f"STOPPED: {e or 'interrupted'}; committed results retained.", flush=True)
        return 2
    finally:
        if monitor:
            monitor.stop()
            event("monitor_stop",samples=monitor.samples,error=monitor.error)
            print(f"HARDWARE STOP samples={monitor.samples} error={monitor.error}",flush=True)
        if store: store.close()
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()

if __name__=="__main__":
    raise SystemExit(main())
