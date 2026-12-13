"""Resumable, disk-backed read-only archive scan. No originals or sidecars are written."""
from pathlib import Path
import argparse
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
import signal
import fcntl
from concurrent.futures import ThreadPoolExecutor

from people import scan, DEFAULT_DB
from batch import BatchCuller, ANALYSIS_VERSION, CONSECUTIVE_FAILURE_LIMIT
from config import Config
from cli import write_csv
from report import generate_report
from archive_store import ArchiveStore, DiskLimit, check_space
from telemetry import HardwareMonitor, span, event
from vision import BackendUnavailable, validate_host
from provenance import SourceChanged, source_matches

def interrupt(signum,frame):
    raise KeyboardInterrupt

def image_paths(root,extensions,output):
    allowed={e.lower() if e.startswith(".") else "."+e.lower() for e in extensions}
    for p in root.rglob("*"):
        if p.suffix.lower() not in allowed or not p.is_file(): continue
        if "cull_runs" in p.relative_to(root).parts: continue
        if output!=root and output in p.resolve().parents: continue
        yield p

def staggered_results(culler,paths,guard=lambda:None,prefetch=True,telemetry=False):
    """One inference on caller thread; at most one next image prepared in a worker."""
    def prepare(path):
        with span("prepare",path,telemetry):
            return culler.prepare_image(path)
    def analyze(path,prepared):
        with span("analyze",path,telemetry):
            return culler.analyze_prepared(path,prepared)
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
    a.db=a.db.expanduser().resolve()
    if not a.folder.is_dir(): parser.error("Photo folder does not exist")
    if a.min_free_gib<1: parser.error("Minimum free space must be at least 1 GiB")
    if not 1<=a.report_limit<=5000: parser.error("Report limit must be 1–5000")
    if a.report_thumbnails and not a.html_report: parser.error("--report-thumbnails requires --html-report")
    a.output.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger()
    logger.setLevel(logging.INFO)
    handler=RotatingFileHandler(a.output/"archive.log",maxBytes=5*1024*1024,backupCount=3,encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    guard_paths=[a.output,a.db,Path.home()]
    if a.run_db: guard_paths.append(a.run_db)
    def guard():
        check_space(guard_paths,int(a.min_free_gib*2**30))
    store=None
    lock=None
    monitor=None
    try:
        signal.signal(signal.SIGTERM,interrupt)
        guard()
        cfg=Config.load()
        configured_host = validate_host(cfg.host, a.allow_remote)
        runtime_host = configured_host
        if a.runtime_host:
            if not a.model:
                parser.error("--runtime-host requires --model")
            validate_host(configured_host)
            runtime_host = validate_host(a.runtime_host)
        if a.telemetry:
            stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            monitor=HardwareMonitor(a.output/f"hardware_{stamp}.jsonl").start()
            print(f"HARDWARE {monitor.path} interval_ms=100",flush=True)
            event("monitor_start",interval_ms=100,hardware_path=str(monitor.path))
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
        dbpath=(a.run_db or a.output/f"archive_v{ANALYSIS_VERSION}_{key}.sqlite3").expanduser().resolve()
        dbpath.parent.mkdir(parents=True,exist_ok=True)
        guard_paths.append(dbpath)
        lock=open(str(dbpath)+".lock","a")
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("This archive database is already in use.")
        store=ArchiveStore(dbpath,identity)
        print(f"CHECKPOINT {dbpath}",flush=True)
        store.register(image_paths(a.folder,cfg.extensions,a.output))
        total=store.total()
        if total==0: raise ValueError("No matching photos found")
        guard()
        face_status=scan(a.folder,a.db,guard=guard,progress_every=100,paths=store.active_paths(),total=total)
        if c.eye_geometry is not None:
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
                if r.failure_kind == "model" or consecutive_failures >= CONSECUTIVE_FAILURE_LIMIT:
                    print("STOPPED: Ollama backend or model changed; restart to retry.",flush=True)
                    break
            else:
                backend_stopped = False
                for result in store.pending_eyes(retry_cutoff):
                    guard()
                    try:
                        updated = c.retry_eye(result)
                    except SourceChanged:
                        store.put(result)
                        continue
                    if updated is not None and updated.decision != "Failed":
                        store.put(updated)
                    elif updated is not None and updated.failure_kind in ("backend", "model"):
                        backend_stopped = True
                        break
                if not backend_stopped:
                    for result in store.pending_tags(retry_cutoff):
                        guard()
                        try:
                            store.put(c.retry_tags(result), metadata_only=True)
                        except SourceChanged:
                            store.put(result)
                        except BackendUnavailable as e:
                            logger.warning("Metadata retries paused: %s", e)
                            break
        guard()
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        from focus_audit import enrich_store
        print(f"FOCUS AUDIT {enrich_store(store,a.db,guard)} newly measured photographs",flush=True)
        csv_path=a.output/f"quality_{stamp}.csv"
        def current_exports():
            for result in store.export_results(cfg.grouping_enabled, cfg.burst_gap_seconds):
                if source_matches(result.filepath, result.source_fingerprint):
                    yield result
                else:
                    store.put(result)
        write_csv(csv_path, current_exports())
        print(f"QUALITY CSV {csv_path}",flush=True)
        if a.html_report:
            guard()
            print(f"QUALITY HTML {generate_report(csv_path,workers=2,thumbnails=a.report_thumbnails,limit=a.report_limit)}",flush=True)
        counts = store.counts()
        print(f"FINISHED {total-counts.get('Pending',0)}/{total} {counts} face_scan_errors={bool(face_status)}",flush=True)
        return int(bool(face_status or any(counts.get(key) for key in
                       ("Failed", "Pending", "Tags pending", "Eye geometry pending"))))
    except (KeyboardInterrupt,DiskLimit) as e:
        print(f"STOPPED: {e or 'interrupted'}; committed results retained. Resume using the same arguments.",flush=True)
        return 2
    finally:
        if monitor:
            monitor.stop()
            event("monitor_stop",samples=monitor.samples,error=monitor.error)
            print(f"HARDWARE STOP samples={monitor.samples} error={monitor.error}",flush=True)
        if store: store.close()
        if lock: lock.close()
        logger.removeHandler(handler)
        handler.close()

if __name__=="__main__":
    raise SystemExit(main())
