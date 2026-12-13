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

from people import scan, DEFAULT_DB, Catalogue
from batch import BatchCuller, ANALYSIS_VERSION, CONSECUTIVE_FAILURE_LIMIT
from config import Config
from cli import write_csv
from report import generate_report
from archive_store import ArchiveStore, DiskLimit, check_space

def interrupt(signum,frame):
    raise KeyboardInterrupt

def image_paths(root,extensions,output):
    allowed={e.lower() if e.startswith(".") else "."+e.lower() for e in extensions}
    for p in root.rglob("*"):
        if p.suffix.lower() not in allowed or not p.is_file(): continue
        if "cull_runs" in p.relative_to(root).parts: continue
        if output!=root and output in p.resolve().parents: continue
        yield p

def staggered_results(culler,paths,guard=lambda:None,prefetch=True):
    """One inference on caller thread; at most one next image prepared in a worker."""
    if not prefetch:
        for path in paths:
            guard()
            yield path,culler.process_image(path)
        return
    paths=iter(paths)
    pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="photo-prefetch")
    future=None
    try:
        path=next(paths,None)
        if path is not None:
            guard()
            future=pool.submit(culler.prepare_image,path)
        while path is not None:
            prepared=future.result()
            next_path=next(paths,None)
            if next_path is not None:
                guard()
                future=pool.submit(culler.prepare_image,next_path)
            else: future=None
            result=culler.analyze_prepared(path,prepared)
            del prepared
            yield path,result
            path=next_path
    finally:
        if future is not None: future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--db",type=Path,default=DEFAULT_DB,help="People database")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--run-db",type=Path,help="Resume a specific analysis database")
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
    try:
        signal.signal(signal.SIGTERM,interrupt)
        guard()
        cfg=Config.load()
        # The model check runs before starting the archive. Existing per-image JSON is
        # read for compatibility; new results are committed once to the database.
        c=BatchCuller(cache_dir=cfg.resolved_cache_dir(),mode="accurate",max_workers=1,
            ollama_model=cfg.model_name,ollama_host=cfg.host,timeout=cfg.timeout_seconds,
            context_tokens=cfg.context_tokens,with_tags=True,verify_vision=True,
            ignore_capture_settings=a.ignore_exif,retain_session_results=False,write_cache=False,
            sharp_evidence_vetoes_delete=cfg.sharp_evidence_vetoes_delete)
        identity=dict(folder=str(a.folder),version=ANALYSIS_VERSION,model=c.ollama_model,
            host=cfg.host,context=cfg.context_tokens,ignore_exif=a.ignore_exif,
            extensions=sorted(cfg.extensions),sharp_veto=cfg.sharp_evidence_vetoes_delete)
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
        counts=store.counts()
        done=total-counts.get("Pending",0)-counts.get("Failed",0)
        print(f"QUALITY START {done}/{total} previously completed",flush=True)
        consecutive_failures=0
        processed=0
        from contextlib import closing
        stream=staggered_results(c,store.pending(),guard,prefetch=not a.no_prefetch)
        with closing(stream):
            for path,r in stream:
                if r.decision!="Failed" and not r.metrics.description:
                    r.decision="Failed"
                    r.issues.append("Missing description; retry on resume")
                store.put(r)
                processed+=1
                if r.decision=="Failed":
                    consecutive_failures+=1
                    logger.warning("Failed: %s (%s)",path.name,"; ".join(r.issues))
                else: consecutive_failures=0
                if processed%25==0 or processed==1:
                    counts=store.counts()
                    print(f"QUALITY {total-counts.get('Pending',0)}/{total} {counts}",flush=True)
                if consecutive_failures>=CONSECUTIVE_FAILURE_LIMIT:
                    print("STOPPED: consecutive analysis failures; restart to retry.",flush=True)
                    break
        guard()
        counts=store.counts()
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        csv_path=a.output/f"quality_{stamp}.csv"
        write_csv(csv_path,store.export_results(cfg.grouping_enabled,cfg.burst_gap_seconds))
        print(f"QUALITY CSV {csv_path}",flush=True)
        if a.html_report:
            guard()
            print(f"QUALITY HTML {generate_report(csv_path,workers=2,thumbnails=a.report_thumbnails,limit=a.report_limit)}",flush=True)
        print(f"FINISHED {total-counts.get('Pending',0)}/{total} {counts} face_scan_errors={bool(face_status)}",flush=True)
        return int(bool(face_status or counts.get("Failed",0) or counts.get("Pending",0)))
    except (KeyboardInterrupt,DiskLimit) as e:
        print(f"STOPPED: {e or 'interrupted'}; committed results retained. Resume using the same arguments.",flush=True)
        return 2
    finally:
        if store: store.close()
        if lock: lock.close()
        logger.removeHandler(handler)
        handler.close()

if __name__=="__main__":
    raise SystemExit(main())
