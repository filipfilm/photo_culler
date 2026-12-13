"""Offline synthetic comparison against local checkpoint 3512f34.

Uses generated pixels, SQLite rows and a dummy photo token in a temporary folder.
There is no model traffic and no reference to a photo archive or default cache.
"""
import argparse
import json
from pathlib import Path
import platform
import sqlite3
import statistics
import subprocess
from tempfile import TemporaryDirectory
import time
from types import ModuleType

import numpy as np
from PIL import Image

from archive_store import ArchiveStore
from focus_peaking import measure
from grouping import compute_phash
from provenance import source_fingerprint
from vision import OllamaVisionAnalyzer
from blur_detector import BlurDetector
from exposure import ExposureMeter
from people import Catalogue, unit

CHECKPOINT = "3512f34"
REPOSITORY = Path(__file__).resolve().parent


def previous_module(file):
    source = subprocess.check_output(["git", "show", f"{CHECKPOINT}:{file}"], cwd=REPOSITORY)
    module = ModuleType("previous_" + Path(file).stem)
    exec(compile(source, f"{CHECKPOINT}:{file}", "exec"), module.__dict__)
    return module


def analyzer(cls, blur, exposure):
    instance = object.__new__(cls)
    instance.blur_detector = blur()
    instance.exposure_meter = exposure()
    return instance


def compare(before, after, iterations):
    # Warm codecs and OpenCV, and verify identical returned evidence.
    expected = before()
    if expected != after():
        raise ValueError("Evidence differs from the checkpoint")
    samples = [[], []]
    for index in range(iterations):
        for slot in ([0, 1] if index % 2 == 0 else [1, 0]):
            started = time.perf_counter()
            value = (before, after)[slot]()
            samples[slot].append((time.perf_counter() - started) * 1000)
            if value != expected:
                raise ValueError("Evidence varied between benchmark iterations")
    return {"checkpoint_median_ms": round(statistics.median(samples[0]), 3),
            "current_median_ms": round(statistics.median(samples[1]), 3),
            "iterations_each": iterations, "evidence_equal": True}


def pixel_phases(iterations):
    old_vision = previous_module("vision.py").OllamaVisionAnalyzer
    old_blur = previous_module("blur_detector.py").BlurDetector
    old_exposure = previous_module("exposure.py").ExposureMeter
    old_peaking = previous_module("focus_peaking.py").measure
    before = analyzer(old_vision, old_blur, old_exposure)
    after = analyzer(OllamaVisionAnalyzer, BlurDetector, ExposureMeter)
    rng = np.random.default_rng(3512)
    image = Image.fromarray(rng.integers(10, 245, (3456, 5184, 3), dtype=np.uint8))
    box = [80, 80, 960, 960]
    details = [[x, y, x + 150, y + 180] for x in (100, 280, 460, 640) for y in (100, 320, 540)]

    def current_prepare():
        gray = image.convert("L")
        return compute_phash(gray), after.prepare_visual(image, gray=gray)

    return {
        "pixels": list(image.size),
        "visual_preparation": compare(
            lambda: (compute_phash(image), before.prepare_visual(image)), current_prepare, iterations),
        "unchanged_size_rgb_jpeg": compare(lambda: before._encode(image, 0), lambda: after._encode(image, 0),
                                           iterations),
        "focus_audit_12_detail_regions": compare(
            lambda: old_peaking(image, box, details, 12),
            lambda: measure(image, box, details, 12), iterations),
    }


def query_phases(iterations):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE jobs (path TEXT PRIMARY KEY, name TEXT, capture_time TEXT, decision TEXT,
            active INTEGER, attempt_order INTEGER, eye_pending INTEGER, result TEXT);
        CREATE INDEX job_order ON jobs(active,capture_time,name,path);
        CREATE INDEX job_pending ON jobs(active,decision,path);
        WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<100000)
        INSERT INTO jobs SELECT printf('/fixture/%06d.jpg',i), printf('%06d.jpg',i),
            CASE WHEN i%4<>0 THEN datetime('2024-01-01',i || ' seconds') END,
            'Keep', 1, i, i%1000=0, '{}' FROM n;
        ANALYZE;
    """)
    export = """SELECT path,result FROM jobs WHERE active=1 AND result IS NOT NULL AND decision<>'Failed'
                ORDER BY capture_time IS NULL,capture_time,name,path LIMIT 5000"""
    eye = """SELECT path,result FROM jobs WHERE active=1 AND eye_pending=1 AND attempt_order<100001
             AND path>'' ORDER BY path LIMIT 128"""

    def publish_new_indexes():
        db.executescript("""
            DROP INDEX job_order;
            CREATE INDEX job_export_order ON jobs(active,(capture_time IS NULL),capture_time,name,path)
                WHERE result IS NOT NULL;
            CREATE INDEX job_eye_pending ON jobs(active,eye_pending,path);
            ANALYZE;
        """)

    def sample():
        data = {}
        for name, query in (("ordered_export_first_5000", export), ("eye_pending_0_1_percent", eye)):
            plan, elapsed = db.execute("EXPLAIN QUERY PLAN " + query).fetchall(), []
            expected = db.execute(query).fetchall()
            for _ in range(iterations):
                started = time.perf_counter()
                rows = db.execute(query).fetchall()
                elapsed.append((time.perf_counter() - started) * 1000)
                assert rows == expected
            data[name] = (
                {"plan": [row[3] for row in plan], "median_ms": round(statistics.median(elapsed), 3),
                 "rows": len(expected)}, expected,
            )
        return data

    before = sample()
    publish_new_indexes()
    after = sample()
    assert all(before[name][1] == after[name][1] for name in before)
    db.close()
    return {"synthetic_rows": 100000, "iterations_each": iterations,
            **{name: {"checkpoint": old[0], "current": after[name][0], "rows_equal": True}
               for name, old in before.items()}}


def people_replacement_phase(iterations):
    groups = 5000
    with TemporaryDirectory(prefix="photoculler-people-bench-") as directory:
        cat = Catalogue(Path(directory) / "people.sqlite3")
        try:
            rng = np.random.default_rng(42)
            vectors = [unit(vector).tobytes() for vector in rng.normal(size=(groups + 3, 128))]
            with cat.db:
                cat.db.executemany("INSERT INTO groups(id) VALUES(?)",
                                   [(i,) for i in range(1, groups + 1)])
                cat.db.executemany("INSERT INTO photos(id,path,mtime,size,version) VALUES(?,?,0,0,'fixture')",
                                   [(i, f"/synthetic/{i}.jpg") for i in range(1, groups + 4)])
                cat.db.executemany("""INSERT INTO faces(photo_id,group_id,box,score,feature,thumb)
                    VALUES(?,?,'[]',1,?,X'')""",
                    [(i, min(i, groups), v) for i, v in enumerate(vectors, 1)])
            cat.reload()

            def state():
                index = cat._indices[groups]
                return cat.counts[index], cat._sums[index].tobytes(), cat._matrix[index].tobytes()

            def full_reload():
                cat.reload()
                return state()

            def one_affected_group():
                cat._recount_group(groups)
                return state()

            result = compare(full_reload, one_affected_group, iterations)
            return {"groups": groups, "affected_groups": 1, "affected_faces": 4,
                    "scope": "index maintenance only; exact nearest-centroid search excluded", **result}
        finally:
            cat.db.close()


def checkpoint_phase():
    with TemporaryDirectory(prefix="photoculler-audit-bench-") as directory:
        root = Path(directory)
        token = root / "synthetic.jpg"
        token.touch()
        store = ArchiveStore(root / "bench.sqlite3", {"benchmark": True})
        try:
            store.register([token])
            fingerprint = source_fingerprint(token)
            elapsed = []
            for index in range(120):
                key = str(index)
                started = time.perf_counter()
                store.save_stage(token, fingerprint, "overview", key, '{"synthetic":true}')
                elapsed.append((time.perf_counter() - started) * 1000)
                assert store.load_stage(token, fingerprint, "overview", key) == '{"synthetic":true}'
            return {"full_wal_commits": len(elapsed), "median_ms": round(statistics.median(elapsed), 3),
                    "p95_ms": round(sorted(elapsed)[113], 3),
                    "scope": "one synthetic row, same slot overwritten, warm temporary filesystem"}
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.iterations <= 30:
        parser.error("--iterations must be 1–30")
    print(json.dumps({
        "reference": CHECKPOINT, "machine": platform.machine(), "os": platform.platform(),
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "pixel_phases": pixel_phases(args.iterations), "queries": query_phases(args.iterations),
        "people_replacement_bookkeeping": people_replacement_phase(args.iterations),
        "checkpoint_commit": checkpoint_phase(),
    }, indent=2))


if __name__ == "__main__":
    main()
