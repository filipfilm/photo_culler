import json
import logging
from pathlib import Path
import tempfile
from telemetry import HardwareMonitor, span, photo, enabled, event

def test_span_labels_and_restores_context(caplog):
    with caplog.at_level(logging.INFO):
        with span("analyze",Path("test.NEF"),True):
            assert photo.get()=="test.NEF"
            assert enabled.get()
            event("request_start",stage="focus",request_id=1)
    assert photo.get() is None
    assert not enabled.get()
    rows=[json.loads(r.message.split("TRACE ",1)[1]) for r in caplog.records]
    assert [r["event"] for r in rows]==["analyze_start","request_start","analyze_end"]
    assert all(r["photo"]=="test.NEF" for r in rows)
    assert rows[-1]["duration_ms"]>=0
    assert rows[0]["epoch_ns"]<=rows[-1]["epoch_ns"]

def test_compact_sample():
    r=HardwareMonitor.compact({"timestamp":"2026-12-13T10:00:00+00:00","gpu_freq_mhz":1234,"gpu_power":12,"cpu_cores":[1,2],"temp":{"gpu_temp_avg":70}})
    assert r["gpu_freq_mhz"]==1234
    assert r["temp"]["gpu_temp_avg"]==70
    assert "cpu_cores" not in r

def test_disabled_span_no_events(caplog):
    with caplog.at_level(logging.INFO):
        with span("prepare","test.NEF",False):
            assert not enabled.get()
    assert not caplog.records
