"""Optional archive telemetry. Read-only hardware sampling, bounded local logs."""
import contextvars
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import shutil
import subprocess
import threading
import time

try:
    from .safe_output import exclusive_log
except ImportError:
    from safe_output import exclusive_log

photo = contextvars.ContextVar("telemetry_photo", default=None)
enabled = contextvars.ContextVar("telemetry_enabled", default=False)


def event(kind, **fields):
    logging.getLogger("telemetry").info("TRACE %s", json.dumps(
        dict(event=kind, epoch_ns=time.time_ns(), photo=photo.get(), **fields),
        separators=(",", ":")))


@contextmanager
def span(kind, path, active=False):
    if not active:
        yield
        return
    token = photo.set(str(path))
    flag = enabled.set(True)
    started = time.monotonic_ns()
    try:
        event(kind+"_start")
        yield
    finally:
        event(kind+"_end", duration_ms=(time.monotonic_ns()-started)/1e6)
        enabled.reset(flag)
        photo.reset(token)


@contextmanager
def phase(kind, **fields):
    if not enabled.get():
        yield
        return
    started = time.monotonic_ns()
    try:
        yield
    finally:
        event(kind, duration_ms=(time.monotonic_ns() - started) / 1e6, **fields)


class BoundedLog(logging.StreamHandler):
    def __init__(self, path, limit):
        super().__init__(exclusive_log(path))
        self.remaining = limit
        self.limit_reached = False

    def emit(self, record):
        try:
            message = self.format(record) + self.terminator
            self.remaining -= len(message.encode("utf-8"))
            if self.remaining >= 0:
                self.stream.write(message)
                self.flush()
            elif not self.limit_reached:
                self.stream.write("PhotoCuller log size limit reached; further records omitted.\n")
                self.flush()
                self.limit_reached = True
        except Exception:
            self.handleError(record)

    def close(self):
        try:
            self.stream.close()
        finally:
            super().close()



class HardwareMonitor:
    """Sample macmon every 100ms; retain compact timestamped JSONL, not full core dumps."""
    def __init__(self, path, interval=100, executable=None):
        self.path = Path(path)
        self.interval = interval
        self.executable = executable or shutil.which("macmon") or "/opt/homebrew/bin/macmon"
        self.process = None
        self.thread = None
        self.error = None
        self.samples = 0
        self.stopping = False
        self.handler = BoundedLog(self.path, 64 * 1024 * 1024)
        self.handler.setFormatter(logging.Formatter("%(message)s"))

    @staticmethod
    def compact(row):
        return {k: row.get(k) for k in (
            "timestamp", "gpu_freq_mhz", "gpu_active_ratio", "gpu_power",
            "cpu_power", "ecpu_freq_mhz", "pcpu_freq_mhz", "cpu_active_ratio",
            "gpu_mem_alloc", "gpu_mem_in_use", "chip_power", "dc_in_power",
            "temp", "fans", "memory")}

    def start(self):
        try:
            self.process = subprocess.Popen(
                [self.executable, "pipe", "-i", str(self.interval), "-s", "0"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                bufsize=1)
            self.thread = threading.Thread(target=self._read, name="macmon-sampler", daemon=True)
            self.thread.start()
        except BaseException:
            self.stop()
            raise
        return self

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    row = self.compact(json.loads(line))
                    if not row["timestamp"]:
                        continue
                    self.handler.handle(logging.LogRecord(
                        "hardware", logging.INFO, "", 0,
                        json.dumps(row, separators=(",", ":")), (), None))
                    if self.handler.limit_reached:
                        self.error = "Hardware log size limit reached"
                        return
                    self.samples += 1
                except (ValueError, TypeError, KeyError) as exc:
                    self.error = str(exc)
            if not self.stopping:
                self.error = f"macmon stopped unexpectedly (exit {self.process.poll()})"
        except Exception as exc:
            self.error = str(exc)

    def stop(self):
        self.stopping = True
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.thread is not None:
                self.thread.join(timeout=5)
            if self.process.stdout:
                self.process.stdout.close()
        self.handler.close()
