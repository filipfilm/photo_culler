"""Filesystem identity shared by analysis, checkpoints and face geometry."""
from pathlib import Path


def source_fingerprint(path):
    entry = Path(path).stat()
    return ":".join(str(value) for value in (
        entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns,
    ))


def source_matches(path, expected):
    try:
        return expected is not None and source_fingerprint(path) == expected
    except OSError:
        return False


class SourceChanged(ValueError):
    """The source version changed while it was being processed."""
