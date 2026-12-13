"""Atomic publication for PhotoCuller-owned output types."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat
import tempfile


def output_state(path, suffix):
    path = Path(path)
    if path.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} output: {path}")
    try:
        entry = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(f"Output must be a regular file with one directory link: {path}")
    return entry


def reject_alias(path, source):
    if path.resolve() == source.resolve():
        raise ValueError(f"Output aliases an input: {path}")
    try:
        if path.samefile(source):
            raise ValueError(f"Output aliases an input: {path}")
    except FileNotFoundError:
        pass


def _version(entry):
    return None if entry is None else (entry.st_dev, entry.st_ino, entry.st_ctime_ns)


@contextmanager
def atomic_output(path, suffix, *, expected, binary=False, validate=None):
    """Publish a complete file and detect changes since the caller read its destination."""
    path = Path(path)
    temporary = None
    try:
        options = {} if binary else {"encoding": "utf-8", "newline": ""}
        with tempfile.NamedTemporaryFile(
            mode="wb" if binary else "w", dir=path.parent, prefix=".photoculler-",
            delete=False, **options,
        ) as handle:
            temporary = handle.name
            if expected is not None:
                os.fchmod(handle.fileno(), stat.S_IMODE(expected.st_mode) & 0o777)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        if _version(output_state(path, suffix)) != _version(expected):
            raise ValueError(f"Output changed while being prepared: {path}")
        if validate is not None:
            validate()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)
