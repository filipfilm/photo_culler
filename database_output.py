"""Recognize SQLite roles before opening an existing path for writing."""
from contextlib import closing, contextmanager
import os
import fcntl
from pathlib import Path
import sqlite3

try:
    from .safe_output import directory_writer, regular_output, reject_alias, sync_directory
except ImportError:
    from safe_output import directory_writer, regular_output, reject_alias, sync_directory


ROLE_IDS = {"archive": 0x50434152, "people": 0x5043504C}
LEGACY = {
    "archive": {
        "metadata": {"key", "value"},
        "jobs": {"path", "name", "size", "mtime", "active", "result", "decision", "capture_time"},
    },
    "people": {
        "photos": {"id", "path", "mtime", "size", "version"},
        "groups": {"id", "label"},
        "faces": {"id", "photo_id", "group_id", "box", "score", "feature", "thumb", "eye_detail", "confirmed_name"},
    },
}


def database_path(path):
    path = Path(path).expanduser()
    if path.suffix.casefold() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError(f"Expected a SQLite output path: {path}")
    # Resolve the parent, but retain the final component so lstat sees a symlink.
    return path.parent.resolve() / path.name


def distinct_databases(first, second):
    first, second = database_path(first), database_path(second)
    if first.parent == second.parent and first.name.casefold() == second.name.casefold():
        raise ValueError("Archive and People must use distinct database paths")
    reject_alias(first, second)


def _companions(path, existing):
    signatures = {
        "-wal": (b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83"),
        "-shm": ((3007000).to_bytes(4, "little"), (3007000).to_bytes(4, "big")),
        "-journal": (b"\xd9\xd5\x05\xf9",),
    }
    for suffix, valid in signatures.items():
        name = path.with_name(path.name + suffix)
        info = regular_output(name)
        if info is None:
            continue
        if not existing:
            raise ValueError(f"Unexpected SQLite companion for new database: {name}")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            magic = handle.read(4)
        # SQLite can create a zero-length WAL or an uninitialized journal/index.
        if magic not in valid and magic not in (b"", b"\0" * 4):
            raise ValueError(f"Unrecognized SQLite companion: {name}")


def inspect_database(path, role, identity=None):
    path = database_path(path)
    existing = regular_output(path)
    _companions(path, existing)
    if existing is None:
        return None
    if existing.st_size == 0:
        raise ValueError(f"Unrecognized {role} database: {path}")
    try:
        # Role discovery must not cause SQLite to create/update a WAL or SHM.
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            tables = {name for (name,) in db.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )}
            if application_id not in (0, ROLE_IDS[role]) or any(
                table not in tables or not columns.issubset(
                    {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                )
                for table, columns in LEGACY[role].items()
            ):
                raise ValueError(f"Unrecognized {role} database: {path}")
            if role == "archive":
                saved = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
                if saved is None or (identity is not None and saved[0] != identity):
                    raise ValueError("Archive provenance differs or is unverified. Choose a new --run-db.")
    except sqlite3.Error as exc:
        raise ValueError(f"Could not validate {role} database: {path}") from exc
    return existing


def open_reader(path, role):
    path = database_path(path)
    if inspect_database(path, role) is None:
        raise FileNotFoundError(path)
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)



@contextmanager
def initialize_database(path, role, *, identity=None, exclusive=False):
    """Keep cooperating openers out during role checking and initialization."""
    path = database_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with directory_writer(path) as directory:
        existing = inspect_database(path, role, identity)
        if existing is None:
            fd = os.open(path.name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=directory)
            os.close(fd)
            sync_directory(directory)
        lease = None
        db = None
        try:
            if exclusive:
                lock = path.with_name(path.name + ".lock")
                previous = regular_output(lock)
                if previous is None:
                    lease = os.open(lock.name, os.O_CREAT | os.O_EXCL | os.O_RDONLY | os.O_NOFOLLOW,
                                    0o600, dir_fd=directory)
                else:
                    if previous.st_size:
                        raise ValueError(f"Unrecognized archive lock: {lock}")
                    lease = os.open(lock.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                    opened = os.fstat(lease)
                    if (opened.st_dev, opened.st_ino) != (previous.st_dev, previous.st_ino):
                        raise ValueError(f"Archive lock changed while opening: {lock}")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"Archive database is already in use: {path}") from exc
            db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=30)
            yield db, lease
        except BaseException:
            if db is not None:
                db.close()
            if lease is not None:
                os.close(lease)
            raise
