"""Checked publication and writer coordination for PhotoCuller outputs."""
from contextlib import contextmanager
import ctypes
import errno
import fcntl
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
import secrets


def regular_output(path, *, directory=None):
    try:
        entry = (Path(path).lstat() if directory is None else
                 os.stat(Path(path).name, dir_fd=directory, follow_symlinks=False))
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise ValueError(f"Output must be a regular file with one directory link: {path}")
    return entry


def output_state(path, suffix, *, directory=None):
    if Path(path).suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} output: {path}")
    return regular_output(path, directory=directory)


def reject_alias(path, source):
    path, source = Path(path), Path(source)
    if path.resolve() == source.resolve():
        raise ValueError(f"Output aliases an input: {path}")
    try:
        if path.samefile(source):
            raise ValueError(f"Output aliases an input: {path}")
    except FileNotFoundError:
        pass


@contextmanager
def directory_writer(path, *, nonblocking=False):
    """Lock the parent directory inode, including case aliases, without a lock file."""
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield fd
    finally:
        os.close(fd)


def sync_directory(fd):
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise
        logging.getLogger(__name__).warning("Directory fsync unavailable on output filesystem")


def _version(entry):
    return None if entry is None else (
        entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns
    )


def _copy_metadata(source, destination):
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        copy = libc.fcopyfile
        copy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        # Darwin COPYFILE_METADATA includes ACL, stat fields and extended attributes.
        if copy(source, destination, None, 7) != 0:
            raise OSError(ctypes.get_errno(), "Could not preserve output metadata")
    else:
        info = os.fstat(source)
        target = os.fstat(destination)
        if (info.st_uid, info.st_gid) != (target.st_uid, target.st_gid):
            os.fchown(destination, info.st_uid, info.st_gid)
        os.fchmod(destination, stat.S_IMODE(info.st_mode))
        if hasattr(os, "listxattr"):
            for name in os.listxattr(source):
                os.setxattr(destination, name, os.getxattr(source, name))


def _exchange(directory, temporary, name):
    """Exchange names together when supported, retaining the actual displaced file."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        exchange = getattr(libc, "renameatx_np", None)
    else:
        exchange = getattr(libc, "renameat2", None)
    if exchange is None:
        return False
    exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if exchange(directory, os.fsencode(temporary), directory, os.fsencode(name), 2) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
        return False
    raise OSError(error, os.strerror(error), name)


def _assert_current(path, suffix, expected, directory):
    if _version(output_state(path, suffix, directory=directory)) != _version(expected):
        raise ValueError(f"Output changed while being prepared: {path}")


def _open_stage(directory, prefix):
    name = prefix + secrets.token_hex(16)
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    return name, fd


def _snapshot(path, directory, expected):
    temporary, fd = _open_stage(directory, ".photoculler-recovery-")
    try:
        with os.fdopen(fd, "wb") as copy:
            source = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(source, "rb") as prior:
                if _version(os.fstat(prior.fileno())) != _version(expected):
                    raise ValueError(f"Output changed before recovery copy: {path}")
                shutil.copyfileobj(prior, copy)
                copy.flush()
                if _version(os.fstat(prior.fileno())) != _version(expected):
                    raise ValueError(f"Output changed during recovery copy: {path}")
                _copy_metadata(prior.fileno(), copy.fileno())
                os.fsync(copy.fileno())
    except BaseException:
        os.unlink(temporary, dir_fd=directory)
        raise
    sync_directory(directory)



@contextmanager
def atomic_output(path, suffix, *, expected, binary=False, validate=None, directory=None,
                  recover=False):
    """Publish a complete file. An existing-file update is not compare-and-swap."""
    path = Path(path)
    if directory is None:
        with directory_writer(path) as locked:
            with atomic_output(path, suffix, expected=expected, binary=binary, validate=validate,
                               directory=locked, recover=recover) as handle:
                yield handle
        return

    temporary = None
    try:
        _assert_current(path, suffix, expected, directory)
        options = {} if binary else {"encoding": "utf-8", "newline": ""}
        prefix = ".photoculler-displaced-" if recover and expected is not None else ".photoculler-"
        temporary, fd = _open_stage(directory, prefix)
        with os.fdopen(fd, "wb" if binary else "w", **options) as handle:
            yield handle
            handle.flush()
            if expected is not None:
                source = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                try:
                    if _version(os.fstat(source)) != _version(expected):
                        raise ValueError(f"Output changed while being prepared: {path}")
                    _copy_metadata(source, handle.fileno())
                    os.utime(handle.fileno(), None)
                finally:
                    os.close(source)
            os.fsync(handle.fileno())

        _assert_current(path, suffix, expected, directory)
        if validate is not None:
            validate()
        _assert_current(path, suffix, expected, directory)
        if expected is None:
            # Linking into an absent name is exclusive even against external editors.
            os.link(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        elif recover and _exchange(directory, temporary, path.name):
            displaced = temporary
            temporary = None
            sync_directory(directory)
            prior = os.stat(displaced, dir_fd=directory, follow_symlinks=False)
            if (not stat.S_ISREG(prior.st_mode) or prior.st_nlink != 1
                    or _version(prior)[:4] != _version(expected)[:4]):
                raise ValueError(f"Concurrent output edit was displaced during publication: "
                                 f"{path}; recover it from {path.parent / displaced}")
        else:
            if recover:
                # The fallback retains a synced snapshot, but cannot capture a late
                # external rename between the last check and replacement.
                _snapshot(path, directory, expected)
                _assert_current(path, suffix, expected, directory)
                if validate is not None:
                    validate()
                _assert_current(path, suffix, expected, directory)
            os.replace(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=directory)
    sync_directory(directory)


def exclusive_log(path):
    """Open one new per-run log without following or replacing an existing entry."""
    output_state(path, Path(path).suffix)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


def rename_directory(staged, destination, directory, *, existing):
    source_fd = os.open(Path(staged).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameatx_np
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        flag = 2 if existing else 4  # Darwin RENAME_SWAP or RENAME_EXCL
        if rename(source_fd, os.fsencode(Path(staged).name), directory,
                  os.fsencode(Path(destination).name), flag) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), destination)
        sync_directory(source_fd)
        sync_directory(directory)
    finally:
        os.close(source_fd)
