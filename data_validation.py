"""Bounded JSON parsing for data exchanged with models and stored on disk."""
import json
import math
import os
import stat


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key[:80]}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number is out of range")
    return number


def strict_json(data, limit=1024 * 1024):
    if not isinstance(data, (str, bytes)) or len(data) > limit:
        raise ValueError(f"Invalid JSON or JSON exceeds {limit} bytes")
    if isinstance(data, str) and len(data.encode("utf-8")) > limit:
        raise ValueError(f"JSON exceeds {limit} bytes")
    try:
        return json.loads(data, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant,
                          parse_float=_finite_float)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds the parser limit") from exc


def bounded_read(path, limit):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Expected a regular file: {path.name}")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds {limit} bytes: {path.name}")
    return data
