"""Resolve explicit ON1/Finder selections without guessing a different write target."""
from dataclasses import dataclass
from pathlib import Path
import logging
import re
import stat
import unicodedata

try:
    from ..extractor import HEIF_EXTENSIONS, RAW_EXTENSIONS
    from ..provenance import source_fingerprint
except ImportError:
    from extractor import HEIF_EXTENSIONS, RAW_EXTENSIONS
    from provenance import source_fingerprint


RENDER_EXTENSIONS = {".tif", ".tiff", ".psd", ".psb", ".png"}
ORIGINAL_EXTENSIONS = RAW_EXTENSIONS | HEIF_EXTENSIONS | {".jpg", ".jpeg"}
SIDECAR_EXTENSIONS = {".on1", ".xmp", ".aae"}
_DERIVED_SUFFIX = re.compile(r"(?:[-_ ](?:copy|edit|edited|enhanced|final)|[-_ ]\d{1,3})+$", re.IGNORECASE)
logger = logging.getLogger(__name__)


@dataclass
class ResolvedPhoto:
    photo: Path
    received: Path
    fingerprint: str | None = None

    @property
    def was_redirected(self):
        return self.photo != self.received

    @property
    def note(self):
        return f"selected target for {self.received.name}" if self.was_redirected else ""


def _key(name):
    return unicodedata.normalize("NFC", name).casefold()


def resolve_paths(paths, extensions=None, *, choose=None, on_skip=None):
    """Expand folders and offer candidate mappings only through an explicit chooser.

    The chooser receives the supplied path and a tuple of exact on-disk targets.
    Without a chooser, explicit photographs stay selected and ambiguous sidecars
    are skipped. Directory filters only apply to folder expansion.
    """
    folder_extensions = ({ext.lower() if ext.startswith(".") else "." + ext.lower()
                          for ext in extensions} if extensions else ORIGINAL_EXTENSIONS)
    indexes = {}
    found = {}

    def skip(path, message):
        logger.warning("Skipped %s: %s", path, message)
        if on_skip:
            on_skip(path, message)

    def index(folder):
        if folder not in indexes:
            originals, stems, names = {}, {}, {}
            for entry in sorted(folder.iterdir()):
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
                    continue
                names.setdefault(_key(entry.name), []).append(entry)
                if entry.suffix.lower() in ORIGINAL_EXTENSIONS | RENDER_EXTENSIONS:
                    stems.setdefault(_key(entry.stem), []).append(entry)
                    if entry.suffix.lower() in RAW_EXTENSIONS | HEIF_EXTENSIONS:
                        originals.setdefault(_key(entry.stem), []).append(entry)
            indexes[folder] = originals, stems, names
        return indexes[folder]

    def consider(path, *, explicit):
        suffix = path.suffix.casefold()
        if path.name.startswith(".") or suffix not in (ORIGINAL_EXTENSIONS | RENDER_EXTENSIONS | SIDECAR_EXTENSIONS):
            return
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                skip(path, "Unsupported path type or symlink")
                return
            target, received = path, path
            if explicit:
                originals, stems, names = index(path.parent)
                spelling = names.get(_key(path.name), [])
                if path not in spelling:
                    aliases = [item for item in spelling if item.samefile(path)]
                    if len(aliases) != 1:
                        skip(path, "Could not establish the on-disk filename spelling")
                        return
                    target = received = path = aliases[0]
                if suffix in RENDER_EXTENSIONS and choose is not None:
                    stem = _key(path.stem)
                    stripped = _key(_DERIVED_SUFFIX.sub("", path.stem))
                    candidates = tuple(dict.fromkeys([path, *originals.get(stem, []), *originals.get(stripped, [])]))
                    if len(candidates) > 1:
                        target = choose(received, candidates)
                        if target not in candidates:
                            skip(received, "No target selected for this rendered file")
                            return
                elif suffix in SIDECAR_EXTENSIONS:
                    qualified = [item for item in names.get(_key(path.stem), [])
                                 if item.name == path.stem and item.suffix.lower() in ORIGINAL_EXTENSIONS | RENDER_EXTENSIONS]
                    candidates = tuple(qualified or stems.get(_key(path.stem), []))
                    if len(candidates) == 1:
                        target = candidates[0]
                    elif candidates and choose is not None:
                        target = choose(received, candidates)
                        if target not in candidates:
                            skip(received, "No target selected for this sidecar")
                            return
                    else:
                        skip(received, "Sidecar ownership is ambiguous or has no matching photo")
                        return
            fingerprint = source_fingerprint(target)
            identity = tuple(fingerprint.split(":")[:2])
            row = ResolvedPhoto(target, received, fingerprint)
            prior = found.get(identity)
            if prior is None or (prior.was_redirected and not row.was_redirected):
                found[identity] = row
        except OSError as exc:
            skip(path, str(exc))

    for raw_path in paths:
        path = Path(raw_path).expanduser().absolute()
        if path.is_symlink():
            skip(path, "Symlinks are excluded")
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.suffix.casefold() in folder_extensions and "cull_runs" not in child.relative_to(path).parts:
                    consider(child, explicit=False)
        elif path.exists():
            consider(path, explicit=True)
        else:
            skip(path, "Selection no longer exists")
    return sorted(found.values(), key=lambda row: str(row.photo))
