"""Loading pixels out of RAW, HEIF and standard image files."""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple
import io
import logging
import numpy as np
import PIL
from PIL import features
import importlib.metadata

from PIL import Image, ImageOps

try:
    from .capture_settings import exiftool_path, from_image, from_file, parse_original_time, read_original_times
    from .provenance import source_fingerprint, source_matches
    from .telemetry import phase
except ImportError:
    from capture_settings import exiftool_path, from_image, from_file, parse_original_time, read_original_times
    from provenance import source_fingerprint, source_matches
    from telemetry import phase

try:
    import rawpy

    RAWPY_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    RAWPY_AVAILABLE = False

try:
    # HEIC/HEIF is what iPhones shoot. Pillow cannot read it unaided; registering the
    # opener teaches Image.open() the format, after which it behaves like any JPEG and
    # needs no special handling anywhere else in the codebase.
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    HEIF_AVAILABLE = False

RAW_EXTENSIONS = {
    ".nef", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw", ".x3f",
}

HEIF_EXTENSIONS = {".heic", ".heif"}

# EXIF tag ids, avoiding a PIL.ExifTags lookup per file.
_DATETIME_ORIGINAL = 36867
_DATETIME = 306


MAX_IMAGE_PIXELS = 120_000_000
MAX_IMAGE_EDGE = 32_768
MAX_SOURCE_BYTES = 2 * 1024**3


def check_dimensions(width, height):
    if (min(width, height) <= 0 or max(width, height) > MAX_IMAGE_EDGE
            or width * height > MAX_IMAGE_PIXELS):
        raise ValueError(f"Image exceeds decode limits ({width} × {height})")


def check_raw_dimensions(raw):
    size = raw.sizes
    check_dimensions(size.raw_width, size.raw_height)


def _dependency_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None



class RawThumbnailExtractor:
    """Extracts a usable image from RAW and standard formats."""

    def __init__(self, cache_dir: Optional[Path] = None, enrich_exif: bool = True):
        self.cache_dir = cache_dir
        self.enrich_exif = enrich_exif
        self.exiftool = exiftool_path() if enrich_exif else None
        try:
            self.exiftool_fingerprint = source_fingerprint(self.exiftool) if self.exiftool is not None else None
        except OSError:
            self.exiftool_fingerprint = None
        self.logger = logging.getLogger(__name__)
        self.raw_extensions = RAW_EXTENSIONS

    def capabilities(self, *, metadata=True):
        tool = None
        if metadata and self.exiftool is not None:
            tool = [str(self.exiftool), self.exiftool_fingerprint]
        try:
            import cv2
            cv_version = cv2.__version__
        except ImportError:
            cv_version = None
        return {
            "pillow": PIL.__version__, "jpeg": features.version_codec("jpg"),
            "rawpy": rawpy.__version__ if RAWPY_AVAILABLE else None,
            "libraw": list(rawpy.libraw_version) if RAWPY_AVAILABLE else None,
            "pillow_heif": _dependency_version("pillow-heif") if HEIF_AVAILABLE else None,
            "libheif": getattr(pillow_heif, "libheif_info", lambda: None)() if HEIF_AVAILABLE else None,
            "opencv": cv_version, "numpy": np.__version__, "imagehash": _dependency_version("ImageHash"),
            "exiftool": tool,
        }

    # ------------------------------------------------------------------ public

    def extract(self, filepath: Path) -> Optional[Image.Image]:
        image, _ = self._extract(filepath, pixels_only=True)
        return image

    def extract_thumbnail(self, filepath: Path) -> Optional[Image.Image]:
        """Backwards-compatible alias used by older callers."""
        return self.extract(filepath)

    def extract_with_info(self, filepath: Path) -> Tuple[Optional[Image.Image], Dict]:
        """Return the image plus what we learned while decoding it.

        Capture time comes back here rather than from a second pass because decoding a
        RAW file twice to read one timestamp is the most expensive way to get it.
        """
        return self._extract(filepath, pixels_only=False)

    def _extract(self, filepath, *, pixels_only):
        filepath = Path(filepath)
        suffix = filepath.suffix.lower()
        try:
            fingerprint = source_fingerprint(filepath)
            if int(fingerprint.split(":")[2]) > MAX_SOURCE_BYTES:
                raise ValueError("Source exceeds the decode file-size limit")
            if suffix in self.raw_extensions:
                if not RAWPY_AVAILABLE:
                    self.logger.warning("rawpy unavailable for %s", filepath.name)
                    return None, {}
                image, info = self._extract_raw(filepath, pixels_only=pixels_only)
                if image is not None and not pixels_only and self.exiftool is not None:
                    try:
                        if not source_matches(self.exiftool, self.exiftool_fingerprint):
                            raise ValueError("ExifTool changed or disappeared during this run")
                        capture_info = {}
                        with phase("exiftool"):
                            settings = from_file(filepath, tool=self.exiftool, strict=True, capture_info=capture_info)
                        if not source_matches(self.exiftool, self.exiftool_fingerprint):
                            raise ValueError("ExifTool changed while reading capture metadata")
                        info["capture_settings"].update(settings)
                        info.update(capture_info)
                    except (OSError, ValueError) as exc:
                        self.logger.warning("Optional capture metadata unavailable for %s: %s", filepath.name, exc)
                        info["metadata_status"] = "failed"
                    except Exception:
                        self.logger.warning("Optional capture metadata unavailable for %s", filepath.name, exc_info=True)
                        info["metadata_status"] = "failed"
                return image, info

            if suffix in HEIF_EXTENSIONS and not HEIF_AVAILABLE:
                self.logger.warning("pillow-heif unavailable for %s", filepath.name)
                return None, {}

            with Image.open(filepath) as image:
                check_dimensions(*image.size)
                info = {} if pixels_only else self._image_info(image, filepath)
                oriented = self._oriented(image)
            # Some phone/HEIF and camera exports keep capture metadata outside the
            # EXIF block exposed by Pillow. Only recover explicit original dates.
            if (not pixels_only and self.exiftool is not None
                    and info.get("capture_time_source") != "capture"):
                try:
                    if not source_matches(self.exiftool, self.exiftool_fingerprint):
                        raise ValueError("ExifTool changed or disappeared during this run")
                    with phase("capture_timestamp"):
                        stamps = read_original_times([filepath], tool=self.exiftool)
                    if not source_matches(self.exiftool, self.exiftool_fingerprint):
                        raise ValueError("ExifTool changed while reading capture timestamp")
                    stamp = stamps.get(str(filepath.absolute()))
                    if stamp is not None:
                        info.update(capture_time=stamp, capture_time_source="capture")
                except Exception as exc:
                    self.logger.warning("Optional original timestamp unavailable for %s: %s", filepath.name, exc)
            return oriented, info

        except Exception as exc:
            self.logger.error("Failed to extract image from %s: %s", filepath.name, exc)
            return None, {}

    def _image_info(self, image, filepath):
        return {**self._capture_time_info(image, filepath),
                "capture_settings": from_image(image) if self.enrich_exif else {}}

    @staticmethod
    def _oriented(image):
        # Bad optional EXIF cannot make an otherwise decodable image unreadable.
        try:
            return ImageOps.exif_transpose(image)
        except (ValueError, SyntaxError, TypeError, IndexError, KeyError, OSError):
            return image.copy()

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _raw_saturation(raw):
        """Fraction of sampled sensor sites at their channel saturation level.
        Not a pixel clipping fraction or proof of unrecoverable image detail.
        Unsupported sensor layouts return None.
        """
        try:
            values = raw.raw_image_visible[::3, ::3]
            colors = raw.raw_colors_visible[::3, ::3]
            if values.ndim != 2 or values.shape != colors.shape:
                return None
            levels = raw.camera_white_level_per_channel or [raw.white_level] * 4
            levels = np.array([v if v and v > 0 else raw.white_level for v in levels])
            if not values.size or colors.max() >= len(levels):
                return None
            return float(np.mean(values >= levels[colors]))
        except Exception:
            return None

    def _extract_raw(self, filepath, *, pixels_only):
        with rawpy.imread(str(filepath)) as raw:
            check_raw_dimensions(raw)
            saturation = None if pixels_only else self._raw_saturation(raw)
            try:
                with phase("raw_preview"):
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as image:
                            check_dimensions(*image.size)
                            info = {} if pixels_only else {
                                **self._image_info(image, filepath),
                                "raw_saturated_fraction": saturation, "raw_geometry": "embedded_preview",
                            }
                            return self._oriented(image), info
            except Exception:
                pass

            # Same half-size LibRaw rendering as the full analysis path.
            with phase("raw_develop"):
                rgb = raw.postprocess(
                    use_camera_wb=True, half_size=True, no_auto_bright=False, output_bps=8
                )
            check_dimensions(rgb.shape[1], rgb.shape[0])
            return Image.fromarray(rgb), {} if pixels_only else {
                "capture_time": self._mtime(filepath), "capture_time_source": "mtime",
                "capture_settings": {}, "raw_saturated_fraction": saturation, "raw_geometry": "libraw_half",
            }

    def _capture_time_info(self, image: Image.Image, filepath: Path) -> Dict:
        try:
            exif = image.getexif()
            if exif:
                nested = exif.get_ifd(34665)
                original = nested.get(_DATETIME_ORIGINAL) or exif.get(_DATETIME_ORIGINAL)
                subseconds = nested.get(37521) or exif.get(37521)
                stamp = parse_original_time(original, subseconds)
                if stamp is not None:
                    return {"capture_time": stamp, "capture_time_source": "capture"}
                modified = parse_original_time(exif.get(_DATETIME))
                if modified is not None:
                    return {"capture_time": modified, "capture_time_source": "exif_modified"}
        except Exception:
            pass
        return {"capture_time": self._mtime(filepath), "capture_time_source": "mtime"}

    @staticmethod
    def _mtime(filepath: Path) -> Optional[datetime]:
        try:
            return datetime.fromtimestamp(filepath.stat().st_mtime)
        except OSError:
            return None
