"""Loading pixels out of RAW, HEIF and standard image files."""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple
import io
import logging
import numpy as np

from PIL import Image, ImageOps

try:
    from .capture_settings import from_image, from_file
except ImportError:
    from capture_settings import from_image, from_file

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


class RawThumbnailExtractor:
    """Extracts a usable image from RAW and standard formats."""

    def __init__(self, cache_dir: Optional[Path] = None, enrich_exif: bool = True):
        self.cache_dir = cache_dir
        self.enrich_exif = enrich_exif
        self.logger = logging.getLogger(__name__)
        self.raw_extensions = RAW_EXTENSIONS

    # ------------------------------------------------------------------ public

    def extract(self, filepath: Path) -> Optional[Image.Image]:
        image, _ = self.extract_with_info(filepath)
        return image

    def extract_thumbnail(self, filepath: Path) -> Optional[Image.Image]:
        """Backwards-compatible alias used by older callers."""
        return self.extract(filepath)

    def extract_with_info(self, filepath: Path) -> Tuple[Optional[Image.Image], Dict]:
        """Return the image plus what we learned while decoding it.

        Capture time comes back here rather than from a second pass because decoding a
        RAW file twice to read one timestamp is the most expensive way to get it.
        """
        suffix = filepath.suffix.lower()
        try:
            if suffix in self.raw_extensions:
                if not RAWPY_AVAILABLE:
                    self.logger.warning(
                        f"rawpy not installed, skipping RAW file {filepath.name}"
                    )
                    return None, {}
                image, info = self._extract_raw(filepath)
                if image is not None and self.enrich_exif:
                    info["capture_settings"] = {**info.get("capture_settings", {}), **from_file(filepath)}
                return image, info

            if suffix in HEIF_EXTENSIONS and not HEIF_AVAILABLE:
                self.logger.warning(
                    f"pillow-heif not installed, skipping {filepath.name}. "
                    "Install it with: pip install pillow-heif"
                )
                return None, {}

            with Image.open(filepath) as image:
                info = {**self._capture_time_info(image, filepath),
                        "capture_settings": from_image(image)}
                return ImageOps.exif_transpose(image), info

        except Exception as e:
            self.logger.error(f"Failed to extract image from {filepath.name}: {e}")
            return None, {}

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

    def _extract_raw(self, filepath: Path) -> Tuple[Optional[Image.Image], Dict]:
        try:
            with rawpy.imread(str(filepath)) as raw:
                saturation = self._raw_saturation(raw)
                # The embedded JPEG preview is both the fastest path to pixels and the
                # place the camera's EXIF survives, so try it first.
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as image:
                            info = {
                                **self._capture_time_info(image, filepath),
                                "raw_saturated_fraction": saturation,
                                "capture_settings": from_image(image),
                            }
                            return ImageOps.exif_transpose(image), info
                except Exception:
                    pass

                # No usable preview: demosaic at half size, which is still far more
                # resolution than any of the analysis needs.
                rgb = raw.postprocess(
                    use_camera_wb=True, half_size=True, no_auto_bright=False, output_bps=8
                )
                return Image.fromarray(rgb), {"capture_time": self._mtime(filepath), "capture_time_source": "mtime", "raw_saturated_fraction": saturation}

        except Exception as e:
            self.logger.error(f"Failed to process RAW file {filepath.name}: {e}")
            return None, {}

    def _capture_time_info(self, image: Image.Image, filepath: Path) -> Dict:
        try:
            exif = image.getexif()
            if exif:
                original = exif.get_ifd(34665).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME_ORIGINAL)
                raw_value = original or exif.get(_DATETIME)
                if raw_value:
                    return {"capture_time": datetime.strptime(str(raw_value), "%Y:%m:%d %H:%M:%S"),
                            "capture_time_source": "capture" if original else "exif_modified"}
        except Exception:
            pass
        return {"capture_time": self._mtime(filepath), "capture_time_source": "mtime"}

    @staticmethod
    def _mtime(filepath: Path) -> Optional[datetime]:
        try:
            return datetime.fromtimestamp(filepath.stat().st_mtime)
        except OSError:
            return None
