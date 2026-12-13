"""Writing culling results into photo-app metadata.

Two formats, one set of rules:

  ON1  - updates the .on1 JSON sidecar in place. ON1 has to have created the file first;
         we never invent one, because a sidecar ON1 did not write can confuse its
         catalogue more than missing metadata does.
  XMP  - writes a standard .xmp sidecar that Lightroom, Bridge, Capture One and ON1 all
         read.

Both preserve what the photographer put there. Ratings, user keywords and existing
descriptions survive unless --override is passed, and even then ratings are kept.
"""

from dataclasses import dataclass, replace
from functools import wraps
import os
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from xml.dom import Node, minidom
from xml.parsers.expat import ExpatError
import json
import logging

try:
    from .decision import suggested_rating
    from .models import CullResult
    from .provenance import source_matches
    from .safe_output import atomic_output, directory_writer, output_state, reject_alias
    from .data_validation import bounded_read, strict_json
    from .extractor import RAW_EXTENSIONS, HEIF_EXTENSIONS
except ImportError:
    from decision import suggested_rating
    from models import CullResult
    from provenance import source_matches
    from safe_output import atomic_output, directory_writer, output_state, reject_alias
    from data_validation import bounded_read, strict_json
    from extractor import RAW_EXTENSIONS, HEIF_EXTENSIONS

logger = logging.getLogger(__name__)

CULLER_PREFIXES = (
    "PhotoCuller:",
    "CullerConfidence:",
    "CullerIssues:",
    "CullerSuggestedRating:",
    "CullerBurst:",
    "CullerDuplicate:",
    "Focus Review:",
    "Subject Review:",
)

# ON1 generates its own keywords ("Person", "Sky", "T-shirt") and they do pile up. An
# earlier version of this file tried to strip them using a hardcoded list of likely
# candidates, which cannot work: ON1 records its classifications as numeric ids with no
# text anywhere in the sidecar, so the list was guesswork that would happily delete a
# photographer's own "Person" or "Bridge" keyword.
#
# So preserve mode now preserves. Everything except this tool's own keywords survives.
# Use --override for a clean slate; that path also clears the classifications ON1
# regenerates its keywords from, so they do not immediately come back.


@dataclass
class WriteOptions:
    """Which parts of a result actually reach the sidecar.

    The command line writes everything, so all the flags default to on and the CLI never
    passes this object. It exists for the ON1 plugin, where the photographer sees the
    proposed metadata first and ticks the parts they want; without field-level control
    the popup's checkboxes would be decoration.

    rating is a star value rather than a flag because the plugin lets you change it
    before writing. None means "do not touch the rating", which stays the default
    everywhere -- a star rating is the photographer's own shorthand.
    """

    keywords: bool = True  # the model's descriptive keywords
    culler_keywords: bool = True  # PhotoCuller:Keep, CullerConfidence:0.82, ...
    description: bool = True
    analysis: bool = True  # the full metrics block, and the readable summary line
    rating: Optional[int] = None

    # The force flags exist for the popup. On the command line, silently keeping what
    # the photographer already wrote is the safe default. In a review window they have
    # just looked at the proposed value and ticked it, so quietly discarding it because
    # the slot was occupied would look like the button did nothing.
    force_rating: bool = False
    force_description: bool = False
    clear_description: bool = False
    clear_keywords: bool = False
    # None preserves People keywords; an explicit tuple synchronizes our reserved namespace.
    person_keywords: Optional[tuple] = None


def _is_person_keyword(word):
    return word.strip().casefold().startswith("cullerperson:")


def _options_for(
    result: CullResult, options: Optional[WriteOptions], suggest_ratings: bool
) -> WriteOptions:
    if options is not None:
        if options.rating is not None and (type(options.rating) is not int or not 0 <= options.rating <= 5):
            raise ValueError("Rating must be a whole number from 0 to 5")
        if options.person_keywords is not None and (
            not isinstance(options.person_keywords, tuple)
            or any(not isinstance(word, str) or not _is_person_keyword(word)
                   or not word.split(":",1)[1].strip() for word in options.person_keywords)
        ):
            raise ValueError("Invalid reserved People keywords")
        return options
    return WriteOptions(rating=suggested_rating(result.metrics) if suggest_ratings else None)


def culler_keywords(result: CullResult) -> List[str]:
    """The keywords the culler owns, which it also removes before each rewrite."""
    issues = ", ".join(result.issues) if result.issues else "none"
    keywords = [
        f"PhotoCuller:{result.decision}",
        f"CullerConfidence:{result.confidence:.2f}",
        f"CullerIssues:{issues}",
        f"CullerSuggestedRating:{suggested_rating(result.metrics)}",
    ]

    if result.metrics.raw_recovery.get("recoverable"):
        keywords.append("Recoverable Underexposure")
    if result.metrics.orientation in ("rotate_cw","rotate_ccw","rotate_180"):
        keywords.append("Needs Rotation")

    keywords.extend(result.metrics.focus_audit.get("flags",[]))
    if result.metrics.burst_peaking.get("selected"):
        keywords.append("Best Focus In Burst")

    if result.group_size > 1:
        role = "best" if result.is_best_of_group else "alternate"
        keywords.append(f"CullerBurst:{role}-of-{result.group_size}")
    if result.duplicate_of:
        keywords.append(f"CullerDuplicate:{result.duplicate_of}")

    return keywords


def _is_culler_keyword(keyword: str) -> bool:
    return keyword in ("Recoverable Underexposure","Needs Rotation","Best Focus In Burst") or any(keyword.startswith(prefix) for prefix in CULLER_PREFIXES)


def _deduplicated(keywords: List[str]) -> List[str]:
    """Keep the first occurrence of each keyword, in order.

    Preserve mode keeps the photographer's keywords and then appends the model's, so a
    second run on the same photo used to write "bridge" twice -- and a third, three
    times. Matching is case-insensitive because photo apps treat Bridge and bridge as
    one keyword anyway.
    """
    seen = set()
    unique = []
    for keyword in keywords:
        key = keyword.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(keyword)
    return unique


def analysis_block(result: CullResult) -> Dict[str, str]:
    metrics = result.metrics
    block = {
        "decision": result.decision,
        "confidence": f"{result.confidence:.2f}",
        "issues": ", ".join(result.issues) if result.issues else "none",
        "subject_sharpness": metrics.subject_sharpness,
        "exposure": metrics.exposure,
        "framing": metrics.framing,
        "blur_score": f"{metrics.blur_score:.2f}",
        "exposure_score": f"{metrics.exposure_score:.2f}",
        "composition_score": f"{metrics.composition_score:.2f}",
        "overall_quality": f"{metrics.overall_quality:.2f}",
    }
    if metrics.verdict_reason:
        block["reason"] = metrics.verdict_reason
    if metrics.cv_sharpness is not None:
        block["measured_sharpness"] = f"{metrics.cv_sharpness:.2f}"
    if metrics.focus_reason:
        block["focus_reason"] = metrics.focus_reason
    if metrics.cv_normalized_sharpness is not None:
        block["normalized_sharpness"] = f"{metrics.cv_normalized_sharpness:.2f}"
    if metrics.raw_saturated_fraction is not None:
        block["raw_saturated_fraction"] = f"{metrics.raw_saturated_fraction:.4f}"
    block["orientation"] = metrics.orientation
    if metrics.raw_recovery: block["raw_recovery"] = json.dumps(metrics.raw_recovery)
    if metrics.focus_audit: block["focus_audit"] = json.dumps(metrics.focus_audit)
    if metrics.burst_peaking: block["burst_peaking"] = json.dumps(metrics.burst_peaking)
    return block


# ---------------------------------------------------------------------- ON1


def _validate_source(result):
    if result.source_fingerprint and not source_matches(result.filepath, result.source_fingerprint):
        raise ValueError(f"Photo changed since analysis: {result.filepath}")
    if result.duplicate_of_fingerprint and not source_matches(result.duplicate_of_path, result.duplicate_of_fingerprint):
        raise ValueError(f"Burst comparison source changed since grouping: {result.duplicate_of_path}")



MAX_SIDECAR_BYTES = 16 * 1024 * 1024


def _sidecar_writer(function):
    @wraps(function)
    def write(result, *args, **kwargs):
        try:
            if result.filepath.is_symlink():
                raise ValueError("Photo symlinks are excluded from metadata writes")
            with directory_writer(result.filepath) as directory:
                return function(result, *args, directory=directory, **kwargs)
        except (OSError, ValueError, ExpatError) as exc:
            logger.warning("Could not publish metadata for %s: %s", result.filepath.name, exc)
            return False
    return write


@_sidecar_writer
def write_on1_sidecar(
    result: CullResult,
    override: bool = False,
    suggest_ratings: bool = False,
    options: Optional[WriteOptions] = None,
    *, directory,
) -> bool:
    """Update the .on1 sidecar beside a photo. Returns False when there is none."""
    opts = _options_for(result, options, suggest_ratings)
    on1_file = result.filepath.with_suffix(".on1")
    try:
        expected = output_state(on1_file, ".on1", directory=directory)
        reject_alias(on1_file, result.filepath)
        if expected is None:
            return False
        data = strict_json(bounded_read(on1_file, MAX_SIDECAR_BYTES), MAX_SIDECAR_BYTES)
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read {on1_file.name}: {e}")
        return False

    if not isinstance(data, dict) or not isinstance(data.get("photos"), dict):
        logger.warning("Unexpected ON1 document structure in %s", on1_file.name)
        return False
    photos = data["photos"]
    filename = result.filepath.name
    matches = [
        entry for entry in photos.values() if isinstance(entry, dict) and entry.get("name") == filename
    ]
    if len(matches) != 1:
        logger.warning("Expected one exact ON1 entry for %s; found %d", filename, len(matches))
        return False

    photo_data = matches[0]
    metadata = photo_data.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        logger.warning("Unexpected ON1 metadata in %s", on1_file.name)
        return False
    existing = metadata.get("Keywords", [])
    if not isinstance(existing, list) or not all(isinstance(kw, str) for kw in existing):
        return False
    tags = [kw for kw in (result.metrics.keywords or []) if not _is_person_keyword(kw)][:8] if opts.keywords and not opts.clear_keywords and not result.tags_pending else []
    replace_keywords = not result.tags_pending and (opts.clear_keywords or (override and bool(tags)))
    keywords = [
        kw for kw in existing
        if not (opts.person_keywords is not None if _is_person_keyword(kw)
                else opts.culler_keywords if _is_culler_keyword(kw) else replace_keywords)
    ]

    if replace_keywords:
        # ON1 regenerates its own keywords from these classifications, so leaving them
        # in place would undo the override on the next catalogue refresh.
        ml_classes = photo_data.get("ml_classes")
        if isinstance(ml_classes, dict) and isinstance(ml_classes.get("classifications"), list):
            ml_classes["classifications"] = [
                c for c in ml_classes["classifications"]
                if not isinstance(c, dict) or c.get("type") not in ("ONPanopticSegmenterV0", "PartialLabelingCSL")
            ]

    # With both keyword sources switched off there is nothing to add, so the field is
    # left exactly as ON1 wrote it rather than being rewritten with the stripped copy.
    if tags or replace_keywords or opts.culler_keywords or opts.person_keywords is not None:
        seen = {word.strip().casefold() for word in keywords}
        additions = _deduplicated(tags + (culler_keywords(result) if opts.culler_keywords else []) + list(opts.person_keywords or ()))
        metadata["Keywords"] = keywords + [word for word in additions if word.strip().casefold() not in seen]

    description = result.metrics.description
    if not result.tags_pending and opts.description:
        if opts.clear_description:
            metadata["Description"] = ""
        elif description.strip() and (override or opts.force_description or not metadata.get("Description")):
            metadata["Description"] = description

    # Same rule as the XMP writer: only fill an empty slot, unless told otherwise.
    if opts.rating is not None and (opts.force_rating or not metadata.get("Rating")):
        metadata["Rating"] = opts.rating

    if opts.analysis:
        metadata["PhotoCullerAnalysis"] = analysis_block(result)
    metadata["MetadataDate"] = datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    metadata.setdefault("MetadataDateOffset", 0)

    try:
        with atomic_output(on1_file, ".on1", expected=expected, directory=directory, recover=True,
                           validate=lambda: _validate_source(result)) as handle:
            json.dump(data, handle, separators=(",", ":"))
        return True
    except (OSError, ValueError) as e:
        logger.warning(f"Could not write {on1_file.name}: {e}")
        return False


# ---------------------------------------------------------------------- XMP

# The ON1 sidecar carries the full analysis as a JSON block. XMP has no equivalent
# free-form slot, so the same fields go two places: a photoculler: namespace holding
# them individually, which survives round-trips and is machine-readable, and a plain
# sentence in photoshop:Instructions, which is a field Lightroom, Bridge and ON1
# actually display. Without the second one the analysis is technically present and
# practically invisible.
XMP_NAMESPACE = "http://filipfilm.github.io/photo_culler/1.0/"

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
DC = "http://purl.org/dc/elements/1.1/"
XMP = "http://ns.adobe.com/xap/1.0/"
PHOTOSHOP = "http://ns.adobe.com/photoshop/1.0/"
XML = "http://www.w3.org/XML/1998/namespace"

NEW_XMP = f"""<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="PhotoCuller">
  <rdf:RDF xmlns:rdf="{RDF}">
    <rdf:Description rdf:about="" xmlns:dc="{DC}" xmlns:xmp="{XMP}"
                     xmp:CreatorTool="PhotoCuller"/>
  </rdf:RDF>
</x:xmpmeta>"""


def _children(parent, namespace, name):
    return [child for child in parent.childNodes if child.nodeType == Node.ELEMENT_NODE
            and child.namespaceURI == namespace and child.localName == name]


def _text(element):
    return "".join(child.data for child in element.childNodes
                   if child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE))


def _resource_descriptions(doc):
    graphs = doc.getElementsByTagNameNS(RDF, "RDF")
    if len(graphs) != 1 or doc.doctype is not None:
        raise ValueError("Expected one XMP RDF graph without a document type")
    descriptions = _children(graphs[0], RDF, "Description")
    if not descriptions:
        raise ValueError("XMP has no resource description")
    resources = [entry for entry in descriptions
                 if entry.hasAttributeNS(RDF, "about")
                 and not entry.hasAttributeNS(RDF, "nodeID")
                 and not entry.hasAttributeNS(RDF, "ID")]
    # A relative/absolute URI is not proof that this is the selected photograph.
    photos = [entry for entry in resources if entry.getAttributeNS(RDF, "about") == ""]
    if not photos:
        raise ValueError("XMP has no explicit photo resource (rdf:about=\"\")")
    for entry in photos:
        ancestor = entry
        while ancestor.nodeType == Node.ELEMENT_NODE:
            if ancestor.hasAttributeNS(XML, "base"):
                raise ValueError("XMP photo resource has an unverified xml:base")
            ancestor = ancestor.parentNode
    return photos


def _properties(entries, namespace, name):
    return ([entry for entry in entries if entry.hasAttributeNS(namespace, name)],
            [item for entry in entries for item in _children(entry, namespace, name)])


def _plain(element, *, language=False):
    return (all(child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE) for child in element.childNodes)
            and all(attr.namespaceURI == "http://www.w3.org/2000/xmlns/"
                    or (language and attr.namespaceURI == XML and attr.localName == "lang")
                    for attr in element.attributes.values()))


def _container(element, namespace, name):
    children = _children(element, namespace, name)
    other = [node for node in element.childNodes if node not in children]
    if (len(children) != 1 or any(node.nodeType != Node.TEXT_NODE or node.data.strip() for node in other)
            or any(attr.namespaceURI != "http://www.w3.org/2000/xmlns/"
                   for attr in element.attributes.values())):
        return None
    if any(attr.namespaceURI != "http://www.w3.org/2000/xmlns/"
           for attr in children[0].attributes.values()):
        return None
    return children[0]


def _replace_text(element, value):
    while element.firstChild:
        element.removeChild(element.firstChild)
    element.appendChild(element.ownerDocument.createTextNode(str(value)))


def _set_simple(entries, namespace, prefix, name, value, replace=lambda current: True):
    compact, elements = _properties(entries, namespace, name)
    if len(compact) + len(elements) > 1 or (elements and not _plain(elements[0])):
        logger.warning("Leaving ambiguous or qualified XMP %s unchanged", name)
    elif elements:
        if replace(_text(elements[0])):
            _replace_text(elements[0], value)
    elif compact:
        if replace(compact[0].getAttributeNS(namespace, name)):
            _set_attribute(compact[0], namespace, prefix, name, value)
    elif replace(""):
        _set_attribute(entries[0], namespace, prefix, name, value)


def _update_caption(entries, result, opts):
    if result.tags_pending or not opts.description:
        return
    value = "" if opts.clear_description else result.metrics.description
    if not value.strip() and not opts.clear_description:
        return
    compact, fields = _properties(entries, DC, "description")
    if len(compact) + len(fields) > 1:
        logger.warning("Leaving multiple XMP descriptions unchanged")
        return
    primary = entries[0]
    prior_verdicts = {entry.getAttributeNS(XMP_NAMESPACE, "decision") for entry in entries}

    def may_replace(old):
        return (opts.clear_description or opts.force_description or not old.strip()
                or old in {f"PhotoCuller: {v}" for v in prior_verdicts if v in ("Keep", "Review", "Delete")})

    if compact:
        entry = compact[0]
        if may_replace(entry.getAttributeNS(DC, "description")):
            _set_attribute(entry, DC, "dc", "description", value)
        return
    if fields and _plain(fields[0]):
        if may_replace(_text(fields[0])):
            _replace_text(fields[0], value)
        return
    if fields:
        alt = _container(fields[0], RDF, "Alt")
        if alt is None:
            logger.warning("Leaving qualified XMP description unchanged")
            return
        items = _children(alt, RDF, "li")
        languages = [item.getAttributeNS(XML, "lang").casefold() for item in items]
        if (len(set(languages)) != len(languages) or "" in languages
                or any(not _plain(item, language=True) for item in items)
                or any(node not in items and (node.nodeType != Node.TEXT_NODE or node.data.strip())
                       for node in alt.childNodes)):
            logger.warning("Leaving ambiguous XMP language alternatives unchanged")
            return
        default = items[languages.index("x-default")] if "x-default" in languages else None
        if default is not None:
            if may_replace(_text(default)):
                _replace_text(default, value)
        elif may_replace(next((_text(item) for item in items if _text(item).strip()), "")) and value:
            _append(alt, RDF, "rdf", "li", value, "x-default")
    elif value:
        field = _append(primary, DC, "dc", "description")
        alt = _append(field, RDF, "rdf", "Alt")
        _append(alt, RDF, "rdf", "li", value, "x-default")


def _prefix(element, namespace, preferred):
    # Existing documents may bind the preferred prefix to a different namespace.
    candidate = preferred
    suffix = 0
    while True:
        ancestor = element
        while ancestor.nodeType == Node.ELEMENT_NODE:
            if ancestor.hasAttribute(f"xmlns:{candidate}"):
                if ancestor.getAttribute(f"xmlns:{candidate}") == namespace:
                    return candidate
                break
            ancestor = ancestor.parentNode
        else:
            element.setAttribute(f"xmlns:{candidate}", namespace)
            return candidate
        suffix += 1
        candidate = f"{preferred}{suffix}"


def _append(parent, namespace, preferred, name, value=None, language=None):
    doc = parent.ownerDocument
    prefix = _prefix(parent, namespace, preferred)
    element = doc.createElementNS(namespace, f"{prefix}:{name}")
    if value is not None:
        element.appendChild(doc.createTextNode(str(value)))
    if language is not None:
        element.setAttributeNS(XML, "xml:lang", language)
    parent.appendChild(element)
    return element


def _set_attribute(element, namespace, preferred, name, value):
    prefix = _prefix(element, namespace, preferred)
    element.setAttributeNS(namespace, f"{prefix}:{name}", str(value))


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(part.capitalize() for part in rest)


def analysis_summary(result: CullResult) -> str:
    """One readable line for the field a photo app will actually show you."""
    metrics = result.metrics
    parts = [
        f"PhotoCuller: {result.decision} ({result.confidence:.2f})",
        f"sharpness {metrics.subject_sharpness or '-'}",
        f"exposure {metrics.exposure or '-'}",
        f"framing {metrics.framing or '-'}",
    ]
    if result.group_size > 1:
        role = "best" if result.is_best_of_group else "alternate"
        parts.append(f"burst {role} of {result.group_size}")
    if result.issues:
        parts.append("issues: " + ", ".join(result.issues))
    if metrics.verdict_reason:
        parts.append(metrics.verdict_reason)
    return " | ".join(parts)


def read_existing_xmp(xmp_file: Path) -> Dict:
    existing = {"rating": None, "keywords": [], "description": ""}
    if not xmp_file.exists():
        return existing

    try:
        descriptions = _resource_descriptions(minidom.parseString(bounded_read(xmp_file, MAX_SIDECAR_BYTES)))
        for entry in descriptions:
            ratings = _children(entry, XMP, "Rating")
            rating = entry.getAttributeNS(XMP, "Rating") or (_text(ratings[0]) if ratings else "")
            if rating and existing["rating"] is None:
                existing["rating"] = rating
            for subject in _children(entry, DC, "subject"):
                for bag in _children(subject, RDF, "Bag") + _children(subject, RDF, "Seq"):
                    existing["keywords"].extend(
                        _text(li) for li in _children(bag, RDF, "li")
                        if _text(li) and not _is_culler_keyword(_text(li))
                    )
            for field in _children(entry, DC, "description"):
                items = [li for alt in _children(field, RDF, "Alt") for li in _children(alt, RDF, "li")]
                default = next((li for li in items if li.getAttributeNS(XML, "lang") == "x-default"), None)
                if not existing["description"]:
                    existing["description"] = _text(default or (items[0] if items else field))
            if not existing["description"]:
                existing["description"] = entry.getAttributeNS(DC, "description")
    except (OSError, ExpatError, ValueError) as e:
        logger.warning(f"Could not read existing XMP {xmp_file.name}: {e}")

    return existing


_PHOTO_SUFFIXES = RAW_EXTENSIONS | HEIF_EXTENSIONS | {
    ".jpg", ".jpeg", ".tif", ".tiff", ".psd", ".psb", ".png", ".webp", ".bmp", ".gif",
}


def _name_key(name):
    return unicodedata.normalize("NFC", name).casefold()


def _xmp_inventory(folder, selected=()):
    stems, names = {}, {}
    with os.scandir(folder) as entries:
        for entry in entries:
            path = Path(entry.path)
            suffix = path.suffix.casefold()
            if suffix == ".xmp":
                names.setdefault(_name_key(path.name), set()).add(path.name)
            elif suffix in _PHOTO_SUFFIXES and not entry.is_dir(follow_symlinks=False):
                stems.setdefault(_name_key(path.stem), set()).add(path.name)
    for path in selected:
        stems.setdefault(_name_key(path.stem), set()).add(path.name)
    return stems, names


def _xmp_destination(photo, inventory, qualified):
    stems, names = inventory
    shared = len(stems.get(_name_key(photo.stem), ())) > 1
    default = photo.with_suffix(".xmp")
    appended = photo.with_name(photo.name + ".xmp")
    existing = []
    for destination in (default, appended):
        variants = names.get(_name_key(destination.name), set())
        if variants and variants != {destination.name}:
            raise ValueError(f"Case or normalization variants make XMP ownership ambiguous: {destination}")
        if variants:
            existing.append(destination)
    if len(existing) > 1 or (shared and default in existing):
        raise ValueError(f"Ambiguous XMP ownership for {photo}")
    if existing:
        return existing[0]
    if qualified:
        return appended
    if shared:
        raise ValueError(f"Same-stem photos require extension-qualified XMP for {photo}")
    return default


def xmp_path_for(photo: Path) -> Path:
    return _xmp_destination(photo, _xmp_inventory(photo.parent), False)


def plan_sidecars(paths, style, *, qualified=False):
    """Preflight every selected target. A shared ON1 uses exact JSON entry names."""
    by_folder = {}
    for path in paths:
        path = Path(path)
        by_folder.setdefault(path.parent.resolve(), []).append(path)
    destinations, errors = {}, {}
    for folder, photos in by_folder.items():
        try:
            inventory = _xmp_inventory(folder, photos) if style == "xmp" else None
        except OSError as exc:
            errors.update({photo: str(exc) for photo in photos})
            continue
        owners = {}
        selected_names = {_name_key(photo.name) for photo in photos}
        for photo in photos:
            try:
                if photo.is_symlink():
                    raise ValueError("Photo symlinks are excluded from metadata writes")
                destination = (_xmp_destination(photo, inventory, qualified) if inventory is not None
                               else photo.with_suffix(".on1"))
                if _name_key(destination.name) in selected_names:
                    raise ValueError(f"Sidecar overlaps a selected input: {destination}")
                output_state(destination, "." + style)
                reject_alias(destination, photo)
                destinations[photo] = destination
                owners.setdefault(_name_key(destination.name), []).append(photo)
            except (OSError, ValueError) as exc:
                errors[photo] = str(exc)
        if style == "xmp":
            for photos_with_target in owners.values():
                if len(photos_with_target) > 1:
                    for photo in photos_with_target:
                        errors[photo] = "Multiple photos resolve to the same XMP destination"
                        destinations.pop(photo, None)
    return destinations, errors


@_sidecar_writer
def write_xmp_sidecar(
    result: CullResult,
    override: bool = False,
    suggest_ratings: bool = False,
    options: Optional[WriteOptions] = None,
    *, directory, destination=None,
) -> bool:
    """Write a .xmp sidecar next to the photo, preserving existing user metadata."""
    opts = _options_for(result, options, suggest_ratings)
    photo = result.filepath
    xmp_file = destination if destination is not None else xmp_path_for(photo)
    if xmp_file not in (photo.with_suffix(".xmp"), photo.with_name(photo.name + ".xmp")):
        raise ValueError(f"Invalid XMP destination for {photo}")
    alternate = photo.with_name(photo.name + ".xmp") if xmp_file == photo.with_suffix(".xmp") else photo.with_suffix(".xmp")
    if alternate.exists() or alternate.is_symlink():
        raise ValueError(f"Competing XMP convention appeared: {alternate}")
    try:
        expected = output_state(xmp_file, ".xmp", directory=directory)
        reject_alias(xmp_file, result.filepath)
        doc = minidom.parseString(bounded_read(xmp_file, MAX_SIDECAR_BYTES)) if expected is not None else minidom.parseString(NEW_XMP)
        descriptions = _resource_descriptions(doc)
        primary = descriptions[0]
        if expected is None:
            title = _append(primary, DC, "dc", "title")
            alt = _append(title, RDF, "rdf", "Alt")
            _append(alt, RDF, "rdf", "li", result.filepath.stem, "x-default")

        tags = [kw for kw in (result.metrics.keywords or []) if not _is_person_keyword(kw)][:8] if opts.keywords and not opts.clear_keywords and not result.tags_pending else []
        replace_keywords = not result.tags_pending and (opts.clear_keywords or (override and bool(tags)))
        if tags or replace_keywords or opts.culler_keywords or opts.person_keywords is not None:
            compact, subjects = _properties(descriptions, DC, "subject")
            if compact or len(subjects) > 1:
                raise ValueError("Ambiguous XMP keyword representation")
            if subjects:
                # Some photo applications serialize dc:subject as an ordered
                # RDF Seq. Preserve its container type and existing item order.
                bag = _container(subjects[0], RDF, "Bag")
                if bag is None:
                    bag = _container(subjects[0], RDF, "Seq")
                if bag is None:
                    raise ValueError("Unsupported XMP keyword representation")
            else:
                bag = _append(_append(primary, DC, "dc", "subject"), RDF, "rdf", "Bag")
            items = _children(bag, RDF, "li")
            if any(not _plain(item) for item in items) or any(
                node not in items and (node.nodeType != Node.TEXT_NODE or node.data.strip())
                for node in bag.childNodes
            ):
                raise ValueError("Qualified or unsupported XMP keyword representation")
            preserved = set()
            for item in items:
                keyword = _text(item)
                selected = (opts.person_keywords is not None if _is_person_keyword(keyword)
                            else opts.culler_keywords if _is_culler_keyword(keyword) else replace_keywords)
                if selected:
                    bag.removeChild(item)
                else:
                    preserved.add(keyword.strip().casefold())
            for word in _deduplicated(tags + (culler_keywords(result) if opts.culler_keywords else []) + list(opts.person_keywords or ())):
                if word.strip().casefold() not in preserved:
                    _append(bag, RDF, "rdf", "li", word)

        if override and opts.description:
            opts = replace(opts, force_description=True)
        _update_caption(descriptions, result, opts)

        if opts.rating is not None:
            _set_simple(descriptions, XMP, "xmp", "Rating", opts.rating,
                        lambda old: opts.force_rating or old.strip() in ("", "0"))

        if opts.analysis:
            existing_verdict = any(entry.hasAttributeNS(XMP_NAMESPACE, "decision") for entry in descriptions)
            fields = {_camel(key): value for key, value in analysis_block(result).items()}
            for name, value in fields.items():
                _set_simple(descriptions, XMP_NAMESPACE, "photoculler", name, value)
            for name in {"reason", "measuredSharpness", "focusReason", "normalizedSharpness",
                         "rawSaturatedFraction", "rawRecovery", "focusAudit", "burstPeaking"} - fields.keys():
                compact, elements = _properties(descriptions, XMP_NAMESPACE, name)
                if len(compact) == 1 and not elements:
                    compact[0].removeAttributeNS(XMP_NAMESPACE, name)
                elif len(elements) == 1 and not compact and _plain(elements[0]):
                    elements[0].parentNode.removeChild(elements[0])
            compact, instructions = _properties(descriptions, PHOTOSHOP, "Instructions")
            summary = analysis_summary(result)
            if not instructions and not compact:
                _append(primary, PHOTOSHOP, "photoshop", "Instructions", summary)
            else:
                _set_simple(descriptions, PHOTOSHOP, "photoshop", "Instructions", summary,
                            lambda old: existing_verdict and old.startswith("PhotoCuller: "))

        _set_simple(descriptions, XMP, "xmp", "ModifyDate", datetime.now().astimezone().isoformat(timespec="seconds"))
        content = doc.toxml(encoding="utf-8")
        minidom.parseString(content)  # Reject XML-forbidden characters before publication.
        with atomic_output(xmp_file, ".xmp", expected=expected, binary=True, directory=directory, recover=True,
                           validate=lambda: _validate_source(result)) as handle:
            handle.write(content)
        return True
    except (OSError, ExpatError, ValueError) as e:
        logger.warning(f"Could not update {xmp_file.name}: {e}")
        return False


def write_sidecar(
    result: CullResult,
    style: str,
    override: bool = False,
    suggest_ratings: bool = False,
    options: Optional[WriteOptions] = None,
    *, destination=None,
) -> bool:
    if style == "on1":
        return write_on1_sidecar(result, override, suggest_ratings, options)
    if style == "xmp":
        return write_xmp_sidecar(result, override, suggest_ratings, options, destination=destination)
    raise ValueError(f"Unknown sidecar style: {style}")
