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

from dataclasses import dataclass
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
    from .safe_output import atomic_output, output_state, reject_alias
except ImportError:
    from decision import suggested_rating
    from models import CullResult
    from provenance import source_matches
    from safe_output import atomic_output, output_state, reject_alias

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


def _options_for(
    result: CullResult, options: Optional[WriteOptions], suggest_ratings: bool
) -> WriteOptions:
    if options is not None:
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



def write_on1_sidecar(
    result: CullResult,
    override: bool = False,
    suggest_ratings: bool = False,
    options: Optional[WriteOptions] = None,
) -> bool:
    """Update the .on1 sidecar beside a photo. Returns False when there is none."""
    opts = _options_for(result, options, suggest_ratings)
    on1_file = result.filepath.with_suffix(".on1")
    try:
        expected = output_state(on1_file, ".on1")
        reject_alias(on1_file, result.filepath)
        if expected is None:
            return False
        data = json.loads(on1_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read {on1_file.name}: {e}")
        return False

    if not isinstance(data, dict) or not isinstance(data.get("photos"), dict):
        logger.warning("Unexpected ON1 document structure in %s", on1_file.name)
        return False
    photos = data["photos"]
    filename = result.filepath.name
    photo_data = next(
        (entry for entry in photos.values() if isinstance(entry, dict) and entry.get("name") == filename), None
    )
    if photo_data is None:
        return False

    metadata = photo_data.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        logger.warning("Unexpected ON1 metadata in %s", on1_file.name)
        return False
    existing = metadata.get("Keywords", [])
    if not isinstance(existing, list) or not all(isinstance(kw, str) for kw in existing):
        return False
    keywords = [
        kw for kw in existing
        if not (opts.culler_keywords if _is_culler_keyword(kw) else override and opts.keywords)
    ]

    if override and opts.keywords:
        # ON1 regenerates its own keywords from these classifications, so leaving them
        # in place would undo the override on the next catalogue refresh.
        ml_classes = photo_data.get("ml_classes")
        if isinstance(ml_classes, dict) and isinstance(ml_classes.get("classifications"), list):
            ml_classes["classifications"] = [
                c for c in ml_classes["classifications"]
                if not isinstance(c, dict) or c.get("type") not in ("ONPanopticSegmenterV0", "PartialLabelingCSL")
            ]

    if opts.keywords and result.metrics.keywords:
        keywords.extend(result.metrics.keywords[:8])
    if opts.culler_keywords:
        keywords.extend(culler_keywords(result))

    # With both keyword sources switched off there is nothing to add, so the field is
    # left exactly as ON1 wrote it rather than being rewritten with the stripped copy.
    if opts.keywords or opts.culler_keywords:
        metadata["Keywords"] = _deduplicated(keywords)

    description = result.metrics.description
    if opts.description and description and (
        override or opts.force_description or not metadata.get("Description")
    ):
        metadata["Description"] = description

    # Same rule as the XMP writer: only fill an empty slot, unless told otherwise.
    if opts.rating is not None and (opts.force_rating or not metadata.get("Rating")):
        metadata["Rating"] = opts.rating

    if opts.analysis:
        metadata["PhotoCullerAnalysis"] = analysis_block(result)
    metadata["MetadataDate"] = datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    metadata.setdefault("MetadataDateOffset", 0)

    try:
        with atomic_output(on1_file, ".on1", expected=expected,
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
    about = descriptions[0].getAttributeNS(RDF, "about")
    if any(not entry.getAttributeNS(RDF, "about") for entry in descriptions):
        about = ""
    return [entry for entry in descriptions if entry.getAttributeNS(RDF, "about") == about]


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
        descriptions = _resource_descriptions(minidom.parse(str(xmp_file)))
        for entry in descriptions:
            ratings = _children(entry, XMP, "Rating")
            rating = entry.getAttributeNS(XMP, "Rating") or (_text(ratings[0]) if ratings else "")
            if rating and existing["rating"] is None:
                existing["rating"] = rating
            for subject in _children(entry, DC, "subject"):
                for bag in _children(subject, RDF, "Bag"):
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


def xmp_path_for(photo: Path) -> Path:
    """Where this photo's XMP sidecar lives.

    Two conventions are in the wild: photo.xmp (Adobe, Lightroom, ON1) and photo.NEF.xmp
    (darktable and others). Writing the wrong one leaves a second sidecar competing with
    the catalogue's, and the photographer's existing keywords sit in a file we never
    read. So an existing sidecar always wins, and otherwise we follow Adobe.
    """
    replaced = photo.with_suffix(".xmp")
    appended = Path(str(photo) + ".xmp")

    if replaced.exists() or replaced.is_symlink():
        return replaced
    if appended.exists() or appended.is_symlink():
        return appended
    return replaced


def write_xmp_sidecar(
    result: CullResult,
    override: bool = False,
    suggest_ratings: bool = False,
    options: Optional[WriteOptions] = None,
) -> bool:
    """Write a .xmp sidecar next to the photo, preserving existing user metadata."""
    opts = _options_for(result, options, suggest_ratings)
    xmp_file = xmp_path_for(result.filepath)
    try:
        expected = output_state(xmp_file, ".xmp")
        reject_alias(xmp_file, result.filepath)
        doc = minidom.parse(str(xmp_file)) if expected is not None else minidom.parseString(NEW_XMP)
        descriptions = _resource_descriptions(doc)
        primary = descriptions[0]
        if expected is None:
            title = _append(primary, DC, "dc", "title")
            alt = _append(title, RDF, "rdf", "Alt")
            _append(alt, RDF, "rdf", "li", result.filepath.stem, "x-default")

        if opts.keywords or opts.culler_keywords:
            subjects = [item for entry in descriptions for item in _children(entry, DC, "subject")]
            bags = [bag for item in subjects for bag in _children(item, RDF, "Bag")]
            if any(entry.hasAttributeNS(DC, "subject") for entry in descriptions):
                raise ValueError("Unsupported compact XMP keyword representation")
            if subjects and any(not _children(item, RDF, "Bag") and (
                _text(item).strip() or any(child.nodeType == Node.ELEMENT_NODE for child in item.childNodes)
            ) for item in subjects):
                raise ValueError("Unsupported XMP keyword representation")
            if not bags:
                subject = subjects[0] if subjects else _append(primary, DC, "dc", "subject")
                bags = [_append(subject, RDF, "rdf", "Bag")]
            preserved = []
            for bag in bags:
                for li in _children(bag, RDF, "li"):
                    keyword = _text(li)
                    selected = opts.culler_keywords if _is_culler_keyword(keyword) else override and opts.keywords
                    if selected:
                        bag.removeChild(li)
                    else:
                        preserved.append(keyword)
            additions = []
            if opts.keywords and result.metrics.keywords:
                additions.extend(result.metrics.keywords[:8])
            if opts.culler_keywords:
                additions.extend(culler_keywords(result))
            seen = {word.strip().lower() for word in preserved}
            for kw in _deduplicated(additions):
                if kw.strip().lower() not in seen:
                    _append(bags[0], RDF, "rdf", "li", kw)

        if opts.description:
            fields = [(entry, item) for entry in descriptions
                      for item in _children(entry, DC, "description")]
            compact = [entry for entry in descriptions if entry.hasAttributeNS(DC, "description")]
            text = result.metrics.description or f"PhotoCuller: {result.decision}"
            filled = any(entry.getAttributeNS(DC, "description").strip() for entry in compact)
            filled = filled or any(_text(item).strip() or any(
                _text(li).strip() for li in item.getElementsByTagNameNS(RDF, "li")
            ) for _, item in fields)
            if override or opts.force_description or not filled:
                if compact and not fields:
                    _set_attribute(compact[0], DC, "dc", "description", text)
                else:
                    field = fields[0][1] if fields else _append(primary, DC, "dc", "description")
                    alts = _children(field, RDF, "Alt")
                    if not alts and _text(field).strip():
                        for child in list(field.childNodes):
                            if child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE):
                                field.removeChild(child)
                        field.appendChild(doc.createTextNode(text))
                    else:
                        alt = alts[0] if alts else _append(field, RDF, "rdf", "Alt")
                        default = next((li for li in _children(alt, RDF, "li")
                                        if li.getAttributeNS(XML, "lang") == "x-default"), None)
                        if default is not None:
                            while default.firstChild:
                                default.removeChild(default.firstChild)
                            default.appendChild(doc.createTextNode(text))
                        else:
                            _append(alt, RDF, "rdf", "li", text, "x-default")

        if opts.rating is not None:
            attributes = [entry for entry in descriptions if entry.hasAttributeNS(XMP, "Rating")]
            elements = [item for entry in descriptions for item in _children(entry, XMP, "Rating")]
            values = [entry.getAttributeNS(XMP, "Rating").strip() for entry in attributes]
            values.extend(_text(item).strip() for item in elements)
            if opts.force_rating or not any(value and value != "0" for value in values):
                for entry in attributes or ([primary] if not elements else []):
                    _set_attribute(entry, XMP, "xmp", "Rating", opts.rating)
                for item in elements:
                    while item.firstChild:
                        item.removeChild(item.firstChild)
                    item.appendChild(doc.createTextNode(str(opts.rating)))

        if opts.analysis:
            for entry in descriptions:
                for attr in list(entry.attributes.values()):
                    if attr.namespaceURI == XMP_NAMESPACE:
                        entry.removeAttributeNode(attr)
            for key, value in analysis_block(result).items():
                _set_attribute(primary, XMP_NAMESPACE, "photoculler", _camel(key), value)
            instructions = [item for entry in descriptions
                            for item in _children(entry, PHOTOSHOP, "Instructions")]
            compact = [entry for entry in descriptions if entry.hasAttributeNS(PHOTOSHOP, "Instructions")]
            summary = analysis_summary(result)
            if not instructions and not compact:
                _append(primary, PHOTOSHOP, "photoshop", "Instructions", summary)
            for item in instructions:
                if _text(item).startswith("PhotoCuller: "):
                    while item.firstChild:
                        item.removeChild(item.firstChild)
                    item.appendChild(doc.createTextNode(summary))
            for entry in compact:
                if entry.getAttributeNS(PHOTOSHOP, "Instructions").startswith("PhotoCuller: "):
                    _set_attribute(entry, PHOTOSHOP, "photoshop", "Instructions", summary)
        _set_attribute(primary, XMP, "xmp", "ModifyDate", datetime.now().strftime("%Y-%m-%dT%H:%M:%S"))
        content = doc.toxml(encoding="utf-8")
        minidom.parseString(content)  # Reject XML-forbidden characters before publication.
        with atomic_output(xmp_file, ".xmp", expected=expected, binary=True,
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
) -> bool:
    if style == "on1":
        return write_on1_sidecar(result, override, suggest_ratings, options)
    if style == "xmp":
        return write_xmp_sidecar(result, override, suggest_ratings, options)
    raise ValueError(f"Unknown sidecar style: {style}")
