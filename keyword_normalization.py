"""Conservative controlled vocabulary for generated descriptive keywords only.

Never pass photographer-authored keywords or People names through this function.
Unknown words are preserved rather than guessed or blindly singularized.
"""
import re
import unicodedata

VERSION = "1"
ALIASES = {
    "child": "children", "kid": "children", "kids": "children",
    "boy": "children", "boys": "children", "girl": "children", "girls": "children",
    "adult": "adults", "woman": "women", "man": "men",
    "outdoor": "outdoors", "indoor": "indoors",
    "tree": "trees", "toy": "toys", "sandal": "sandals",
    "building": "buildings", "window": "windows", "arch": "arches",
    "dandelion": "dandelions", "car": "cars", "chair": "chairs",
    "block": "blocks", "cone": "cones", "shoe": "shoes",
    "book": "books", "flower": "flowers", "vehicle": "vehicles",
    "smile": "smiling", "laugh": "laughing", "hug": "hugging",
    "walk": "walking", "run": "running", "play": "playing",
    "day": "daylight", "icecream": "ice cream", "ice cream cones": "ice cream",
    "spiderman": "spider man", "water park splash pad": "splash pad",
    "splashpad": "splash pad", "waterplay": "water play",
    "wooded": "wooded area", "tshirt": "t shirt", "tee shirt": "t shirt",
    "holding hand": "holding hands", "hold hands": "holding hands",
}
LOW_VALUE = {"background", "foreground", "scene", "image", "photo", "photograph"}
PHRASES = {
    "holding hands": {"hand", "hands", "holding", "walking"},
    "toy fire truck": {"toy", "toys", "truck", "fire truck"},
    "ice cream": {"cones", "cone", "eating", "chocolate"},
    "splash pad": {"water", "water play", "playground", "sprayers", "water spray"},
    "laughing": {"smiling", "laugh", "smile"},
    "playroom": {"toys", "playing", "indoor", "indoors"},
    "group portrait": {"group", "people", "adults", "children"},
}


def normalize_keywords(raw, description="", limit=10):
    cleaned = []
    for item in raw or []:
        if not isinstance(item, str):
            continue
        word = unicodedata.normalize("NFC", item).casefold()
        word = " ".join(word.replace("_", " ").replace("-", " ").split()).strip(" .,;:!?\"'")
        word = ALIASES.get(word, word)
        if word and word not in cleaned and word not in LOW_VALUE and not word.startswith("cullerperson:"):
            cleaned.append(word)
    # Only recover a tightly scoped phrase when explicitly present in the
    # description AND supported by at least one existing keyword.
    desc = unicodedata.normalize("NFC", description or "").casefold()
    desc = " ".join(desc.replace("-", " ").split())
    for phrase, support in PHRASES.items():
        if phrase not in cleaned and support.intersection(cleaned) and re.search(r"\b" + re.escape(phrase) + r"\b", desc):
            cleaned.insert(0, phrase)
    if {"children","adults","women","men"}.intersection(cleaned) and "people" in cleaned:
        cleaned.remove("people")
    if "holding hands" in cleaned:
        cleaned = [x for x in cleaned if x not in {"hand","hands","holding"}]
    return cleaned[:max(0,limit)]
