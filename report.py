#!/usr/bin/env python3
"""Visual contact-sheet report for a culling run.

A CSV answers "what did it decide"; it cannot answer "was it right". At the scale this
tool is meant for, checking the verdicts means looking at the photographs, so this turns
a run's CSV into a single HTML page: every reject with a large thumbnail and its
reasons, the Review pile split into burst alternates versus genuinely flagged frames,
and the Keeps as a grid for spot-checking. Each thumbnail links to the original file.

    python report.py ~/Photos/Shoot                 # latest CSV in Shoot/cull_runs/
    python report.py ~/Photos/Shoot/cull_runs/cull_20260725_112928.csv

The report and its thumbnails are written next to the CSV. Thumbnails come from the
embedded RAW previews, so a few thousand photographs take minutes, not hours.
"""

from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
import csv
import hashlib
import sys
from collections import Counter
from urllib.parse import quote

import click
from tqdm import tqdm

try:
    from .extractor import RawThumbnailExtractor
    from .provenance import source_matches
    from .safe_output import atomic_output, output_state, reject_alias
except ImportError:
    from extractor import RawThumbnailExtractor
    from provenance import source_matches
    from safe_output import atomic_output, output_state, reject_alias

THUMB_EDGE = 360
THUMB_QUALITY = 82

CSS = """
body { font-family: -apple-system, system-ui, sans-serif; margin: 0; padding: 24px;
       background: #16181d; color: #d7dae0; }
h1 { font-size: 20px; } h2 { font-size: 16px; margin: 28px 0 4px; }
h2 .count { color: #8a919e; font-weight: normal; }
p.note { color: #8a919e; margin: 2px 0 12px; font-size: 13px; }
.summary { display: flex; gap: 18px; margin: 10px 0 6px; flex-wrap: wrap; }
.summary div { padding: 8px 14px; border-radius: 8px; background: #1f232b; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
        gap: 10px; }
.grid.big { grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); }
.card { background: #1f232b; border-radius: 8px; overflow: hidden; }
.card img { width: 100%; height: 170px; object-fit: cover; display: block; }
.grid.big .card img { height: 250px; }
.card .body { padding: 7px 9px 9px; font-size: 12px; }
.card .name { font-weight: 600; }
.card .issues { color: #e0b060; margin-top: 3px; }
.card .subject { color: #8a919e; margin-top: 3px; }
.delete .name::before { content: "🔴 "; } .review .name::before { content: "🟡 "; }
.keep .name::before { content: "🟢 "; } .failed .name::before { content: "⚫ "; }
a { color: inherit; text-decoration: none; }
details { margin: 8px 0 20px; } summary { cursor: pointer; color: #8a919e; }
.missing { height: 170px; display: flex; align-items: center; justify-content: center;
           color: #555; background: #14161a; }
"""


def find_csv(target: Path) -> Path:
    if target.is_file():
        return target
    candidates = sorted((target / "cull_runs").glob("cull_*.csv"))
    if not candidates:
        raise click.ClickException(
            f"No cull_runs/cull_*.csv found under {target}. Run the culler first."
        )
    return candidates[-1]


def thumb_name(filepath: str, fingerprint: str = "") -> str:
    return hashlib.sha256(f"thumb-v2:{fingerprint}:{filepath}".encode()).hexdigest() + ".jpg"


def build_thumbs(rows, thumbs_dir: Path, workers: int = 8):
    if thumbs_dir.is_symlink():
        raise ValueError(f"Thumbnail output directory is a symlink: {thumbs_dir}")
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    extractor = RawThumbnailExtractor(enrich_exif=False)

    def one(row):
        source = Path(row["filepath"])
        fingerprint = row.get("source_fingerprint")
        if not source_matches(source, fingerprint):
            return
        destination = thumbs_dir / thumb_name(row["filepath"], fingerprint)
        reject_alias(destination, source)
        if output_state(destination, ".jpg") is not None:
            return
        image = extractor.extract(source)
        if image is None:
            return
        image = image.convert("RGB")
        image.thumbnail((THUMB_EDGE, THUMB_EDGE))
        def still_current():
            if not source_matches(source, fingerprint):
                raise ValueError(f"Photo changed during thumbnail generation: {source}")
        with atomic_output(destination, ".jpg", expected=None, binary=True, validate=still_current) as handle:
            image.save(handle, format="JPEG", quality=THUMB_QUALITY)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(tqdm(pool.map(one, rows), total=len(rows), desc="Thumbnails", unit="img"))


def card(row, thumbs_dir_name: str, big: bool = False) -> str:
    decision = escape(row["decision"].lower())
    thumb = f"{quote(thumbs_dir_name, safe='')}/{thumb_name(row['filepath'], row.get('source_fingerprint', ''))}"
    issues = escape(row.get("issues", ""))
    subject = escape(row.get("subject", "") or row.get("description", "")[:80])
    tooltip = escape(row.get("description", ""))

    burst = ""
    if row.get("burst_size", "1") not in ("", "1"):
        role = "best" if row.get("best_of_burst") == "yes" else "alt"
        burst = f" · burst {role} of {escape(row['burst_size'])}"

    stale = row.get("source_stale", False)
    uri = escape(Path(row["filepath"]).absolute().as_uri())
    opening = (f'<div class="card {decision}">' if stale else
               f'<a class="card {decision}" href="{uri}" title="{tooltip}">')
    return (
        opening
        + (f'<img src="{escape(thumb)}" loading="lazy" alt="">' if thumbs_dir_name
           and row.get("source_fingerprint") and not stale else '')
        + ('<p class="note">Source changed or unavailable</p>' if stale else '')
        + f'<div class="body"><div class="name">{escape(row["filename"])}'
        f' <span style="color:#8a919e">({escape(row["confidence"])}{burst})</span></div>'
        + (f'<div class="issues">{issues}</div>' if issues else "")
        + (f'<div class="subject">{subject}</div>' if subject else "")
        + ("</div></div>" if stale else "</div></a>")
    )


def render(rows, thumbs_dir_name: str, csv_path: Path, limited=False, summary=None) -> str:
    deletes = [r for r in rows if r["decision"] == "Delete"]
    failed = [r for r in rows if r["decision"] == "Failed"]
    keeps = [r for r in rows if r["decision"] == "Keep"]
    review = [r for r in rows if r["decision"] == "Review"]
    burst_alts, flagged = [], []
    for row in review:
        issues = row.get("issues", "")
        (burst_alts if "burst of" in issues or "near-duplicate" in issues else flagged).append(row)

    sections = [f"""
<h1>Culling report</h1>
<p class="note">{escape(str(csv_path))} · Click an available source to open it. {"Limited preview; full results in CSV." if limited else ""}</p>
<div class="summary">
  <div>🟢 Keep {len(keeps)}</div><div>🟡 Review {len(review)}
  <span style="color:#8a919e">({len(burst_alts)} burst alternates)</span></div>
  <div>🔴 Delete {len(deletes)}</div><div>⚫ Failed {len(failed)}</div>
</div>"""]

    if summary is not None:
        totals = summary["counts"]
        sections.append(
            f'<p class="note">Archive totals: {summary["exported"]} CSV rows, '
            f'{totals.get("Failed", 0)} failed, {totals.get("Pending", 0)} pending quality, '
            f'{totals.get("Tags pending", 0)} pending tags, '
            f'{totals.get("Eye geometry pending", 0)} pending eye refresh, '
            f'{summary["omitted_active"]} active photos omitted from CSV, '
            f'{max(0, summary["exported"] - len(rows))} CSV rows outside this preview.</p>'
        )

    sections.append(f'<h2>Rejects <span class="count">{len(deletes)}</span></h2>'
                    '<p class="note">Tagged PhotoCuller:Delete. Files untouched — every one '
                    'deserves a look before you act in your catalogue.</p>'
                    '<div class="grid big">'
                    + "".join(card(r, thumbs_dir_name, big=True) for r in deletes)
                    + "</div>")

    flagged.sort(key=lambda r: r.get("issues", ""))
    sections.append(f'<h2>Flagged for review <span class="count">{len(flagged)}</span></h2>'
                    '<p class="note">Sorted by issue so similar problems sit together.</p>'
                    '<div class="grid">'
                    + "".join(card(r, thumbs_dir_name) for r in flagged) + "</div>")

    sections.append(f'<h2>Burst alternates <span class="count">{len(burst_alts)}</span></h2>'
                    '<p class="note">A stronger frame of the same moment is already in Keep.</p>'
                    f'<details><summary>show {len(burst_alts)} frames</summary><div class="grid">'
                    + "".join(card(r, thumbs_dir_name) for r in burst_alts)
                    + "</div></details>")

    sections.append(f'<h2>Keeps <span class="count">{len(keeps)}</span></h2>'
                    f'<details open><summary>show {len(keeps)} frames</summary><div class="grid">'
                    + "".join(card(r, thumbs_dir_name) for r in keeps) + "</div></details>")

    if failed:
        sections.append(f'<h2>Failed to analyse <span class="count">{len(failed)}</span></h2>'
                        '<div class="grid">'
                        + "".join(card(r, thumbs_dir_name) for r in failed) + "</div>")

    return (f"<!doctype html><meta charset='utf-8'><title>Culling report</title>"
            f"<style>{CSS}</style>" + "".join(sections))


def generate_report(csv_path: Path, workers: int = 2, thumbnails: bool = False, limit: int = 1000,
                    summary=None, *, exclusive=False) -> Path:
    if not 1 <= limit <= 5000:
        raise ValueError("Report limit must be 1–5000")
    report_path = csv_path.with_suffix(".html")
    thumbs_dir = csv_path.parent / (csv_path.stem + "_thumbs")
    expected = None if exclusive else output_state(report_path, ".html")
    reject_alias(report_path, csv_path)
    rows, counts = [], Counter()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for field, value in row.items():
                if value is None:
                    row[field] = ""
                elif row.get("csv_text_encoding") == "apostrophe-v1" and isinstance(value, str):
                    row[field] = value.removeprefix("'")
            reject_alias(report_path, Path(row["filepath"]))
            counts[row["decision"]] += 1
            if len(rows) < limit:
                fingerprint = row.get("source_fingerprint")
                row["source_stale"] = bool(fingerprint and not source_matches(row["filepath"], fingerprint))
                rows.append(row)
    total = sum(counts.values())
    if not total and summary is None:
        raise click.ClickException(f"{csv_path} contains no results")
    if summary is None:
        summary = {"exported": total, "counts": counts, "omitted_active": 0}
    if thumbnails:
        build_thumbs(rows, thumbs_dir, min(4, max(1, workers)))
    with atomic_output(report_path, ".html", expected=expected, recover=True) as handle:
        handle.write(render(rows, thumbs_dir.name if thumbnails else "", csv_path, total > limit, summary))
    return report_path


@click.command()
@click.argument("target",type=click.Path(exists=True))
@click.option("--workers",default=2,help="Parallel thumbnail extraction (maximum four).")
@click.option("--limit",default=1000,type=click.IntRange(1,5000),help="Maximum report photos.")
@click.option("--thumbnails/--no-thumbnails",default=False,help="Save report image previews (default off).")
def main(target,workers,limit,thumbnails):
    """Build a bounded HTML review report from a culling run's CSV."""
    csv_path=find_csv(Path(target))
    report_path=generate_report(csv_path,workers,thumbnails,limit)
    print(f"Report: {report_path}\nOpen it with: open '{report_path}'")


if __name__ == "__main__":
    main()
