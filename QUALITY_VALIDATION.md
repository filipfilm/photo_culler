# Quality validation — analysis v4

Goal: reliable archive metadata and conservative technical culling at scale. Keep and
Review are suggestions; Delete is a metadata label, never a file operation.

## Reproduce

Run the unit suite using the interpreter that has the Photo Culler dependencies:

    /opt/homebrew/bin/python3.11 -m pytest -q

For a manually curated set of known-good originals (use a separate source folder):

    /opt/homebrew/bin/python3.11 eval_harness.py /path/to/curated-set --count 25 --with-tags --json-report /tmp/photo-culler-eval.json

The harness makes temporary copies, applies known defects, disables burst grouping
and never changes the source images or their sidecars. It fails on missing/failed
analyses as well as false rejections and missed synthetic defects. The original
set must be independently assessed; simply assuming every original is good
does not measure true false-positive rates. For repeatable comparisons use the
same source set, model and variant generator, and a fresh report filename.

## Observations from initial calibration

- One real street photograph and three synthetic defects: original Keep, blurred
  Review, underexposed Review, overexposed Review. Both exposure variants had
  incorrectly received a soft-focus label in v3; v4 explicitly says uncertain.
- Held-out real images: low-contrast shallow-depth-of-field portrait and indoor
  play scene Keep, visibly soft street portrait Review. These are exploratory
  comparisons, not a statistically representative benchmark.
- The initial low-contrast portrait exposed a false positive; normalized detail
  evidence now prevents the global no-detail heuristic from overriding a sharp
  AI subject judgment. Rechecked on the actual RAW.
- SciPy failed to load during real-image hashing on this Mac; OpenCV DCT hashing
  replaces that dependency. Verified real-file hash output.
- RAW sensor saturation is diagnostic and separate from preview clipping;
  it does not prove complete recoverability. Metadata remains best effort.
- Unit tests cover subject coordinates, orientation, conservative decisions,
  contrast normalization, raw saturation, grouping, and safe file handling.

## Before large-scale runs

Curate a diverse held-out set of at least 100–300 originals: portraits, children,
low-key/night, snow/high-key, landscapes, architecture, deliberate blur, genuine
focus misses, lens obstructions and clipped frames. Include bursts and off-centre
subjects. Measure false-reject and false-review rates separately, plus factual
description/tag correctness. Use different photographs for tuning and final
validation. Start with a read-only CSV/HTML report and check representative
samples before enabling metadata writes.

Confidence and star values are heuristic, not calibrated probabilities. Do not
automatically delete originals based on them. Existing cache entries from the
old analysis version are deliberately invalidated.

## Analysis version 5 — optional capture settings

Read aperture, exposure time, ISO, focal length, approximate focus distance,
exposure compensation, flash, camera and lens when available. JPEG EXIF is
read directly; optional ExifTool enriches the original RAW metadata. Numeric
settings contextualize visual assessment in the overview and focus passes;
they never establish a defect by themselves. Camera/lens strings are saved
in the report but not injected into prompts. No GPS metadata is collected.

Missing EXIF is normal, especially for scanned film. Known scanner model
metadata is excluded. The same visual analysis runs without capture settings;
film grain, scanner artifacts and low contrast are not proof of defocus.
Camera-digitized negatives or slides may retain the copy camera's EXIF:
use --ignore-exif on those batches (including archive_run.py). Automatic
identification of all camera-digitized scans is not possible. The visual-only
and EXIF-aware modes use separate cache keys. Previous v4 results remain intact.

## Analysis v6.1 — deterministic optics and signed exposure compensation

Derive approximate crop factor from physical and 35mm-equivalent focal lengths.
Use a conventional full-frame circle of confusion of 0.03mm, scaled by crop
factor, to calculate hyperfocal distance and near/far DOF limits when a
credible focus distance is available. These are conventional viewing estimates,
not pixel-level sharpness measurements. No actual DOF limits are invented
when distance is missing; close-focus/macro cases omit the limits. The
equivalent aperture applies to DOF comparison, not exposure. Preserve the
computed values in CSV/cache. Missing camera EXIF still works normally.

Regression smoke check (v6): GOPR3364.JPG and GOPR3368.JPG both remain Keep/sharp
and no longer incorrectly attribute shallow DOF to f/2.5. _DSC4201.NEF
remains Keep/sharp with estimated DOF 5.28–6.83 m. The model still sometimes
overstates creative intent or the ability of a fast shutter to freeze motion;
these explanations are not treated as measured facts. Small sample only.

v6.1 explicitly supplies signed EV compensation and prohibits interpreting
its sign as proof of actual over/underexposure. Vancouver EXIF audit: 593
zero, 93 positive, 4 negative. Do not infer creative intent from EXIF alone.

## v7 — editing tasks, subject coverage and orientation

The 340-frame v6.1 snapshot is preserved, with a separate grouped report.
Burst audit: 233 groups (60 multi-frame sequences), 44 near-duplicates and
30 Keep-to-Review demotions. Perceptual hashes describe composition, not
identity of pixels or equality of expressions; never delete on that basis.
Two inspected bursts were visually coherent, but a technically ranked
winner need not be the best moment. No global exact-file deduplication.

RAW underexposure now optionally tests +2 or +3 EV linear development
and checks subject brightness and clipping, then asks the model to compare
the original and trial render. A positive result creates the independent
action keyword Recoverable Underexposure and remains Review. Trial exposure
is an estimate, not a prescribed adjustment. Only report/metadata output;
the RAW file and edits are untouched. Orientation has a four-rotation
verification pass for suspicious frames and a Needs Rotation action keyword.
Multiple subject detail boxes improve group/scene coverage. Face detection
uses three input scales and cross-scale agreement; high confidence single
detections can survive. Tiny or obscured faces may still be missed.

## Archive scaling and one-image lookahead (same v7 analysis)

Archive results commit individually to SQLite; existing v7 JSON caches are
read without creating a second per-photo JSON copy for new results.
CSV export and burst grouping are streamed, with at most 256 members per
pathological burst. HTML and thumbnails are opt-in, limited to 1000 images
by default (5000 maximum). The archive diagnostics log rotates at 5 MiB
with three backups; Ollama's independent logs are not controlled here.
The free-space guard pauses below 10 GiB by default.

One CPU worker prepares the next image, EXIF, perceptual hash, overview
encoding and pixel measurements while the current image is being analysed.
One inference worker only; at most one prepared image waits. The exact
overview JPEG bytes are reused for the metadata pass. No resolution, prompt,
model or photographic thresholds changed. Disable lookahead with --no-prefetch.
On eight real Vancouver files median decode, overview encoding and CV/hash
were 0.507, 0.052 and 0.087 seconds. These are preparation costs, not a measured
end-to-end throughput gain. A synthetic 100,000-result SQLite insertion/export
test completed in 6.5s, peak RSS 100.1 MiB, excluding real image inference.
Face catalogue thumbnails and index still grow with the number of faces.
These scaling measurements do not establish end-to-end inference throughput.
