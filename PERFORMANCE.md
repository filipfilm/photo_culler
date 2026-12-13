# Performance, hardware and quality limitations

[Back to README](README.md) · [Install guide](INSTALL.md)

Photo Culler is an experimental photographic assistant. Its purpose is to reduce
administration and highlight candidates for review, not replace the photographer.
Use copies for initial trials and keep the original photographs and metadata backed up.

## Choose a model that fits your Mac

The most useful constraint is **unified memory**, not the number of GPU cores
alone. Ollama must store model weights, context, vision encoder buffers and
runtime allocations alongside macOS and any other applications.

| Mac memory | Suggested starting point | Notes |
| --- | --- | --- |
| 8 GB | CPU-only fast mode; People on small folders | Avoid loading large VLMs. 4B is experimental, not reliable culling. |
| 16 GB | 8B with one worker; fall back to fast mode if swapping | Close other memory-heavy apps. |
| 24 GB | 8B | Good headroom relative to 16 GB; not benchmarked here. |
| 32 GB | 8B first; trial 30B cautiously | 20 GB weights alone do not guarantee sufficient memory. |
| 48–64 GB+ | 30B-A3B instruct | 64 GB M4 Max is the tested reference system. |

These are conservative recommendations, **not measured requirements** for every
machine. Fanless Air models, older Apple Silicon and Intel Macs can be much slower.
No Intel or low-memory Mac benchmark has been performed. For 8 GB systems, fast
mode can help with basic technical triage without the vision model, but cannot
provide equivalent subject-aware interpretation, captions or keywords.

```sh
# Model-free triage; Keep/Review only.
python culler_universal.py ~/Pictures/TestShoot --fast --workers 2 --dry-run --detail

# Skip the descriptive tagging pass for quicker interactive quality review.
python culler_universal.py ~/Pictures/TestShoot --model qwen3-vl:8b-instruct --workers 1 --no-tags --dry-run --detail
```

The archive runner always performs accurate analysis with tags and face
scanning; the example CLI flags are not archive runner options.

## Model comparison: small controlled experiment

An earlier experiment on the M4 Max / 64 GB used eight photographs and 24
synthetic degraded variants (blur, severe underexposure, severe overexposure).
These were **raw model verdicts**, before the current conservative decision layer.

| Model | Approx. weights | Good originals given Delete | Degraded variants not approved | Seconds/photo (triage only) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-VL 4B instruct | 3.3 GB | 0/8 | 3/24 | 3.8 |
| Qwen3-VL 8B instruct | 6.1 GB | 0/8 | 12/24 | 6.6 |
| Qwen3-VL 30B-A3B instruct | 20 GB | 0/8 | 23/24 | 5.5 |
| Gemma 4 31B | 19 GB | 1/8 | 17/24 | 14.0 |

A repeated trial changed the 30B count to 24/24. This is a small, deliberately
easy test, not a representative photographic benchmark or a guarantee of
general accuracy. The 30B mixture-of-experts model was both faster and more
useful than the 8B in this particular comparison; smaller weights do not always
mean faster end-to-end inference. 4B frequently missed obvious defects and is
not recommended for production culling.

The 30B is the best-tested model for the reference machine. Other models,
quantizations, versions and hardware can behave differently.

## Full archive throughput: real photographs

A completed v9 run used Qwen3-VL 30B-A3B instruct (~20 GB), Ollama 0.40.22,
M4 Max / 64 GB, one model request, 8,192-token context, descriptions/keywords,
face scanning and experimental eye focus.

| Measurement | Observed |
| --- | ---: |
| Photographs | 690 (680 Nikon RAW, 10 GoPro JPEG) |
| Total elapsed | About 2 h 56 min |
| Mean per-photo quality processing | 14.47 s |
| Median per-photo quality processing | 14.46 s |
| Face observations | 1,310 |
| Corrected burst groups (multi-frame) | 109 |
| Flagged near-duplicates | 64 |
| Final grouped Keep / Review / Delete | 421 / 269 / 0 |

Original capture timestamps were repaired in a separate database snapshot before
the corrected grouping report. The initial raw quality decisions were 461 Keep
and 229 Review; grouping demoted 40 Keeps to Review. The numbers describe
classifications, not independently verified correctness.

At 14.47 s/photo, pure quality processing of 10,000 frames would take around
40 hours; 100,000 around 17 days continuously, excluding inventory, face scan,
setup, export, interruptions and thermal changes. Such large runs have not been
validated end to end. Archive checkpoints allow compatible work to resume,
rather than demanding one uninterrupted session.

## Thermals and throttling

Sustained vision inference is different from a short benchmark. On the reference
machine, early long runs reached a reported GPU temperature near 102°C while
the observed GPU clock dropped from approximately 1.5 GHz to 338 MHz. Throughput
became severely inconsistent. These are observations of the sampled sensor and
clock, not universal temperature limits or evidence of hardware damage.

After manual cooling adjustments, a stable segment of a prior full run averaged
roughly 14.78 seconds/photo. The subsequent v9 run averaged 14.47 seconds/photo.
Compare sustained, stable runs, not an isolated throttled worst case. The tests
were not controlled fan-speed experiments, so they cannot isolate how much
improvement came from software versus cooling, environment or workload.

On actively cooled Macs:

- Leave air intake/exhaust clear; keep ambient conditions reasonable.
- Start with one inference worker and one loaded vision model.
- Watch Activity Monitor's memory pressure and swap, and sustained seconds/photo.
- Let macOS manage cooling by default. If performance falls substantially,
  pause the run, allow the machine to cool, and resume the same checkpoint.
- Optional fan-management utilities are separate from this project; do not
  disable thermal safeguards or treat one machine's fan settings as universal.
  Photo Culler does not set fan curves or control fans automatically.

Fanless MacBook Air models cannot increase fan speed. Choose smaller workloads,
shorter sessions and lighter models; throttling is possible even with no memory
pressure.

### Optional telemetry

The archive runner can record read-only hardware samples with
[macmon](https://github.com/vladkens/macmon). If available for your Mac:

```sh
brew install macmon
macmon --help
python archive_run.py ~/Pictures/TestShoot --output ~/PhotoCullerRuns/thermal-test \
  --model qwen3-vl:8b-instruct --telemetry
```

Install the face models first. Omit `--telemetry` if macmon is not installed
or cannot read sensors. The runner invokes `macmon pipe -i 100 -s 0` and
writes bounded local JSONL logs; availability of individual metrics varies.
Review GPU frequency, active ratio, power, temperature, fans and memory over
time rather than a single snapshot. Logs include private filenames in timing
records. Telemetry is diagnostic only; it does not automatically throttle,
change power settings or adjust fans.

### Avoid memory-driven slowdown

The reference implementation asks for an 8,192-token context and defaults to
one worker for the model. An earlier oversized context increased observed
resident memory from roughly 20 GB to 46 GB. Additional parallel slots can
multiply context allocations and drive the machine into swap. More parallel
requests are not inherently faster. For a fresh install, use the defaults,
measure a 20–50 image sample and compare sustained throughput.

## Quality caveats: real photos, not synthetic defects

The latest exploratory comparison used two non-overlapping held-out samples
of 20 and 30 real photographs. A separate AI-assisted visual reference was
recorded before retrieving the stored culler predictions. This reference used
full-frame and manually selected detail previews; it is subjective, not
photographer-verified optical ground truth.

| Metric, combined 50 photographs | Prior v7 | v9 |
| --- | ---: | ---: |
| Keep/Review agreement | 36/50 (72%) | 37/50 (74%) |
| Coarse focus-category agreement | 35/50 (70%) | 35/50 (70%) |
| Exact focus-category agreement | 19/50 (38%) | 19/50 (38%) |

There is no convincing overall accuracy improvement in such a small comparison.
On the later 30-photo sample alone, v9 missed seven reference Review frames
and assigned Review to one reference Keep. The vision model may misread blur,
critical eye focus, small faces, framing, and exposure. It can miss relevant
subjects or describe the wrong action. Dark or intentionally soft photographs
are especially challenging. Confidence and suggested stars are heuristic.

Other important caveats:

- **RAW exposure:** an embedded JPEG is a rendering, not sensor ground truth.
  Recovery tests are conservative; clipping or an inconclusive result does
  not prove a RAW cannot be recovered.
- **Focus:** native-preview crops and edge measurements are not calibrated optical
  resolution tests. Motion blur, shallow DOF and intentional softness are hard
  to distinguish.
- **Bursts:** timestamp + perceptual hash grouping is not archive-wide duplicate
  detection. Missing original time requires identical decoded pixels to group.
  The technically strongest frame is not necessarily the most expressive.
  Experimental VLM comparisons of five pairs were order-inconsistent on two;
  expression-based winner selection is not enabled automatically.
- **Descriptions:** generic, inaccurate, redundant or missing tags are possible.
  Normalization reduces vocabulary fragmentation but is not semantic verification.
  Existing unrelated tags are not automatically cleaned up.
- **People:** similarity is not an identity probability; broad groups can mix
  people. Explicit human naming is required. Preview/consolidation uses bounded
  exact grouping (5,000 observations), and the large-archive workflow still
  needs scale validation.
- **Formats:** the full run contained RAW and JPEG. A separate sample of 20
  phone/JPEG files decoded in fast mode, including 15 files with misleading
  HEIC suffixes that were actually JPEG. Actual HEIC is covered by synthetic
  decoder tests, not a representative real-device corpus.

The conservative policy is to prefer Review when uncertain. In v9, blur by
itself does not justify Delete; the narrow remaining Delete case requires a
near-blank rendered photograph and corroborating model evidence. No classification
causes deletion of an original. Use the [quality validation history](QUALITY_VALIDATION.md)
and [evaluation harness](eval_harness.py) to design your own held-out evaluation.
