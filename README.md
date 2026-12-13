# Photo Culler

**A local-first photographic archive assistant for macOS.** Spend less time sorting
photographs and more time choosing the ones that matter.

Photo Culler combines a local vision-language model, conventional image measurements,
capture metadata and an optional face catalogue. It proposes technical culling
decisions, descriptions, searchable keywords, burst selections and confirmed people
tags. It works alongside ON1 Photo RAW and applications that read XMP sidecars.

> **Nothing deletes your photographs.** Delete is a suggested classification, not a
> file operation. Always make the final selection yourself. AI judgments, focus
> measurements and face groupings can all be wrong.

| Documentation | Start here |
| --- | --- |
| [Installation guide](INSTALL.md) | Fresh installation, Python, dependencies, models and ON1 |
| [Performance and limitations](PERFORMANCE.md) | Memory, smaller Macs, benchmarks, thermals and quality |
| [People Archive](PEOPLE.md) | Face scanning, naming, matching and metadata |
| [Ollama setup](OLLAMA_SETUP.md) | Local inference and troubleshooting |
| [Quality validation](QUALITY_VALIDATION.md) | Historical experiments and current caveats |
| [Technical audit](AUDIT_IMPLEMENTATION.md) | Checkpoints, safety, provenance and recovery |

## What it does

- **Technical triage:** Keep, Review, or Delete suggestions, with reasons and
  independent sharpness and exposure measurements. Failed analysis is not disguised
  as a valid result.
- **Subject-aware focus:** overview, subject crop and native-preview detail patches;
  experimental eye crops in the archive runner. A preview is not the RAW sensor image.
- **Exposure and editing clues:** clipping, RAW recovery evidence, rotation and
  framing. These are suggestions, not edits to original files.
- **Automatic descriptions and keywords:** searchable, normalized vocabulary.
  No personal names are guessed by the language model.
- **Burst organization:** capture timestamps and visual similarity identify
  near-duplicates; technical ranking can demote redundant Keeps to Review.
- **People Archive:** local face detection and embeddings, interactive anonymous
  grouping, confirmed names, and additional match suggestions.
- **Resumable archive analysis:** SQLite checkpoints, stage retries, CSV exports,
  optional HTML reports and read-only hardware telemetry.
- **Interactive ON1 integration:** review and edit proposed metadata before
  explicitly publishing it to existing ON1 sidecars and/or XMP.

## Choose your workflow

```mermaid
flowchart TD
    A["Original photographs (read only)"] --> B["Quality analysis: local VLM + image measurements"]
    A --> C["People: local YuNet + SFace"]
    B --> D["CSV / resumable quality database"]
    C --> E["Anonymous groups and match suggestions"]
    E --> F["Photographer confirms names"]
    D --> G["Review metadata"]
    F --> H["Publish confirmed People keywords"]
    G --> I["Approved XMP / ON1 sidecars"]
    H --> I
    I --> J["Search and review in your photo application"]
```

| Interface | Use it for | Writes photo metadata? |
| --- | --- | --- |
| Folder CLI | Small or medium shoots, unattended quality tagging | Yes, unless dry run |
| Archive runner | Large resumable analysis and reports | No; report/database output only |
| ON1 review app | A selection you want to inspect and edit interactively | Only on Write metadata |
| People Archive | Finding recurring people across folders | On explicit name/clear confirmation or publish |

The interfaces share the analysis components, but are not interchangeable. In
particular, the archive runner's CSV is not automatically imported into ON1, and
the quality-review plugin does not automatically scan faces into People Archive.

## Quick start

See [INSTALL.md](INSTALL.md) for all prerequisites and model downloads. On a
configured Apple Silicon Mac, open Terminal in the checkout:

```sh
source .venv/bin/activate
python vision.py qwen3-vl:8b-instruct
python culler_universal.py ~/Pictures/TestShoot --model qwen3-vl:8b-instruct --dry-run --detail
```

Use a small folder of **copies** for your first test. Dry run prints proposals but
does not write photo sidecars, reports or caches. Accurate mode requires a local
vision model; CPU-only fast mode does not.

```sh
# CPU-only preview, no model required.
python culler_universal.py ~/Pictures/TestShoot --fast --dry-run --detail

# Generate XMP keywords and reports after reviewing the trial.
python culler_universal.py ~/Pictures/TestShoot --model qwen3-vl:8b-instruct --report

# ON1: update .on1 sidecars that already exist.
python culler_on1.py ~/Pictures/TestShoot --model qwen3-vl:8b-instruct
```

Supported by default: NEF, CR2/CR3, ARW, DNG, RAF, RW2, ORF, JPEG and HEIC/HEIF,
subject to decoder support. RAW requires rawpy; HEIC/HEIF requires pillow-heif.
The interactive plugin also handles TIFF/PSD when its decoder can read them.
Film scans are supported; use `--ignore-exif` when the EXIF describes the camera
that digitized the film rather than the original exposure.

## Large, resumable archive runs

Install the face models as described in [INSTALL.md](INSTALL.md) first: the
archive runner includes a face scan, even without the experimental eye-focus flag.

```sh
python archive_run.py ~/Pictures/MyArchive \
  --model qwen3-vl:30b-a3b-instruct \
  --output ~/PhotoCullerRuns/my-archive \
  --db "$HOME/Library/Application Support/PhotoCuller/people_archive.sqlite3" \
  --eye-focus
```

Choose a model appropriate for your memory. Repeat the same command with the
same model, folder and configuration to resume. Keep the two SQLite databases:
the quality checkpoint is separate from the People catalogue. Archive v9
validates model identity and file provenance; incompatible checkpoints are not
silently reused. See [recovery notes](AUDIT_IMPLEMENTATION.md#compatibility-and-recovery).

The runner exports a timestamped quality CSV, summary JSON and logs, not photo
metadata. `--html-report` adds a limited report; `--report-thumbnails` opts into
saved preview images. The default free-space reserve is 10 GiB. Keep outputs
private, since they contain filenames, descriptions and potentially thumbnails.

## People Archive

After installing the face models:

```sh
python people.py scan ~/Pictures/TestShoot
python people.py review
```

The default database is in `~/Library/Application Support/PhotoCuller/`.
A fresh installation uses `people.sqlite3` unless `people_archive.sqlite3`
already exists. Use `--db /path/to/people.sqlite3` **before** the subcommand
to select a catalogue explicitly. Use the same database for later scans.

- **Unnamed:** browse and verify anonymous face groups. Filter by minimum
  appearances (slider or typed number). Adjust similarity from 0 to 1 for
  reversible preview grouping; the grid updates after releasing the slider.
- **People:** browse confirmed names across folders.
- **Matches:** find additional candidates using previously confirmed examples.
  Reject incorrect suggestions; names are never assigned automatically.
- **Select all:** selects the current group, including other pages. Uncheck
  incorrect matches before naming. Confirmed faces leave the Unnamed queue.
- **Scan another folder:** extend the same catalogue without Qwen inference.

Naming or clearing names queues a durable metadata update. The app writes XMP
and existing ON1 sidecars, preserving unrelated metadata. A failed sidecar write
can be retried without losing the name. Use Sync ON1 keywords or Sync XMP keywords
to republish explicitly to a folder. Search for `CullerPerson:Name` in your photo
application, not its proprietary facial-recognition panel.

Similarity is **not** an identity probability. Broad groups can contain different
people, particularly children and relatives. At 1, nearly all groups may be
singletons; set minimum appearances to 1 to see them. Live regrouping currently
supports up to 5,000 unnamed observations, not a 100,000-photo indexed catalogue.
See [PEOPLE.md](PEOPLE.md).

## ON1 Photo RAW

```sh
python on1_plugin/install.py --python "$PWD/.venv/bin/python"
```

This creates `~/Applications/PhotoCuller.app`. In ON1 Browse, select photographs,
right-click **Send to > Send to Other Application...**, then select PhotoCuller.
This is an external review app, not an official ON1 SDK plugin.

The review window shows a preview, verdict, reasoning, editable descriptions and
keywords, and checkboxes for publication. Existing captions are preserved unless
you opt to replace them; stars are disabled by default. Choose .on1, .xmp or both,
then **Write metadata**. Unticked images are skipped.

ON1 may send a rendered copy; verify the exact target in the selection dialog.
Browse the original folder first so ON1 has created its sidecars. Close other
editors before writing and restart/refresh ON1 to reload metadata. If the
checkout is in a protected macOS folder, rebuild the bundle after updates
(`--force`); the installer may use a fallback source copy.

## What appears in your catalogue

| Example keyword | Meaning |
| --- | --- |
| `PhotoCuller:Keep` | Suggested usable photograph |
| `PhotoCuller:Review` | Uncertain, alternate or needs attention |
| `PhotoCuller:Delete` | Suggested rejection; never a file operation |
| `CullerConfidence:0.75` | Heuristic decision score, not a probability |
| `CullerSuggestedRating:4` | Suggested rating, not necessarily actual stars |
| `CullerBurst:best-of-2` | Technically preferred frame in a sequence |
| `CullerDuplicate:<filename>` | Suggested near-duplicate target |
| `CullerPerson:Example Person` | Photographer-confirmed identity |

The writers also support descriptive keywords, captions and a detailed analysis
block. Existing user metadata is preserved by default; deliberate override
options can replace descriptive fields. The reserved People namespace is
independent of quality metadata. XMP supports existing RDF Bag and Seq keyword
containers; ambiguous owners, competing sidecars and unsupported structures
are refused rather than overwritten.

## Hardware and quality: realistic expectations

Recommended starting points, not minimum guaranteed specifications:

| Unified memory | Start with |
| --- | --- |
| 8 GB | CPU-only fast mode; People scan on small folders |
| 16 GB | 8B vision model with one worker, if memory permits; otherwise fast mode |
| 24 GB | 8B, one worker; avoid running other large models simultaneously |
| 32 GB | 8B first; cautiously trial 30B if there is enough headroom |
| 48–64 GB+ | 30B is the best-tested model for this project |

The completed 690-photo run on an M4 Max / 64 GB took about 2 h 56 min
with 30B, tagging and eye-focus analysis. The corrected report contained 421 Keep,
269 Review and no Delete labels. This is a throughput observation, not accuracy.

On 50 held-out real photographs the newer pipeline agreed with a separate
AI-assisted visual reference on 37/50 decisions (74%); the previous pipeline
agreed on 36/50. Neither reference is objective ground truth. Critical eye focus,
exposure, expressions and face groups still require human review. See
[PERFORMANCE.md](PERFORMANCE.md) for the full context and thermal findings.

Long inference runs can heat up a Mac and throttle the GPU. Use a single model
worker, keep cooling vents clear and monitor memory pressure and sustained speed.
Fan control is **not** automated by Photo Culler. Smaller and fanless machines
have not been benchmarked by this project.

## Safety and privacy

No original photo bytes are edited by the analysis or sidecar workflows. Keep
backups anyway. Sidecar updates affect your catalogue, and an incorrect name
or suggestion can be published if you approve the wrong face.

The default Ollama connection is loopback-only; remote CLI inference requires
explicit `--allow-remote`. Install models from trusted sources; downloads need
internet access, while inference can run offline after setup. Disable cloud
features in your Ollama configuration when local-only processing is required.
Face crops, embeddings, names, file paths, descriptions, reports and logs are
private data. Do not upload databases or personal run artifacts to GitHub.
Do not use the People catalogue for identifying strangers or surveillance.

## Development

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python eval_harness.py ~/Pictures/CuratedTestSet --count 10 --with-tags
```

The offline test suite checks decisions, formats, metadata safety, checkpoints,
matching and grouping. The evaluation harness creates temporary synthetic
defects; it is not a substitute for independent real-photo evaluation.

Core implementation: `batch.py`, `vision.py`, `decision.py`, `extractor.py`,
`grouping.py`, `sidecars.py`. Archive orchestration: `archive_run.py`,
`archive_store.py`, `regroup_archive.py`. People: `people.py`,
`people_archive.py`, `people_preview.py`, `people_ui.py`.
Interactive ON1 application: `on1_plugin/`.

## Licence

The project has previously been described as MIT-licensed. A standalone licence
file is not currently included. Third-party model weights and dependencies retain
their own licences.
