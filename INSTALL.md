# Installation and setup

[Back to README](README.md) · [Hardware and performance](PERFORMANCE.md)

This guide targets Apple Silicon macOS, with Python 3.11 in an isolated virtual
environment. The development machine is an M4 Max with 64 GB of unified memory.
Intel Macs and other platforms have not been comprehensively tested. The ON1
application bundle and default People paths are macOS-specific.

## 1. Install the system prerequisites

Install [Homebrew](https://brew.sh/) if you do not already have it. Follow the
shell setup instructions it prints. Then, in Terminal:

```sh
brew install git python@3.11 python-tk@3.11 exiftool
```

Python-tk is required for the ON1 review window and People Archive; it is not
provided by pip. ExifTool is optional but strongly recommended for original RAW
capture times, exposure settings and burst grouping. No need to install Ollama
if you only want measurement-only CLI triage or face grouping.

For local AI analysis, install the macOS app from [Ollama](https://ollama.com/download/mac)
and launch it. Check the system requirements of the version you install. The
tested model sizes are approximate; reserve extra SSD space for models,
checkpoints and macOS. The archive runner pauses below a 10 GiB free-space
reserve by default.

## 2. Clone and create a virtual environment

The following location avoids common macOS restrictions on unsigned applications
reading Documents, Downloads and Desktop. The repo must remain at a stable path
after you install the ON1 launcher.

```sh
mkdir -p ~/Developer
cd ~/Developer
git clone https://github.com/filipfilm/photo_culler.git
cd photo_culler
"$(brew --prefix python@3.11)/bin/python3.11" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_photo.txt
```

`requirements_photo.txt` includes the core requirements plus rawpy. If you only
work with JPEG or HEIC and do not need the ON1 launcher, you may install
`requirements.txt` instead. For development, install `requirements-dev.txt`,
which includes RAW support and pytest. Do not install conflicting OpenCV
distributions into the same environment.

The macOS system Python and global site-packages are not required. Use
`source .venv/bin/activate` in each new Terminal session. Check the installation:

```sh
python --version
python -m pip check
python -c 'import cv2, PIL, numpy, rawpy, pillow_heif, tkinter, ollama; print("Imports OK")'
python -m tkinter
```

A clean Apple Silicon Python 3.11 environment was checked with NumPy 2.4.6,
Pillow 13.0.0, OpenCV 4.14.0.94, rawpy 0.28.0, pillow-heif 1.9.0,
ollama 0.6.5 and pytest 9.2.0. Dependency checks, face-model loading, ON1
installer preflight and all 259 automated tests passed. These versions record
the verified installation, rather than a lockfile; future dependency releases
may need revalidation. OpenCV is kept within the 4.x major series for the
currently tested model-loading path.

Close the small Tk test window. The import command above assumes the full RAW
installation. If a binary package lacks a compatible wheel for your machine,
check your architecture and Python version before trying to build dependencies.

## 3. Choose and test the vision model (optional)

You need only **one** model. Start with the smaller one unless you have ample
unified memory. Pulling both consumes additional disk space.

```sh
# Recommended first trial for 16–24 GB, subject to memory pressure:
ollama pull qwen3-vl:8b-instruct
python vision.py qwen3-vl:8b-instruct

# Best-tested quality option on the 64 GB development machine:
ollama pull qwen3-vl:30b-a3b-instruct
python vision.py qwen3-vl:30b-a3b-instruct
```

Approximate downloads are 6 and 20 GB respectively. These are weight sizes,
not the total memory requirement. See [PERFORMANCE.md](PERFORMANCE.md)
for smaller/fanless Macs and the limitations of small models.

Ollama normally listens on localhost:11434. If the app is not running, use
`ollama serve` in a separate Terminal. Do not start a second server on the same
port. The startup vision check verifies that the model responds to image input;
it does not certify its photographic judgment.

Set the following fields in the existing `config.yaml` for a predictable setup
(edit the existing sections rather than duplicating keys):

```yaml
model:
  name: qwen3-vl:8b-instruct
  host: http://localhost:11434
  context_tokens: 8192
  verify_vision: true
processing:
  workers: 1
  fast_workers: 2
```

Use the 30B tag only if appropriate for your machine. Keeping one model request
in flight is intentional. Fast-mode workers can be reduced if your computer
becomes unresponsive. Leave other configuration keys unchanged.

## 4. Install the face models (People and archive runner)

These models are independent of Ollama. People-only scanning does not require
Qwen. The archive runner performs a face scan before quality analysis, and
experimental eye focus uses face geometry. The standalone quality CLI does not
require these model files.

Download the exact **unquantized** models from OpenCV Zoo, not newer or
quantized variants. The code checks SHA-256 hashes before use.

- [YuNet 2023mar](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
- [SFace 2021dec](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx)

For a fresh installation, copy the actual binary files using the following
commands. The temporary directory and checksum checks prevent installation of
Git LFS pointer text or unexpected weights. If models already exist, inspect and
back them up before replacing them.

```sh
(
  set -e
  models="$HOME/Library/Application Support/PhotoCuller/face_models"
  mkdir -p "$models"
  if [ -e "$models/yunet.onnx" ] || [ -e "$models/sface.onnx" ]; then
    echo "Face models already exist; verify them before replacing."
    exit 1
  fi
  tmp="$(mktemp -d)"
  cd "$tmp"
  curl -fL -o yunet.onnx 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
  curl -fL -o sface.onnx 'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx'
  printf '%s\n' \
    '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  yunet.onnx' \
    '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  sface.onnx' \
    | shasum -a 256 -c -
  cp -n yunet.onnx sface.onnx "$models/"
  echo "Verified face models installed in $models"
)
```

If a checksum fails, do not bypass the check. The upstream files may have
changed. The expected digests are maintained in `people.py`. The two files
are approximately 227 KiB and 37 MiB. Verify the local model loader:

```sh
python -c 'from people import FaceAnalyzer; FaceAnalyzer(); print("Face models OK")'
```

## 5. Try it without publishing metadata

Prepare a small folder with copies of several photographs. Include RAW, JPEG,
and HEIC if you use them. Replace the example folder with your own.

```sh
python culler_universal.py ~/Pictures/TestShoot --fast --dry-run --detail
python culler_universal.py ~/Pictures/TestShoot --model qwen3-vl:8b-instruct --dry-run --detail
```

Dry run prints results only. Review the decisions, compare important focus
details with the originals, and test the metadata writer on those copies
before pointing it at your real library. For a report-only, resumable
run with face models installed:

```sh
python archive_run.py ~/Pictures/TestShoot \
  --model qwen3-vl:8b-instruct --output ~/PhotoCullerRuns/test
```

A model failure, changed source, or interrupted run may leave pending work.
Check the summary and rerun with identical arguments when ready. Neither
report-only analysis nor dry run publishes the suggested quality tags.

## 6. Open People Archive

```sh
python people.py scan ~/Pictures/TestShoot
python people.py review
```

To use a dedicated permanent catalogue explicitly:

```sh
python people.py --db "$HOME/Library/Application Support/PhotoCuller/people_archive.sqlite3" review
```

Use that same database for scanning or the archive runner's `--db` option.
The review app can scan additional folders. It does not create an app bundle
or a Finder launcher automatically.

For a convenient Finder launcher, use the following **from the checkout root**
with the virtual environment active. This creates a shell script that refers
to the current stable checkout; do not move the repo or venv afterwards.
If you already have a launcher at that name, keep it or back it up.

```sh
mkdir -p ~/Applications
python - <<'PY'
from pathlib import Path
import shlex
import sys
target = Path.home() / "Applications" / "People Archive.command"
project = Path.cwd()
with target.open("x") as f:
    f.write("#!/bin/sh\ncd " + shlex.quote(str(project)) +
            "\nexec " + shlex.quote(sys.executable) + " people.py review\n")
target.chmod(0o700)
PY
```

Double-click People Archive.command in ~/Applications. Only explicitly verified
faces should be named; doing so publishes confirmed keywords to photo sidecars.

## 7. Install the ON1 review application (optional)

Install the full RAW requirements and Tk first. From the project root:

```sh
python on1_plugin/install.py --python "$PWD/.venv/bin/python"
```

This builds an external macOS application using the system AppleScript tools.
In ON1, browse a small test folder first, select photographs, then right-click
**Send to > Send to Other Application...** and choose
`~/Applications/PhotoCuller.app`. Verify the file path if ON1 sends a rendered
copy instead of the original. Select desired fields and sidecar formats,
review the proposals and click Write metadata.

ON1 must have created its own .on1 sidecars already. It may cache old metadata;
close ON1 before batch publication and reopen it afterward. The app does not
modify the original image, but its sidecars do affect catalogue metadata.
For People names, look for `CullerPerson:Name` in ordinary Keywords.

## 8. Updates, backup and troubleshooting

Update the checkout and dependencies when you choose to upgrade:

```sh
git pull --ff-only
source .venv/bin/activate
python -m pip install -r requirements_photo.txt
python on1_plugin/install.py --python "$PWD/.venv/bin/python" --force
```

The last step is only needed for ON1 users. In protected macOS locations, the
installer can create a readable fallback project copy; rebuilding makes sure
it includes the latest fixes. Prefer a non-protected checkout over granting
unnecessary broad disk permissions. If macOS denies access, check the exact
paths and permission prompts; don't disable system security protections.

Back up the photos, sidecars and both SQLite databases. Close the applications
before copying databases, or use SQLite's online backup API. Do not copy a
live SQLite file alone while a transaction is active. Cache and run results
can contain sensitive information; keep them out of source control.

| Problem | Check |
| --- | --- |
| No Tk window | Install python-tk@3.11, recreate the venv if needed, test python -m tkinter |
| Cannot reach Ollama | Start the local app/server; see [Ollama setup](OLLAMA_SETUP.md) |
| Model fails visual check | Explicitly choose a vision-capable instruct model; don't skip the check |
| Missing RAW decoder / HEIC support | Reinstall the relevant dependencies in the active venv |
| Missing or invalid face model | Exact filenames and SHA-256 hashes from section 4 |
| Very slow processing | Memory pressure, swap, GPU frequency and heat; see [PERFORMANCE.md](PERFORMANCE.md) |
| Names saved but not visible in ON1 | Retry metadata writes; Sync ON1 keywords; restart ON1; inspect Keywords |
| Unsafe sidecar update refused | Check source changes, ambiguous same-stem files and competing sidecars; do not force ownership |
| Nothing in Unnamed | Lower minimum appearances to 1; reduce similarity; check People for named faces |
| Archive checkpoint incompatible | Preserve the old checkpoint; use new output/checkpoint settings |

Run the automated tests with `python -m pip install -r requirements-dev.txt`
and `python -m pytest -q`. This suite does not require a live Ollama server
or personal photographs. The instructions are based on the tested Python 3.11
Apple Silicon setup, not a claim that every OS and dependency combination has
been validated.
