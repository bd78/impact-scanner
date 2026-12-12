# Impact Scanner

An *impacts detector* and grouping measurement tool for shooting sports enthusiasts:
open a photo of a paper target, the app finds the bullet holes, measures the group
size and stores everything in a SQLite database.

<img width="2552" height="1386" alt="image" src="https://github.com/user-attachments/assets/909a7e70-63b1-43a0-9efd-1195a10d3ace" />
<img width="1508" height="956" alt="image" src="https://github.com/user-attachments/assets/8b9024be-d27e-4ada-922d-50dd3aaf266f" />
<img width="1498" height="950" alt="image" src="https://github.com/user-attachments/assets/1de4f6aa-93c0-46c0-b502-061fc529fad9" />

## Contents

1. [Two editions: Python and Rust](#two-editions-python-and-rust)
2. [Python edition: setup and run](#python-edition-setup-and-run)
3. [Rust edition: compile and run](#rust-edition-compile-and-run)
4. [Workflow](#workflow)
5. [Detection parameters](#detection-parameters)
6. [How the pattern recognition works](#how-the-pattern-recognition-works)
7. [Training the network](#training-the-network)
8. [Continuous integration and build artefacts](#continuous-integration-and-build-artefacts)
9. [Repository layout](#repository-layout)
10. [More documentation](#more-documentation)

Photos can be JPEG/JFIF, PNG, HEIC/HEIF (iPhone), AVIF, BMP, TIFF or WebP; EXIF
rotation is applied automatically. Large photos are analysed at 1920 px.

## Two editions: Python and Rust

The same application exists twice, and both editions share the same data files, so you
can switch between them at any time:

| | Python edition | Rust edition |
|---|---|---|
| Location | `target_analyzer/` | `crates/` (`core` = engine, `app` = UI) |
| UI | Tkinter | egui |
| Image processing | OpenCV | pure Rust (`imageproc`, `image`) |
| Network runtime | OpenCV DNN | `tract` |
| Needs on the machine | Python 3.10+ and the packages of `requirements.txt` | nothing once built (single exe + `models/`) |
| HEIC/HEIF, AVIF photos | yes | not yet: convert them to JPEG first |
| Training of the network | yes (PyTorch, `training/`) | no, it uses the network trained in Python |
| Packaging | PyInstaller (`build_exe.py`, `build_release.py`) | `cargo build`, built by CI |

Both read and write the same `targets.db`, the same photo copies in `images/`, the same
settings, the same training labels (`training/labels/`) and the same network file
(`target_analyzer/models/hole_net.onnx`). Detection gives the same scores on the sample
photos both editions can open (AVIF is skipped by Rust) (the JPEG decoders differ slightly, so a few blob areas move by a pixel or two).
When you switch editions, point the app at the existing database (for Rust:
`impact-scanner.exe C:\path\to\targets.db`), otherwise it opens `targets.db` in the
current folder. Rule of thumb: use the Rust edition to run the app, the Python edition to retrain.

## Python edition: setup and run

Windows, PowerShell:

```powershell
.\setup.ps1   # once: creates .venv and installs requirements.txt
.\run.ps1     # starts the app (runs setup.ps1 itself if .venv is missing)
```

If scripts are blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
The database is `targets.db` next to this file, with a JPEG copy of every saved photo
(max 2500 px) in `images\` beside it; pass another path to `run.ps1` to change it.

A stand-alone Windows exe of the Python edition (install PyInstaller first with
`.venv\Scripts\python -m pip install pyinstaller`): `.venv\Scripts\python build_exe.py`
(result in `target\TargetAnalyzer\`), or
`.venv\Scripts\python build_release.py 1.2.0` to also publish a GitHub release (needs the
`gh` CLI, `--dry-run` only builds the zip).

## Rust edition: compile and run

Prerequisites: the stable Rust toolchain from <https://rustup.rs> (edition 2024, so a
recent stable release). Nothing else: SQLite is bundled, there is no OpenCV or Python.
On Linux, egui also needs the usual windowing development packages
(for example `libxkbcommon-dev libwayland-dev libx11-dev libgl1-mesa-dev` on Debian/Ubuntu).

```powershell
cargo run -p impact-scanner --release -- targets.db   # build and start (db path optional)
cargo build -p impact-scanner --release               # build only: target\release\impact-scanner.exe
```

Always use `--release`: detection loops over every pixel and is about 30 times slower
unoptimised.

The exe looks for the network in `models\hole_net.onnx` **next to itself** (when run
through `cargo run` it falls back to `target_analyzer/models/` in the repository). To
move the exe elsewhere, copy the `models` folder with it:

```
impact-scanner/
  impact-scanner.exe
  models/hole_net.onnx
  models/hole_net.json
```

Checks, the same as in CI:

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo run -p impact-core --release --bin check_samples        # scores on samples\ (add --net for the network)
```

`check_samples` writes annotated images to `tests\out\rust\`; compare them with
`tests\check_samples.py` of the Python edition.

## Workflow

1. **Open image** (JPEG, PNG, HEIC, ...).
2. **Scale**: *Measure 2 points*: click two points on the photo whose real distance
   you know, then enter the length and pick cm or inch. Or *Auto: from outer black
   circle* and enter the diameter of the black (200 mm on a 25 m precision target).
3. **Analyse impacts**. Two optional helpers for difficult photos: *Hole background
   colour*: click inside a hole and the app learns the colour and texture of what shows
   through it (a disc of pixels, not one pixel), then also flags every area of that
   colour; and *Detector*: the colour rules, a small **neural network** trained on
   labelled target photos (finds holes by their look, whatever the colours or the shape
   of the target), or both. Shots are drawn as numbered yellow circles (dashed when
   added by hand); the selected group has a thick red circle and a red box. A photo with several target diagrams (a card of
   25 small targets) gets one group per diagram automatically; a single target gives
   one group. Torn regions with several shots are split by an estimated count; type
   the number of *Shots fired* before analysing to make that count exact. Use *Add
   impact* / *Remove impact* / *Move impact to selected group* and click on the image
   to correct the detection.
   Zoom with Ctrl+click / Ctrl+right-click, the mouse wheel or the slider above the
   photo; pan with a right-drag; *Zoom to group* frames the selected group.
4. **Groups** (right panel): *New*, *Rename*, *Delete*, *Auto-group: target circles*,
   *Auto-group: distance*. The selected group shows its **width**, **height** and
   **diameter** (extreme spread, centre to centre), in cm or inch; *This image* shows
   the mean ± standard deviation and the P90 diameter over the groups of the photo.
5. Fill in weapon / distance / ammo / notes and **Save to database** (one record per
   photo, with all its groups and shots). Each record gets its own photo copy named
   `<date_time>_r<record>_<original name>.jpg`; saving a photo name that already has a
   record asks for confirmation and never overwrites.
6. Tab **Records & averages**: filter by weapon, select records and press
   *Average of selection* for the mean and sample standard deviation of every metric
   over all the groups of the selected records, and the 90th-percentile diameter,
   shown in both cm and inch. *Load record* reopens a saved target with its groups
   and impacts.

Tab **Parameters**: colour, line style and width of impacts, groups and the selected
group, and the impact circle radius, saved in the database.

## Detection parameters

| Parameter | Meaning |
|---|---|
| Hole max brightness (% of paper) | A pixel darker than this share of the local paper brightness (grey or wood backing) counts as a hole. Lower it if shadows are picked up, raise it if light-grey holes are missed. |
| Colour saturation | Pixels more saturated than this (wood backing, coloured pasters) count as a hole. |
| Open kernel (px) | Size of the opening that erases ring lines and digits; keep it smaller than one hole. |
| Min area (px²) | Smaller blobs are ignored. |
| Hole core Ø (mm) | Expected size of the bright/grey core of a single hole, used with the scale to tell single holes from torn multi-shot regions. |
| Shots fired | Optional; makes the split of torn regions exact. |

Target styles supported: solid black disc (25 m precision pistol), ring targets with
a white centre (10 m air rifle / pistol cards, grey or wood backing) and cards of
25 small ring diagrams (.22 Hunter), each diagram becoming a group.

`tests\check_samples.py` runs the detector on the photos in `samples\`, scores it
against the hole positions labelled in `training\labels\`, and writes annotated images
to `tests\out\`, which is the quickest way to tune the parameters on new targets (add
`--net` to score the network too):

```powershell
.venv\Scripts\python tests\check_samples.py
```

## How the pattern recognition works

Two detectors are available in the *Detector* choice of the app, alone or combined.

### 1. Colour rules (classic image processing, the default)

Hand-written rules tuned on pistol/rifle targets (`detection.py` / `detection.rs`):

1. Downscale to 1920 px, convert to grey and HSV.
2. Estimate the local paper brightness with a large grey-level closing, which erases
   everything smaller than the kernel (holes, ring lines, digits) but keeps shadows and
   lighting gradients. Dividing the photo by it gives a "relative brightness" that is
   about 1 on paper whatever the lighting.
3. A pixel is a hole candidate when it is a **mid-tone** (darker than *Hole max
   brightness* % of the local paper, outside the black print) or **coloured**
   (saturation above the threshold: wood backing, pasters). On a solid black disc the
   rule is reversed: holes are the bright torn paper.
4. Morphology: closing joins ragged edges, an opening of *Open kernel* px erases ring
   lines and digits. The remaining blobs are filtered by area, border contact and
   solidity.
5. Blobs much larger than a single hole (torn regions) are split into an estimated
   number of shots with k-means (typing *Shots fired* steers the split when it exceeds the number of single holes found).
6. Closed ink circles are found as targets; each impact is assigned to the nearest one,
   giving one group per diagram.

Strength: very good on the targets it was tuned on and it splits torn regions.
Limit: it encodes what a hole looks like on those targets (grey backing, wood, black
disc) and fails on others.

### 2. Neural network (learned, shape and colour agnostic)

`target_analyzer/models/hole_net.onnx` is a small U-Net (0.9 M weights, 3.7 MB) that
learns what a hole *looks like*: round outline, torn edge, contrast with whatever
surrounds it. It works on silhouettes, splatter sheets, coloured rings, black holes on
white or white holes on black.

- **Input**: the photo, longest side resized to 1024 px.
- **Output**: a heat map at half resolution, one Gaussian peak per hole centre.
- **Decoding**: local maxima above a threshold (0.3, stored in `hole_net.json`), nearby
  duplicates removed, position refined by a weighted centroid, then mapped back to the
  original photo.
- **Runtime**: OpenCV DNN (Python) or `tract` (Rust), about 90-180 ms per photo on a
  CPU. No GPU and no PyTorch needed to *run* it.

Measured by cross-validation on 45 labelled photos (the 0.3 threshold was chosen on the same
pooled results, so the scores are slightly optimistic): F1 0.87 on stock/drawing photos
against 0.07 for the colour rules, but 0.37 against 0.59 on the original large torn
regions, which is why *Colour rules* stays the default. Choose **Network** for new kinds
of target, **both** to merge the two, and correct by hand with *Add impact* / *Remove
impact*. Full algorithm, constants, scores and limits: [docs/TECHNICAL.md](docs/TECHNICAL.md)
sections 4 and 10.

## Training the network

The network only improves with more **labelled photos** of the targets you actually
shoot, which is the most effective thing you can do. Training is done with the Python
edition.

### 1. Create labels

A label is one JSON file per photo in `training/labels/` (hole centres in original
pixels, optional radius, `ignore` boxes, `group`; format in `target_analyzer/labels.py`).

- In the app: detect, **correct the impacts by hand** (*Add impact* / *Remove impact*),
  then press **Save as training label**. The corrected shots are written in the right
  format. Photos of the same target should share a `group` (edit the JSON) so they stay
  on the same side of every train/validation split.
- For a torn region where individual shots cannot be told apart, add an `ignore` box
  by hand in the JSON instead of guessing points: the network is then not penalised there.
- The app also copies the photo to `training\images\` (git-ignored, your photos stay
  local) next to the label, and the label records that path: do not move or rename the
  photo afterwards, or the training skips it. A label whose size differs from its photo
  stops the training (the photo was replaced or rotated: never rotate a labelled photo,
  label the rotated copy as a new photo).

### 2. Train

Use a separate environment so the app stays light (PyTorch is large):

```powershell
py -3.11 -m venv .venv-train
# NVIDIA GPU: install torch from the CUDA index first; omit for CPU
.venv-train\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv-train\Scripts\python -m pip install -r requirements-train.txt
.venv-train\Scripts\python training\train_hole_model.py                       # validation split, then final model
.venv-train\Scripts\python training\train_hole_model.py --cv 4 --update-meta  # honest cross-validation scores + threshold
```

These commands use the labels in the repository's `training\labels` and overwrite the
repository model. If you run the app with a database outside the repository, it saves
labels and photo copies beside that database: copy `training\labels` and
`training\images` into the repository's folders first (`--base DIR` makes the trainer
read *only* `DIR\training\labels`, so the existing training photos would be left out;
the `image` path of each copied label must still resolve),
and `check_samples` scores only the repository's `samples\` and labels.

The default run has two phases: train on about 80 % of the photos and score the held-out
ones (against the colour rules too), then train on all photos and export
`target_analyzer/models/hole_net.onnx` and `hole_net.json` (threshold and scores). About
15 minutes on a recent GPU, hours on a CPU. Useful options: `--iters N`, `--skip-val`,
`--val-only`, `--seed S`, `--device cpu|cuda`. Training augments each crop (zoom,
rotation, mirror, colour, shadow, blur, noise, JPEG), so a few dozen photos are enough
to start.

### 3. Check and use

```powershell
.venv\Scripts\python tests\check_samples.py --net     # scores + annotated images in tests\out\*_net.jpg
cargo run -p impact-core --release --bin check_samples -- --net   # same check with the Rust runtime
```

Look at the images, then commit the new `hole_net.onnx`, `hole_net.json`,
`training/report*.json` and the labels. Both editions pick up the new network from the
repository, and CI packages it (below). A Rust exe already copied elsewhere keeps its
own `models` folder: copy the new files beside it or download a new CI artefact. Training
writes the repository's `target_analyzer\models\`, not the `models` folder of an exe
built earlier. A Python exe built with `build_exe.py` bundles the model at build time: rebuild it. Restart the app after
replacing the model: it is loaded once. A `models` folder next to a Rust exe (for example
`target\release\models`) takes priority over the repository copy: delete or refresh it
before checking a new model.

## Continuous integration and build artefacts

`.github/workflows/ci.yml` builds the Rust edition on GitHub Actions
(`windows-latest`). It runs on every push to `main` and `feat/**`, on every pull
request, and manually from the *Actions* tab (*Run workflow*). Steps:

1. **Checkout** and install the stable Rust toolchain with `clippy` and `rustfmt`
   (third-party actions are pinned to a commit SHA, so a moved tag cannot change what
   runs; the workflow only has `contents: read`).
2. **Format**: `cargo fmt --all --check`.
3. **Clippy**: `cargo clippy --workspace --all-targets -- -D warnings`. Warnings fail
   the build; `unwrap`, `expect`, `panic` and `unsafe` are forbidden by the workspace
   lints.
4. **Tests**: `cargo test --workspace --release`.
5. **Build**: `cargo build -p impact-scanner --release`.
6. **Package**: copy `impact-scanner.exe` into `dist/impact-scanner/` and the network
   files into `dist/impact-scanner/models/`, the layout the app expects.
7. **Upload**: the folder is published as the artefact **`impact-scanner-windows`**.

To get the build: open the run in the *Actions* tab, scroll to *Artifacts* and download
`impact-scanner-windows` (a zip; unzip it anywhere and run `impact-scanner.exe`,
keeping the `models` folder beside it). Artefacts are kept for GitHub's default
retention period; the workflow does not create a GitHub release. The Python exe is
built locally with `build_exe.py` / `build_release.py` (see above), not in CI.

## Repository layout

| Path | Content |
|---|---|
| `target_analyzer/` | Python edition (detection, network runtime, stats, SQLite, Tkinter UI) and `models/` (network) |
| `crates/core/` | Rust engine `impact-core`: detection, network (tract), stats, db, images, export; `check_samples` binary |
| `crates/app/` | Rust egui application `impact-scanner` |
| `training/` | PyTorch training script, labels, reports |
| `tests/` | `check_samples.py` and its output in `tests/out/` |
| `samples/` | Sample photos (new ones stay local) |
| `docs/` | `USER_GUIDE.md`, `TECHNICAL.md` |
| `.github/workflows/ci.yml` | CI |

Rules: `detection.py`, `stats.py` and `drawstyle.py` stay free of Tk and SQLite
imports. `targets.db` holds real records: test database changes on a copy. A schema
change must land in `db.py` and `db.rs` together with the same `SCHEMA_VERSION`.

## More documentation

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): using the application.
- [docs/TECHNICAL.md](docs/TECHNICAL.md): structure, data model, detection algorithm with
  its tuned constants, database schema, network, known limitations (for developers
  and AI agents).
