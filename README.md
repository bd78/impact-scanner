# py-impact-scanner

A Python based *impacts detector* and grouping measurement tool for shooting sports enthusiasts.

<img width="2552" height="1386" alt="image" src="https://github.com/user-attachments/assets/909a7e70-63b1-43a0-9efd-1195a10d3ace" />
<img width="1508" height="956" alt="image" src="https://github.com/user-attachments/assets/8b9024be-d27e-4ada-922d-50dd3aaf266f" />
<img width="1498" height="950" alt="image" src="https://github.com/user-attachments/assets/1de4f6aa-93c0-46c0-b502-061fc529fad9" />




# Target impact analyser

Desktop app (Python, Tkinter, OpenCV, SQLite) that detects bullet holes on a photo
of a paper target, measures the group size and stores the results in a SQLite
database. Photos can be JPEG/JFIF, PNG, HEIC/HEIF (iPhone), AVIF, BMP, TIFF or WebP; EXIF
rotation is applied automatically. Large photos are analysed at 1920 px.

Documentation: [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for users,
[docs/TECHNICAL.md](docs/TECHNICAL.md) for developers and AI agents.

## Setup and run (Windows, PowerShell)

```powershell
.\setup.ps1   # once: creates .venv and installs requirements.txt
.\run.ps1     # starts the app (runs setup.ps1 itself if .venv is missing)
```

If scripts are blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
The database is `targets.db` next to this file, with a JPEG copy of every saved photo
(max 2500 px) in `images\` beside it; pass another path to `run.ps1` to change it.

## Rust edition

The same application rewritten in Rust (egui UI, no Python or OpenCV needed) lives in
`crates/`. It opens the same `targets.db`, so both versions can be used side by side.

```powershell
cargo run -p impact-scanner --release -- targets.db
```

Detection gives the same scores as the Python version on the sample photos (the JPEG
decoder differs slightly, so a few blob areas move by a pixel or two). HEIC/HEIF and
AVIF photos cannot be opened yet: convert them to JPEG first.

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

## Hole detection network

`target_analyzer\models\hole_net.onnx` is a small U-Net (0.9 M weights) trained on 45
labelled photos (605 holes) and run with OpenCV's DNN module, so the app needs no extra
library. *Save as training label* in the app stores corrected shots as new examples;
retraining needs PyTorch in a separate environment (`requirements-train.txt`,
`training	rain_hole_model.py`). Details, scores and limits: docs/TECHNICAL.md §10.
