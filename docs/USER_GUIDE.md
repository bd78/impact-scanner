# Target Impact Analyser – User Guide

The Target Impact Analyser measures your shooting groups from a photo of the target.
You open the photo, tell the app the scale, let it find the bullet holes, correct
anything it got wrong, and save the result. A photo can hold several groups (a card
with many small diagrams, or several series on one target): each group is measured on
its own, and the photo gets the mean and spread of its groups. Over time the saved
records give you the average group size per weapon, with its standard deviation.

## 1. Installation (Windows)

The application exists in two editions that use the same `targets.db`, photo copies,
settings and network, so you can switch at any time (details in `README.md`):

- **Python edition** (this section): runs from source, opens every photo format.
- **Rust edition**: no Python needed. Download the `impact-scanner-windows` artefact of
  the latest successful run in the GitHub *Actions* tab (or build it, see
  `README.md`), unzip it and start `impact-scanner.exe`, keeping the `models` folder
  next to it. It opens `targets.db` in the current folder; to use your existing data
  start it as `impact-scanner.exe C:\path\to\targets.db`. It cannot open HEIC/HEIF
  or AVIF photos yet: convert them to JPEG first. The rest of this guide applies to
  both editions.

Python edition requirements: Windows 10/11 and Python 3.10 or newer (https://www.python.org/downloads/,
tick *Add python.exe to PATH* during installation).

1. Open PowerShell in the application folder (right-click the folder, *Open in Terminal*).
2. Run the setup once:

   ```powershell
   .\setup.ps1
   ```

   It creates a private Python environment (`.venv`) and downloads the libraries.
3. Start the application:

   ```powershell
   .\run.ps1
   ```

   `run.ps1` runs the setup by itself if `.venv` is missing.

If PowerShell refuses to run scripts, allow local scripts once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Your data is stored in the file `targets.db` next to the scripts, and a copy of every
saved photo goes to the `images\` folder next to it (JPEG, reduced to 2500 pixels on
the longest side). Back up the database file and the `images\` folder together. To
use a different database file: `.\run.ps1 C:\path\to\other.db` (its `images\` folder
is created next to that file).

## 2. Taking a good photo

The detector works on any phone photo, but these habits make it reliable:

- Shoot the target **flat and from the front**, with the camera parallel to the paper.
  A strong angle distorts distances.
- **Even light** without hard shadows across the target (no phone shadow, no window
  glare). Soft shadows are tolerated.
- Keep the **whole target** in the frame with some paper margin around it.
- Accepted formats: JPEG, JPG, JFIF, PNG, HEIC/HEIF (iPhone), AVIF, BMP, TIFF, WebP
  (the Rust edition does not open HEIC/HEIF and AVIF yet).
  The photo is rotated automatically according to the phone's orientation data.

## 3. The main window

The window has three tabs: **Analyse** (blue), **Records & averages** (green) and
**Parameters** (orange). Click a tab name to open it; the open tab is shown in its full
colour, the others in a light shade.

The Analyse tab has three areas:

| Area | Content |
|---|---|
| Left column | The workflow buttons: open image, scale tools, detection parameters, hole background colour, detector choice, manual correction tools. |
| Centre | The photo, with the zoom bar above it. Click on it when a tool is active. |
| Right column | The group list with its buttons, the measurements of the selected group, the summary of the photo, the display unit and the save form. |

### 3.1 Zoom and move around the photo

Zoom in to place the scale points or the missing shots precisely, especially on a card
with many small diagrams.

| Action | How |
|---|---|
| Zoom in at a point | **Ctrl + click** on it, or turn the mouse wheel forwards over it. |
| Zoom out | **Ctrl + right-click** (or Ctrl + Shift + click), or turn the wheel backwards. |
| Choose the zoom level | Drag the **slider** in the zoom bar, or use the **−** and **+** buttons (or the − and + keys after clicking the photo). |
| See the whole photo | **Fit** (or the 0 key). |
| Zoom on one group | Select it in the group list and press **Zoom to group**, or double-click its row. |
| Move the photo | Drag with the **right** mouse button (works whatever tool is active), or with the left button when no tool is active. |

The zoom level appears in the bar (*fit*, ×2.5, … up to ×40). The impact circles grow
with the zoom, so they keep the same size relative to the holes (this can be switched
off in the Parameters tab). Lines keep their width. Ctrl + click never adds or removes a shot, even
with a tool active. Opening another photo returns to *fit*.

## 4. Step by step

### 4.1 Open the photo

Click **1. Open image…** and choose the photo. The file name and pixel size appear
in the status line at the bottom right.

If a photo with the same file name was already saved, the app asks whether to load that
record: **Yes** reopens it with its scale, groups and shots (as **Load record** does, see
section 5); **No** starts a new analysis of the photo. When several records exist for
that name, the most recent one is offered; the others are in *Records & averages*.

**Turn the photo.** If the photo is sideways or upside down, use **⟲ Rotate left** or
**Rotate right ⟳** under the open button: each click turns it by 90°. You can turn it at
any time, also after the analysis or after loading a record: the shots, the groups and
their target circles, the scale points and the detected circle turn with the photo, and
the scale is kept. Group **width** (horizontal) and **height** (vertical) are measured
along the photo's edges, so they swap after a quarter turn; the diameter does not
change. When you save, the photo copy is stored as it is shown (turned). The photo
file itself is never modified.

### 4.2 Set the scale

The app needs to know how many pixels make a centimetre. Two ways:

**Measure 2 points (recommended when you know a real distance)**

1. Click **Measure 2 points**.
2. Click two points on the photo whose real distance you know, for example the two
   edges of the black circle, or two ring lines, or a ruler laid on the target.
   After the first click, a dashed yellow line follows the mouse from that point, with
   its length in pixels beside the cursor (and in cm or inch too when a scale is
   already set, handy to check it). You can still zoom with the wheel and pan with the
   right or middle button before the second click. A yellow line then joins the points.
3. In the dialog, type the real distance and choose **cm** or **inch**.

**Auto: from outer black circle**

The app finds the outer edge of the black part of the target. Type its real diameter
(the default is 20 cm, the black disc of a 25 m precision pistol target). Check the
green circle drawn on the photo: if it does not follow the black edge, use the 2-point
method instead.

The scale label turns green once the scale is set. Set the scale **before** analysing:
the app uses it to tell single holes from torn multi-shot regions.

### 4.3 Analyse the impacts

Optionally type the number of **Shots fired**. Then click **Analyse impacts**.

Two optional helpers, described below, improve the detection on difficult photos: the
**hole background colour** (4.3.1) and the **detector** choice (4.3.2).

Each detected shot is drawn as a numbered yellow circle. A dashed rectangle in the
group's colour shows each group's extent and a cross marks its centre; the group's name
is written just above the top-left corner of that rectangle. Detected torn
regions that contain several shots are split into several points. The colours, line
styles and widths can be changed in the **Parameters** tab (section 6).

If the photo shows **several target diagrams** (a card of 10 or 25 small targets), the
app finds every black circle and makes one group per diagram: the circles are drawn in
the group colours, named G1, G2, … in reading order, and every shot is
assigned to the nearest diagram. Diagrams without any shot appear greyed in the group
list. A photo with a single target gives a single group G1.

#### 4.3.1 Pick the hole background colour

Through a hole you see whatever is behind the target: a cardboard backer, a wooden
board, foam, a black board, the sky. When the app misses holes, show it that
background:

1. Zoom in on a clear hole (Ctrl + click or the mouse wheel).
2. In **Hole background colour**, click **Pick in a hole (click)**. A magenta circle
   follows the mouse: it is the patch of pixels that will be sampled. Set its size with
   **Disc radius (screen px)** so the circle fits *inside* the hole.
3. Click in the middle of the hole. A colour square appears under the button.

The app does not keep a single pixel colour: it keeps the colour *spread* of the whole
patch, so the texture of the background (wood grain, cardboard fibres, noise in the
photo) is recognised too. It also tolerates more change in brightness than in hue,
because the light varies across a photo. If part of the board is lit and part is in
shadow, pick one hole in each. The squares stay from one photo to the next and are
saved for the next session; click a square to remove that colour, or **Clear** to
remove them all.

Tick **Show matching pixels** to see, in magenta, every pixel of the photo that matches
the picked colours, then adjust **Tolerance (σ)**:

- holes only partly magenta: raise the tolerance (4, 5), or pick another hole;
- paper, print or shadows magenta as well: lower it (2, 2.5).

Then click **Analyse impacts**. The colour is used **in addition** to the normal rules.
Tick **Use only this colour** to rely on it alone; this works best when the background
colour appears nowhere else on the target, for example dark holes in white paper,
brown wood behind a target without brown, or the dark centre of the holes on a vector
drawing. If the background is the same colour as the print (a black board behind black
rings), the print matches too: in that case use the neural network instead.

#### 4.3.2 Choose the detector

The **Detector** list chooses how holes are found:

| Detector | How it works | Best for |
|---|---|---|
| **Colour rules** (default) | Looks for pixels darker or more coloured than the paper, plus your picked background colours. The parameters of section 7 apply. | The target styles it was tuned on (solid black disc, 10 m air cards on grey or wood backing, the .22 Hunter card). |
| **Neural network** | A small network trained on labelled target photos recognises the *look* of a hole (round shape, torn edge, what shows through it) whatever the colours. The detection parameters and the background colour are not used, except *Hole core Ø* with the scale, which tells it the expected hole size. | Unusual targets and backgrounds: splatter (reactive) targets, silhouettes, coloured rings, black holes on white, holes in black print. |
| **Both** | Every hole found by the network, plus the holes found by the colour rules that the network did not find. | Getting the most holes when you will correct by hand anyway. |

The text under the list says how many photos the network was trained on and how well it
did on photos it had never seen. On the targets the colour rules were tuned for (solid
disc, 10 m cards, Hunter card, with large torn regions) the colour rules are still the
better choice; the network shines on the other kinds of targets. It still makes mistakes: check every photo and correct
it with the tools below. A cluster of overlapping holes is often found as fewer holes
than there are shots: add the missing ones by hand, or type **Shots fired** and use the
colour rules for that photo.

### 4.4 Correct the detection

Automatic detection is good but not perfect. Fix it with the click tools:

- **Add impact (click)**: click on each hole the app missed. These are drawn with a
  dashed outline. The tool stays active until you choose another one.
- **Remove impact (click)**: click on a wrong circle to delete it.
- **Clear all impacts**: start again from zero (useful if you prefer to mark all
  shots by hand). The groups are kept.
- **Save as training label**: once the shots are correct, saves them as an example for
  the neural network (see section 9). It does not change your records.
- **Move impact to selected group (click)**: select the destination group in the list,
  then click the shots to move there (for example a shot that landed between two
  diagrams and was assigned to the wrong one).

Typical things to correct:

- A big torn hole whose shot count was estimated wrong (remove or add points).
- Coloured pasters or marker pen marks taken for holes.
- Dirt, folds or a strong shadow edge taken for holes.
- A hole on the white paper far outside the rings that was missed.

The measurements update immediately after every correction.

### 4.5 Groups

The **Groups** list at the top right shows every group with its number of shots and
its width, height and diameter. Click a row to select a group: on the photo it gets a
thick red circle and a red box, drawn above the other groups; its values appear under
*Selected group*, and the *Add impact* and *Move impact* tools work on it.

- **New**: creates a group (you can name it; the default is the next G number) and
  switches to *Add impact* so you can click its shots right away. Use it when one
  target carries several series shot one after the other, or when the automatic
  grouping missed a diagram.
- **Rename**: changes the name of the selected group (for example the cell number
  printed on the card).
- **Delete**: removes the selected group **and its shots** after confirmation. To keep
  the shots, move them to another group first with *Move impact to selected group*.
- **Auto-group: target circles**: redoes the automatic grouping by printed circle on
  the current shots (after you added shots by hand, for example). Needs at least two
  circles in the photo.
- **Auto-group: distance**: groups the shots by proximity. Shots closer than the
  distance you type (default 5 cm) end up in the same group. Use it for several
  series on a plain target without printed circles; pick a distance smaller than the
  gap between the series and larger than the spread inside one.

Empty groups are shown in grey, are not measured and are not saved.

### 4.6 Read the results

The right column shows, in the chosen **display unit** (cm or inch), for the
**selected group**:

| Value | Meaning |
|---|---|
| Shots | Number of impact points in the group. |
| Width | Horizontal spread, centre of the leftmost hole to centre of the rightmost. |
| Height | Vertical spread, centre to centre. |
| Diameter (extreme spread) | Largest centre-to-centre distance between two holes. This is the usual "group size". |

All values are centre to centre. To get an edge-to-edge group size, add one bullet
diameter to the diameter value.

Under **This image** you get the same figures over all the groups of the photo that
contain shots: number of groups and total shots, then the **mean ± standard
deviation** of the width, height and diameter, and the **P90 diameter** (90 % of the
groups are at or below it). With a single group the means equal the group values and
the deviations are 0.

### 4.7 Save the record

Fill in the form (date, weapon, distance, ammunition, notes) and click
**Save to database**. One record is saved for the photo with all its groups and shots;
the status line confirms the record number, the number of groups and the name of the
photo copy stored in `images\`. The original photo is no longer needed afterwards. The
weapon name is used later for filtering, so write it the same way every time (for
example `45` or `SP01`).

Every record gets its own photo copy, named with the date and time, the record number
and the original name (for example `20261030_101530_r12_IMG_5862.jpg`). Saving the
same photo again, or another photo with the same file name, never overwrites anything.
The app asks first: *Record(s) #10, #11 were already saved from a photo named
'IMG_5862.jpeg'. Save another record?* Answer **No** if you saved it already, since a
duplicate counts twice in the averages. Answer **Yes** for a re-measured target or a
different photo that happens to share the name. A record reopened with **Load record**
keeps its original photo name.

## 5. Records & averages

The second tab lists every saved record (one row per photo) with the original photo
file name, its number of groups, total shots and the **mean** width, height and
diameter of its groups, in the current display unit.

- **Filter**: one box per column (date, photo, weapon, distance, ammo, groups, shots,
  notes). The list shows only the records that match **every** filled box; it updates
  as you type. Upper and lower case are the same. *Weapon*, *Distance* and *Ammo* also
  offer the saved values in a drop-down. Esc empties a box, **Clear filter** empties
  them all, and the counter shows how many records are listed.

  | You type | Matches |
  |---|---|
  | `Glock 17` | exactly `Glock 17` (no joker: the whole text) |
  | `*luger*` | contains `luger` |
  | `9mm*` / `*.jpg` | starts with `9mm` / ends with `.jpg` |
  | `IMG_58?7*` | `?` is any single character |
  | `25` | the number 25: `25`, `25.0`, `25 m` |
  | `>20`, `>=25`, `<10`, `<=10`, `=7`, `<>7` | compares: as numbers when both are numbers, else as text |
  | `5..10` | from 5 to 10 included |
  | `2026-11*` / `2026-11-01..2026-11-30` / `>=2026-11-01` | dates of November 2026 / a date range / from a date on |
  | `!*windy*` | NOT: the records whose notes do not contain `windy` |

  Dates are compared as written (`YYYY-MM-DD` sorts correctly).
- **Select all listed** / **Unselect all**: select every record the filter shows, or
  none. A selection is kept when you change the filter, for the records still listed.
- **Refresh**: reload the list (it also refreshes when you open the tab).
- **Average of selection**: select one or more rows (Ctrl-click or Shift-click) and
  press the button. The box below shows, for width, height, diameter and shots per
  group, the **mean ± sample standard deviation** over **all the groups** of the
  selected records, in **both cm and inch** side by side (whatever the display unit).
  A card with 25 groups therefore counts 25 times, a single-group photo once. The line
  **Diameter P90** is the 90th percentile of the group diameters: 90 % of the groups
  have a diameter at or below this value, which makes it a good "what I can count on"
  figure. Selecting one record gives the statistics of that photo's groups.
- **Average of all listed**: the same over every row currently listed (so with a
  filter, for example on one weapon, the average for that weapon).
- **Load record**: select exactly one row and reopen the stored photo copy with its
  groups, impacts, scale and form fields, for checking or re-measuring.
- **Delete selected**: removes the selected records after confirmation, together with
  their stored photo copies in `images\` when no other record uses them. This cannot
  be undone.
- **Export to Excel (CSV)…**: writes the records to a `.csv` file that Excel opens with a
  double-click. If some rows are selected, the app asks whether to export only those
  (**Yes**) or every listed row (**No**); with no selection, every listed row is
  exported (so the filter applies). The file has **one row per group** with these
  columns: record number, date (shot date, or the save date when it is empty), photo
  (full path of the stored copy in `images\`, the picture the measures refer to), photo
  name (the original file name), weapon, distance, ammo, group name, number of holes,
  width and height of the group in the current display unit (named in the column
  header). The separator and the decimal mark follow the Windows regional settings,
  like Excel does (`;` and `,` on a French system), so the numbers stay numbers. A
  text that starts with `=`, `+`, `-` or `@` is written with a leading `'` so Excel does
  not run it as a formula.

## 6. Display parameters (Parameters tab)

The **Parameters** tab sets how impacts and groups are drawn on the photo. Each line
has a colour, a *Group colour* tick box, a line style (solid, dashed, dotted,
dash-dot) and a width in screen pixels:

| Element | Default |
|---|---|
| Impact circle | yellow, solid, 2 |
| Impact added by hand | yellow, dashed, 2 |
| Group: target circle | group colour, dashed, 1 |
| Group: box and centre cross | group colour, dashed, 1 |
| Selected group: target circle | red, solid, 4 |
| Selected group: box and centre cross | red, solid, 2 |

Click a colour square to choose a colour. Tick **Group colour** to use each group's
own colour from the palette (blue, green, magenta, cyan, …) instead. **Impact circle
radius** sets the size of the impact circles when the whole photo is shown (default
10). With **Impact circles grow with the zoom** ticked (default) they are enlarged
with the zoom and keep the same size on the photo; untick it to keep them the same
size on screen at any zoom. The preview on the right and the photo
update at once. The settings are saved in the database and come back at the next
start; **Reset to defaults** restores the table above.

## 7. Detection parameters

The defaults work for the target styles the app was tuned on: targets with a solid
black disc (25 m precision pistol), ring targets with a white centre (10 m air rifle /
pistol cards) and cards of 25 small ring diagrams (.22 "Hunter"), on grey or wooden
backing. Change a parameter and click **Analyse impacts** again to see its effect.

| Parameter | Default | When to change it |
|---|---|---|
| Hole max brightness (% of paper) | 84 | Holes appear as grey or brown backing darker than the paper. Raise it (e.g. 88) if light-grey holes are missed. Lower it (e.g. 78) if shadows or dirt are detected as holes. |
| Colour saturation (0-255) | 95 | Wood backing is detected by its orange colour. Lower it if brown holes are missed; raise it if warm-lit paper or coloured pasters are detected. |
| Open kernel (px) | 11 | Removes ring lines, digits and print edges. Raise it if lines or digits are detected; lower it if small holes disappear. |
| Min area (px²) | 150 | Smaller spots are ignored. Raise it to drop dust and small specks. |
| Hole core Ø (mm) | 4.0 | The size of the clean part of one hole on your targets. With the scale set, this tells single holes from torn multi-shot regions. For .45 ACP on paper the visible core is about 4 mm; air rifle pellets about 4.5 mm. |
| Shots fired | empty | Type the real number when you know it: the torn regions are then split into exactly the missing number of shots. With the *Neural network* detector, only that many hits are kept, the most certain first. |
| Hole background colour | none | Colours picked inside holes (section 4.3.1). Pixels matching one of them count as holes. |
| Disc radius (screen px) | 10 | Size of the sampled patch. Keep the magenta circle inside the hole. |
| Tolerance (σ) | 3 | How far from a picked colour a pixel may be (in standard deviations of that colour's spread). Check with *Show matching pixels*. |
| Use only this colour | off | Ignore the normal rules and use the picked colours alone. |
| Detector | Colour rules | Colour rules, Neural network or Both (section 4.3.2). The choice is remembered. |

## 8. Troubleshooting

| Symptom | What to do |
|---|---|
| *No black circle found* when using the auto scale | Use **Measure 2 points** instead. |
| Measurements show "- (set scale)" | Set the scale (step 4.2). |
| Many false circles along a shadow edge | Retake the photo without the hard shadow, or lower *Hole max brightness*, or remove them with the Remove tool. |
| Every hole is split into several points | Set the scale before analysing, and check *Hole core Ø*. Or type *Shots fired*. |
| Holes on the white paper outside the rings are missed on a solid-disc target | Add them with **Add impact**. |
| Holes showing a nearly black backing (black board, very dark wood in a shadow) are missed | Pick that background colour inside a hole (4.3.1), or choose the **Neural network** detector. On black print a black background cannot be told from the print by colour: use the network, or add the holes with **Add impact**. |
| Silhouette, square or other non-round target: holes in the black print are missed | The colour rules only look inside a *round* black disc for bright holes. Choose the **Neural network** detector. The auto scale also needs a black circle: use **Measure 2 points**, and group with **Auto-group: distance** or **New**. |
| The colour rules find nothing, or hundreds of spots, on an unusual target (splatter target, silhouette, coloured rings, drawing) | Choose the **Neural network** detector, or pick the background colour and tick *Use only this colour*. |
| *Neural network: no model file* under the detector list | The file `target_analyzer\models\hole_net.onnx` is missing. Reinstall the application, or train it again (section 9). In the Rust edition the `models` folder must be next to `impact-scanner.exe`. |
| A card gives fewer groups than diagrams | A circle broken by the grid line or by writing is not found. Press **New** to create the missing group and click its shots, or move them with **Move impact to selected group**. |
| A shot between two diagrams went to the wrong group | Select the right group and use **Move impact to selected group**. |
| Cannot open a `.heic` file | Python edition: run `.\setup.ps1` again; it installs the `pillow-heif` package. Rust edition: convert the photo to JPEG first. |
| The app does not start | Run `.\setup.ps1` and read its last lines; it checks every library. |

## 9. Teaching the network your own targets

The network learns from *labelled* photos: a photo plus the exact position of every
hole. It came with labels for the sample photos; your own targets make it better at
*your* targets.

1. Analyse a photo, correct every shot (Add / Remove), so that each hole has exactly one
   circle on it.
2. Click **Save as training label**. The positions are written to
   `training\labels\<photo name>.json` next to the database, and a copy of the photo to
   `training\images\` (unless the photo is already inside that folder, like a record's
   copy in `images\`). Saving the same photo again replaces its label after
   confirmation. A photo without any hole is a useful example too (the app asks).
3. When you have a few new labels, retrain the network. This needs an extra Python
   environment with PyTorch (about 3 GB, a few minutes of training with an NVIDIA
   graphics card, an hour or more without); the steps are in `docs\TECHNICAL.md`,
   section 10 (*Hole detection network*). The new model replaces
   `target_analyzer\models\hole_net.onnx`, and the text under the detector list shows
   its new scores. Training is done with the Python edition (`README.md`, *Training the
   network*); in the Rust edition copy the new `models` files next to the exe
   first, then restart the app.

Label torn regions carefully: put one circle on each shot you can tell apart. Where
shots cannot be told apart, the technical documentation explains how to mark the region
as "ignore" so it neither teaches nor penalises the network.
