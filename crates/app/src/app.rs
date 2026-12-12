//! Application state and actions (the `App` class of ui.py, without the widgets).
//! The tab layouts live in `tabs.rs`, the photo canvas in `canvas.rs`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use image::RgbImage;
use impact_core::db::{Database, GroupRecord, SessionMeta, SessionRow};
use impact_core::detection::{
    self, BACKING_DEFAULT_TOL, BackingSample, Disc, Group, Impact, Params, assign_groups,
    find_disc, find_targets,
};
use impact_core::drawstyle::DrawStyle;
use impact_core::hole_model::{HoleNet, default_model_path};
use impact_core::images::{
    load_image, resolve_image_path, rotate_image, rotate_xy, source_name_of, store_image,
    stored_factor,
};
use impact_core::labels::{IMAGES_DIR, label_path, save_label};
use impact_core::stats::{
    GroupStats, Summary, cluster_points, from_unit, group_stats, summarize_groups, to_unit,
};
use impact_core::{export, imgproc};
use rfd::{MessageButtons, MessageDialog, MessageDialogResult, MessageLevel};
use serde_json::{Value, json};

use crate::view::View;

pub const UNITS: [&str; 2] = ["cm", "inch"];
/// black disc of a 25 m precision pistol target
pub const DEFAULT_DISC_MM: f64 = 200.0;
/// "Auto-group by distance": shots closer than this belong together
pub const DEFAULT_CLUSTER_MM: f64 = 50.0;
pub const STYLE_SETTING: &str = "draw_style";
pub const BACKING_SETTING: &str = "backing_samples";
pub const DETECTOR_SETTING: &str = "detector";
pub const DETECTORS: [&str; 3] = ["Colour rules", "Neural network", "Both"];
/// warn when one picked colour matches more of the photo than this
pub const BACKING_WARN_SHARE: f64 = 0.2;
/// screen pixels for the Remove / Assign tools (at least the circle radius)
pub const CLICK_TOLERANCE_PX: f64 = 25.0;
pub const FORM: [(&str, &str); 5] = [
    ("shot_date", "Date"),
    ("weapon", "Weapon"),
    ("distance", "Distance"),
    ("ammo", "Ammo"),
    ("notes", "Notes"),
];
/// Records filter: (sessions column, title, width in characters)
pub const RECORD_FILTERS: [(&str, &str, f32); 8] = [
    ("shot_date", "Date", 12.0),
    ("source_name", "Photo", 18.0),
    ("weapon", "Weapon", 14.0),
    ("distance", "Distance", 9.0),
    ("ammo", "Ammo", 14.0),
    ("n_groups", "Groups", 7.0),
    ("n_shots", "Shots", 7.0),
    ("notes", "Notes", 22.0),
];
/// offered as a drop-down of the saved values
pub const FILTER_SUGGEST: [&str; 3] = ["weapon", "distance", "ammo"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Analyse,
    Records,
    Parameters,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Scale,
    Add,
    Remove,
    Assign,
    Backing,
}

/// What a text / number prompt is for (Tk's askstring / askfloat / ScaleDialog).
#[derive(Debug, Clone)]
pub enum Purpose {
    NewGroup,
    RenameGroup,
    DiscDiameter(Disc),
    ClusterDistance { in_px: bool },
    Scale { px: f64 },
}

#[derive(Debug, Clone)]
pub struct Prompt {
    pub title: String,
    pub text: String,
    pub value: String,
    /// Scale dialog only: the unit radio buttons
    pub unit: String,
    pub error: String,
    pub purpose: Purpose,
}

pub fn info(title: &str, text: &str) {
    MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_level(MessageLevel::Info)
        .show();
}

pub fn warn(title: &str, text: &str) {
    MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_level(MessageLevel::Warning)
        .show();
}

pub fn error(title: &str, text: &str) {
    MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_level(MessageLevel::Error)
        .show();
}

pub fn ask_yes_no(title: &str, text: &str) -> bool {
    let r = MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_buttons(MessageButtons::YesNo)
        .show();
    r == MessageDialogResult::Yes
}

/// Some(true) = yes, Some(false) = no, None = cancel.
pub fn ask_yes_no_cancel(title: &str, text: &str) -> Option<bool> {
    match MessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_buttons(MessageButtons::YesNoCancel)
        .show()
    {
        MessageDialogResult::Yes => Some(true),
        MessageDialogResult::No => Some(false),
        _ => None,
    }
}

pub fn parse_num(s: &str) -> Option<f64> {
    s.trim()
        .replace(',', ".")
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite())
}

pub struct Photo {
    pub path: PathBuf,
    pub image: RgbImage,
    /// display copy (CPU side, so the texture filter can be switched without re-converting)
    pub display: Arc<ColorImage>,
    pub texture: Option<TextureHandle>,
    pub nearest: bool,
}

impl Photo {
    pub fn size(&self) -> (f64, f64) {
        (
            f64::from(self.image.width()),
            f64::from(self.image.height()),
        )
    }
}

pub struct App {
    pub db: Database,
    pub style: DrawStyle,
    pub tab: Tab,
    pub photo: Option<Photo>,
    /// original file name of the photo (kept through Load record)
    pub source_name: String,
    pub view: View,
    pub mode: Option<Mode>,
    pub scale_points: Vec<(f64, f64)>,
    pub px_per_mm: Option<f64>,
    pub scale_text: String,
    pub impacts: Vec<Impact>,
    pub groups: Vec<Group>,
    pub cur_group: Option<usize>,
    pub disc: Option<Disc>,
    /// degrees the photo was turned since it was opened
    pub rotation: i32,
    pub single_hole_area: f64,
    // detection parameters
    pub paper_pct: i32,
    pub sat: i32,
    pub kernel: i32,
    pub min_area: i32,
    pub hole_mm: f64,
    pub shots: String,
    pub detector: usize,
    pub model_info: String,
    pub hole_net: Option<Arc<HoleNet>>,
    /// running detection (worker thread), see `poll_analysis`
    pub analysis: Option<std::sync::mpsc::Receiver<(detection::DetectionResult, Option<String>)>>,
    // hole background colour
    pub backing: Vec<BackingSample>,
    pub brush_r: i32,
    pub backing_tol: f64,
    pub backing_only: bool,
    pub show_backing: bool,
    pub backing_tex: Option<TextureHandle>,
    // right panel
    pub unit: String,
    pub form: [String; 5],
    pub status: String,
    // records tab
    pub records: Vec<SessionRow>,
    pub filters: [String; 8],
    pub selected: BTreeSet<i64>,
    pub anchor: Option<i64>,
    pub avg_text: String,
    pub prompt: Option<Prompt>,
    pub cursor: Option<(f64, f64)>,
    /// custom colours kept for when "Group colour" is unticked (Parameters tab)
    pub custom_colours: Vec<String>,
    pub textures_dirty: bool,
}

fn model_info() -> String {
    let path = default_model_path();
    if !path.is_file() {
        return "Neural network: no model file (see the technical doc, 'Hole detection network')."
            .into();
    }
    let Some(meta) = std::fs::read_to_string(path.with_extension("json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return "Neural network: model found.".into();
    };
    let s = |k: &str| meta.get(k).map_or("?".to_string(), |v| v.to_string());
    let mut txt = format!(
        "Network trained on {} photos / {} holes",
        s("photos"),
        s("holes")
    );
    let val = meta.get("validation");
    if let (Some(r), Some(p)) = (
        val.and_then(|v| v.get("recall")).and_then(Value::as_f64),
        val.and_then(|v| v.get("precision")).and_then(Value::as_f64),
    ) {
        txt += &format!(
            "; on photos it had not seen it found {:.0}% of the holes, {:.0}% of its hits were right",
            r * 100.0,
            p * 100.0
        );
    }
    txt + "."
}

impl App {
    pub fn new(db: Database) -> Self {
        let style = DrawStyle::from_json(db.get_setting(STYLE_SETTING).ok().flatten().as_deref());
        let backing = db
            .get_setting(BACKING_SETTING)
            .ok()
            .flatten()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| v.as_array().cloned())
            .map(|a| a.iter().filter_map(BackingSample::from_json).collect())
            .unwrap_or_default();
        let saved = db
            .get_setting(DETECTOR_SETTING)
            .ok()
            .flatten()
            .unwrap_or_default();
        let detector = DETECTORS
            .iter()
            .position(|d| *d == saved)
            .filter(|_| default_model_path().is_file())
            .unwrap_or(0);
        let custom_colours = style
            .lines
            .iter()
            .map(|(_, l)| {
                if l.colour.starts_with('#') {
                    l.colour.clone()
                } else {
                    "#00c0ff".into()
                }
            })
            .collect();
        let mut app = Self {
            db,
            style,
            tab: Tab::Analyse,
            photo: None,
            source_name: String::new(),
            view: View::default(),
            mode: None,
            scale_points: vec![],
            px_per_mm: None,
            scale_text: "scale: not set".into(),
            impacts: vec![],
            groups: vec![],
            cur_group: None,
            disc: None,
            rotation: 0,
            single_hole_area: 0.0,
            paper_pct: 84,
            sat: 95,
            kernel: 11,
            min_area: 150,
            hole_mm: 4.0,
            shots: String::new(),
            detector,
            model_info: model_info(),
            hole_net: None,
            analysis: None,
            backing,
            brush_r: 10,
            backing_tol: BACKING_DEFAULT_TOL,
            backing_only: false,
            show_backing: false,
            backing_tex: None,
            unit: "cm".into(),
            form: [chrono::Local::now().format("%Y-%m-%d").to_string(), String::new(), String::new(), String::new(), String::new()],
            status: String::new(),
            records: vec![],
            filters: Default::default(),
            selected: BTreeSet::new(),
            anchor: None,
            avg_text: "Select records and press 'Average of selection'. Averages are taken over the groups of the selected records.".into(),
            prompt: None,
            cursor: None,
            custom_colours,
            textures_dirty: false,
        };
        app.refresh_records();
        app
    }

    fn report(&self, title: &str, r: anyhow::Result<()>) {
        if let Err(e) = r {
            error(title, &format!("{e:#}"));
        }
    }

    // ------------------------------------------------------------------ image
    pub fn open_image(&mut self) {
        let exts = impact_core::images::EXTENSIONS;
        let Some(path) = rfd::FileDialog::new()
            .set_title("Open target photo")
            .add_filter("Images", &exts)
            .add_filter("All files", &["*"])
            .pick_file()
        else {
            return;
        };
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if self.offer_saved_record(&name) {
            return;
        }
        self.load_photo(&path);
    }

    /// When a photo of this file name was already saved, offer to reopen its latest record.
    fn offer_saved_record(&mut self, name: &str) -> bool {
        let ids = self.db.sessions_with_source(name).unwrap_or_default();
        let Some(Ok(Some(s))) = ids.last().map(|id| self.db.get_session(*id)) else {
            return false;
        };
        let what: Vec<&str> = [&s.shot_date, &s.weapon, &s.distance]
            .into_iter()
            .map(String::as_str)
            .filter(|v| !v.is_empty())
            .collect();
        let what = if what.is_empty() {
            String::new()
        } else {
            format!(" ({})", what.join(", "))
        };
        let more = if ids.len() > 1 {
            format!(
                "\n({} records exist for this name; the latest is offered, the others are in 'Records & averages'.)",
                ids.len()
            )
        } else {
            String::new()
        };
        let msg = format!(
            "'{name}' was already analysed: record #{}{what}, {} group(s), {} shots.{more}\n\nLoad that record with its groups and impacts?\n\nNo: start a new analysis of the photo.",
            s.id, s.n_groups, s.n_shots
        );
        if !ask_yes_no("Open image", &msg) {
            return false;
        }
        self.load_record_id(s.id);
        true
    }

    fn set_photo(&mut self, path: PathBuf, image: RgbImage) {
        let display = Arc::new(ColorImage::from_rgb(
            [image.width() as usize, image.height() as usize],
            image.as_raw(),
        ));
        self.photo = Some(Photo {
            path,
            image,
            display,
            texture: None,
            nearest: false,
        });
        self.textures_dirty = true;
        self.view.reset();
    }

    pub fn load_photo(&mut self, path: &Path) -> bool {
        let Some(img) = load_image(path) else {
            let ext = path
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            let hint = if ["heic", "heif", "avif"].contains(&ext.as_str()) {
                "\nHEIC/HEIF and AVIF photos are not supported by this version: convert them to JPEG first."
            } else {
                ""
            };
            error(
                "Open image",
                &format!("Cannot read {}{hint}", path.display()),
            );
            return false;
        };
        let (w, h) = img.dimensions();
        self.source_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.set_photo(path.to_path_buf(), img);
        self.scale_points.clear();
        self.px_per_mm = None;
        self.scale_text = "scale: not set".into();
        self.impacts.clear();
        self.groups.clear();
        self.cur_group = None;
        self.disc = None;
        self.set_mode(None);
        self.single_hole_area = 0.0;
        self.rotation = 0;
        self.status = format!("Loaded {} ({w}x{h} px)", self.source_name);
        self.backing_changed();
        true
    }

    /// Turn the photo by 90° and move everything drawn on it along; the scale is unchanged.
    pub fn rotate_photo(&mut self, clockwise: bool) {
        let Some(p) = &self.photo else { return };
        let (w, h) = p.image.dimensions();
        let turned = rotate_image(&p.image, clockwise);
        let path = p.path.clone();
        let turn = |x: f64, y: f64| rotate_xy(x, y, w, h, clockwise);
        for imp in &mut self.impacts {
            (imp.x, imp.y) = turn(imp.x, imp.y);
        }
        for g in &mut self.groups {
            if let Some((cx, cy, r)) = g.circle {
                let (x, y) = turn(cx, cy);
                g.circle = Some((x, y, r));
            }
        }
        self.scale_points = self.scale_points.iter().map(|&(x, y)| turn(x, y)).collect();
        if let Some(d) = &mut self.disc {
            (d.cx, d.cy) = turn(d.cx, d.cy);
        }
        self.rotation = (self.rotation + if clockwise { 90 } else { 270 }) % 360;
        self.set_photo(path, turned);
        self.status = format!(
            "Photo turned {} ({}° from the file), now {h}x{w} px.",
            if clockwise { "right" } else { "left" },
            self.rotation
        );
        self.backing_changed();
    }

    // ------------------------------------------------------------------ scale
    pub fn set_scale(&mut self, px_per_mm: f64, how: &str) {
        self.px_per_mm = Some(px_per_mm);
        self.scale_text = format!("scale: {px_per_mm:.3} px/mm\n({how})");
    }

    pub fn auto_scale(&mut self) {
        let Some(p) = &self.photo else {
            return info("Scale", "Open an image first.");
        };
        let Some(disc) = find_disc(&imgproc::gray(&p.image), 0.45) else {
            return warn("Scale", "No black circle found; use the 2-point tool.");
        };
        let v = (to_unit(DEFAULT_DISC_MM, &self.unit) * 100.0).round() / 100.0;
        self.ask(
            "Auto scale",
            &format!("Outer diameter of the black circle ({}):", self.unit),
            &format!("{v}"),
            Purpose::DiscDiameter(disc),
        );
    }

    pub fn ask(&mut self, title: &str, text: &str, value: &str, purpose: Purpose) {
        self.prompt = Some(Prompt {
            title: title.into(),
            text: text.into(),
            value: value.into(),
            unit: self.unit.clone(),
            error: String::new(),
            purpose,
        });
    }

    /// OK pressed in a prompt; Err(message) keeps the prompt open.
    pub fn prompt_ok(&mut self, p: &Prompt) -> Result<(), String> {
        let positive = || {
            parse_num(&p.value)
                .filter(|v| *v > 0.0)
                .ok_or_else(|| "Enter a positive number.".to_string())
        };
        match &p.purpose {
            Purpose::NewGroup => {
                let label = p.value.trim();
                if !label.is_empty() {
                    let label = self.unique_label(label);
                    self.groups.push(Group {
                        label,
                        circle: None,
                    });
                    self.select_group(Some(self.groups.len() - 1));
                    self.set_mode(Some(Mode::Add));
                }
            }
            Purpose::RenameGroup => {
                let label = p.value.trim();
                if let Some(gi) = self.cur_group.filter(|g| *g < self.groups.len())
                    && !label.is_empty()
                    && label != self.groups[gi].label
                {
                    self.groups[gi].label = self.unique_label(label);
                }
            }
            Purpose::DiscDiameter(disc) => {
                let v = positive()?;
                self.disc = Some(*disc);
                let unit = self.unit.clone();
                self.set_scale(
                    2.0 * disc.r / from_unit(v, &unit),
                    &format!("disc {v} {unit} = {:.0} px", 2.0 * disc.r),
                );
            }
            Purpose::ClusterDistance { in_px } => {
                let v = positive()?;
                let max_px = if *in_px {
                    v
                } else {
                    from_unit(v, &self.unit) * self.px_per_mm.unwrap_or(1.0)
                };
                let labels = cluster_points(
                    &self.impacts.iter().map(|i| (i.x, i.y)).collect::<Vec<_>>(),
                    max_px,
                );
                for (imp, l) in self.impacts.iter_mut().zip(&labels) {
                    imp.group = *l;
                }
                let n = labels.iter().max().map_or(0, |m| m + 1);
                self.groups = (0..n)
                    .map(|i| Group {
                        label: format!("G{}", i + 1),
                        circle: None,
                    })
                    .collect();
                self.select_group(Some(0));
                self.status = format!("{n} group(s) formed by distance.");
            }
            Purpose::Scale { px } => {
                let v = positive()?;
                self.set_scale(
                    px / from_unit(v, &p.unit),
                    &format!("{v} {} = {px:.0} px", p.unit),
                );
                self.unit = p.unit.clone();
                self.set_mode(None);
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------- analysis
    fn params(&self) -> Params {
        let shots = self.shots.trim();
        let shots_fired = shots
            .parse::<usize>()
            .ok()
            .filter(|_| shots.chars().all(|c| c.is_ascii_digit()));
        let rules = self.detector != 1;
        Params {
            paper_ratio: f64::from(self.paper_pct) / 100.0,
            sat_thresh: self.sat.clamp(0, 255) as u8,
            open_kernel: self.kernel.max(1) as usize,
            min_area: f64::from(self.min_area),
            shots_fired,
            hole_area_hint: self
                .px_per_mm
                .map(|s| std::f64::consts::PI * (self.hole_mm * s / 2.0).powi(2)),
            backing: if rules { self.backing.clone() } else { vec![] },
            backing_tol: self.backing_tol,
            backing_only: self.backing_only,
            use_rules: rules,
            ..Params::default()
        }
    }

    pub fn ensure_net(&mut self) -> bool {
        if self.hole_net.is_some() {
            return true;
        }
        let path = default_model_path();
        if !path.is_file() {
            warn(
                "Neural network",
                &format!("Model file not found:\n{}", path.display()),
            );
            return false;
        }
        match HoleNet::load(&path) {
            Ok(n) => {
                self.hole_net = Some(Arc::new(n));
                true
            }
            Err(e) => {
                error(
                    "Neural network",
                    &format!("Cannot load {}:\n{e:#}", path.display()),
                );
                false
            }
        }
    }

    pub fn detector_changed(&mut self) {
        if self.detector != 0 && !self.ensure_net() {
            self.detector = 0;
        }
        let r = self
            .db
            .set_setting(DETECTOR_SETTING, DETECTORS[self.detector]);
        self.report("Settings", r);
    }

    /// Start the detection on a worker thread (1-2 s with the network); `poll_analysis`
    /// applies the result. The window stays responsive meanwhile.
    pub fn analyze(&mut self) {
        if self.analysis.is_some() {
            return;
        }
        let Some(p) = &self.photo else {
            return info("Analyse", "Open an image first.");
        };
        let image = p.image.clone();
        if self.detector != 0 && !self.ensure_net() {
            return;
        }
        let params = self.params();
        let net = if self.detector != 0 {
            self.hole_net.clone()
        } else {
            None
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let net_error = std::cell::RefCell::new(None);
            let model =
                |img: &RgbImage, r: Option<f64>| match net.as_ref().map(|n| n.detect(img, r, None))
                {
                    Some(Ok(hits)) => hits,
                    Some(Err(e)) => {
                        *net_error.borrow_mut() = Some(format!("{e:#}"));
                        vec![]
                    }
                    None => vec![],
                };
            let result =
                detection::detect_impacts(&image, &params, net.is_some().then_some(&model));
            // the receiver is gone only when the app closed: nothing left to report to
            let _ = tx.send((result, net_error.into_inner()));
        });
        self.analysis = Some(rx);
    }

    /// Apply a finished detection; true while one is still running.
    pub fn poll_analysis(&mut self) -> bool {
        let Some(rx) = &self.analysis else {
            return false;
        };
        let (result, net_error) = match rx.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => return true,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.analysis = None;
                error("Analyse", "The analysis stopped unexpectedly.");
                return false;
            }
        };
        self.analysis = None;
        if let Some(e) = net_error {
            error("Analyse", &format!("The neural network failed:\n{e}"));
            return false;
        }
        self.disc = result.disc;
        self.impacts = result.impacts;
        self.groups = result.groups;
        self.single_hole_area = result.single_hole_area;
        let n_multi: BTreeSet<i32> = self
            .impacts
            .iter()
            .filter(|i| i.blob_id >= 0)
            .map(|i| i.blob_id)
            .collect();
        let det = DETECTORS[self.detector].to_lowercase();
        let mut msg = format!("Detected {} impacts ({det}", self.impacts.len());
        if !self.backing.is_empty() && self.detector != 1 {
            msg += &format!(", {} background colour(s)", self.backing.len());
        }
        msg += ")";
        if result.targets.len() >= 2 {
            msg += &format!(
                " on {} target diagrams ({} groups)",
                result.targets.len(),
                self.groups.len()
            );
        }
        if !n_multi.is_empty() {
            msg += &format!(
                "; {} torn region(s) split by estimated count; check and correct",
                n_multi.len()
            );
        }
        if result.disc.is_none() {
            msg += ". No black circle found.";
        }
        if self.px_per_mm.is_none() {
            msg += " Tip: set the scale first so single holes and torn regions are told apart by size.";
        }
        self.status = msg;
        self.select_group(if self.groups.is_empty() {
            None
        } else {
            Some(0)
        });
        false
    }

    // ----------------------------------------------------------------- groups
    pub fn members(&self, gi: usize) -> Vec<usize> {
        (0..self.impacts.len())
            .filter(|&i| self.impacts[i].group == gi)
            .collect()
    }

    /// The selected group index, creating "G1" when there is none.
    pub fn ensure_group(&mut self) -> usize {
        if self.groups.is_empty() {
            self.groups.push(Group {
                label: "G1".into(),
                circle: None,
            });
            self.cur_group = Some(0);
        }
        match self.cur_group.filter(|g| *g < self.groups.len()) {
            Some(g) => g,
            None => {
                self.cur_group = Some(0);
                0
            }
        }
    }

    pub fn unique_label(&self, base: &str) -> String {
        let taken = |l: &str| self.groups.iter().any(|g| g.label == l);
        if !taken(base) {
            return base.into();
        }
        (2..)
            .map(|n| format!("{base} ({n})"))
            .find(|l| !taken(l))
            .unwrap_or_default()
    }

    pub fn select_group(&mut self, gi: Option<usize>) {
        self.cur_group = gi.filter(|g| *g < self.groups.len());
    }

    pub fn new_group(&mut self) {
        let v = self.unique_label(&format!("G{}", self.groups.len() + 1));
        self.ask("New group", "Group name:", &v, Purpose::NewGroup);
    }

    pub fn rename_group(&mut self) {
        let Some(gi) = self.cur_group.filter(|g| *g < self.groups.len()) else {
            return info("Rename group", "Select a group first.");
        };
        let v = self.groups[gi].label.clone();
        self.ask("Rename group", "Group name:", &v, Purpose::RenameGroup);
    }

    pub fn delete_group(&mut self) {
        let Some(gi) = self.cur_group.filter(|g| *g < self.groups.len()) else {
            return info("Delete group", "Select a group first.");
        };
        let n = self.members(gi).len();
        let mut msg = format!("Delete group '{}'", self.groups[gi].label);
        msg += &if n > 0 {
            format!(
                " and its {n} impact(s)?\n(Use 'Move impact to selected group' first to keep shots.)"
            )
        } else {
            "?".into()
        };
        if !ask_yes_no("Delete group", &msg) {
            return;
        }
        self.impacts.retain(|i| i.group != gi);
        for imp in &mut self.impacts {
            if imp.group > gi {
                imp.group -= 1;
            }
        }
        self.groups.remove(gi);
        self.select_group(if self.groups.is_empty() {
            None
        } else {
            Some(gi.min(self.groups.len() - 1))
        });
    }

    pub fn auto_group_circles(&mut self) {
        let Some(p) = &self.photo else {
            return info("Auto-group", "Open an image first.");
        };
        let targets = find_targets(&imgproc::gray(&p.image), 0.45);
        if targets.len() < 2 {
            return info(
                "Auto-group",
                &format!(
                    "{} target circle(s) found; need at least 2 to group by target. Use 'Auto-group: distance' or create groups by hand.",
                    targets.len()
                ),
            );
        }
        self.groups = assign_groups(&mut self.impacts, &targets);
        self.select_group(Some(0));
        self.status = format!(
            "{} target circles found; impacts assigned to the nearest.",
            self.groups.len()
        );
    }

    pub fn auto_group_distance(&mut self) {
        if self.impacts.is_empty() {
            return info("Auto-group", "Detect or add impacts first.");
        }
        let text = |u: &str| format!("Shots closer than this belong to the same group ({u}):");
        if self.px_per_mm.is_some() {
            let v = (to_unit(DEFAULT_CLUSTER_MM, &self.unit) * 100.0).round() / 100.0;
            let t = text(&self.unit);
            self.ask(
                "Auto-group by distance",
                &t,
                &v.to_string(),
                Purpose::ClusterDistance { in_px: false },
            );
        } else {
            self.ask(
                "Auto-group by distance",
                &text("pixels"),
                "150",
                Purpose::ClusterDistance { in_px: true },
            );
        }
    }

    // ------------------------------------------------------------------ modes
    pub fn set_mode(&mut self, mode: Option<Mode>) {
        if matches!(mode, Some(Mode::Add | Mode::Assign)) {
            self.ensure_group();
        }
        self.mode = mode;
        if mode == Some(Mode::Scale) {
            self.scale_points.clear();
        }
    }

    pub fn mode_hint(&self) -> String {
        let label = self
            .cur_group
            .and_then(|g| self.groups.get(g))
            .map_or("?", |g| g.label.as_str());
        match self.mode {
            Some(Mode::Scale) => "Click 2 points on the image whose real distance you know.".into(),
            Some(Mode::Add) => format!("Click on the image to add an impact to group '{label}'. (Pick another tool to stop.)"),
            Some(Mode::Remove) => "Click on an impact to remove it.".into(),
            Some(Mode::Assign) => format!(
                "Click on an impact to move it to group '{label}'. Select another group in the list to change the destination."
            ),
            Some(Mode::Backing) => "Click inside a hole, on the background seen through it (zoom in first). The magenta circle is the sampled disc; its texture is kept, not just one pixel. Sample a few holes if the light is uneven.".into(),
            None => String::new(),
        }
    }

    fn nearest_impact(&self, x: f64, y: f64) -> Option<usize> {
        let d = |i: &Impact| (i.x - x).hypot(i.y - y);
        let (i, imp) = self
            .impacts
            .iter()
            .enumerate()
            .min_by(|a, b| d(a.1).total_cmp(&d(b.1)))?;
        let tolerance = CLICK_TOLERANCE_PX.max(self.style.impact_radius(self.view.zoom));
        (d(imp) * self.view.scale < tolerance).then_some(i)
    }

    /// A click with the active tool at image coordinates (x, y).
    pub fn on_click(&mut self, x: f64, y: f64) {
        let Some((iw, ih)) = self.photo.as_ref().map(Photo::size) else {
            return;
        };
        if !(0.0..iw).contains(&x) || !(0.0..ih).contains(&y) {
            return;
        }
        match self.mode {
            Some(Mode::Scale) => {
                self.scale_points.push((x, y));
                if let [(x1, y1), (x2, y2)] = self.scale_points[..] {
                    let px = (x2 - x1).hypot(y2 - y1);
                    self.ask(
                        "Set scale",
                        &format!("Measured segment: {px:.1} px\nReal length:"),
                        "",
                        Purpose::Scale { px },
                    );
                }
            }
            Some(Mode::Add) => {
                let gi = self.ensure_group();
                self.impacts.push(Impact {
                    manual: true,
                    group: gi,
                    ..Impact::at(x, y)
                });
            }
            Some(Mode::Remove) => {
                if let Some(i) = self.nearest_impact(x, y) {
                    self.impacts.remove(i);
                }
            }
            Some(Mode::Assign) => {
                if let Some(i) = self.nearest_impact(x, y) {
                    self.impacts[i].group = self.ensure_group();
                }
            }
            Some(Mode::Backing) => self.add_backing_sample(x, y),
            None => {}
        }
    }

    // ---------------------------------------------------- hole background colour
    fn save_backing(&self) {
        let v = Value::Array(self.backing.iter().map(BackingSample::to_json).collect());
        let r = self.db.set_setting(BACKING_SETTING, &v.to_string());
        self.report("Settings", r);
    }

    fn add_backing_sample(&mut self, x: f64, y: f64) {
        let Some(p) = &self.photo else { return };
        let Some(smp) =
            detection::sample_backing(&p.image, x, y, f64::from(self.brush_r) / self.view.scale)
        else {
            self.status = "Background sample: the disc is outside the photo.".into();
            return;
        };
        let (m, _, _) =
            detection::backing_match_image(&p.image, std::slice::from_ref(&smp), self.backing_tol);
        let share = m.iter().filter(|b| **b).count() as f64 / m.len().max(1) as f64;
        let mut msg = format!(
            "Background sample {} added: {} pixels, mean colour {}. Press 'Analyse impacts' to use it (tick 'Show matching pixels' to check the tolerance).",
            self.backing.len() + 1,
            smp.n,
            smp.rgb_hex()
        );
        if share > BACKING_WARN_SHARE {
            msg = format!(
                "Warning: this colour also matches {:.0}% of the photo (paper or print of the same colour), where holes cannot be told apart from it. Check with 'Show matching pixels', lower the tolerance, or use the Neural network detector for such holes. {msg}",
                share * 100.0
            );
        }
        self.backing.push(smp);
        self.save_backing();
        self.backing_changed();
        self.status = msg;
    }

    pub fn remove_backing(&mut self, i: usize) {
        if i < self.backing.len() {
            self.backing.remove(i);
            self.save_backing();
            self.backing_changed();
        }
    }

    pub fn clear_backing(&mut self) {
        self.backing.clear();
        self.save_backing();
        self.backing_changed();
    }

    /// Recompute the matching-pixels overlay (uploaded on the next frame).
    pub fn backing_changed(&mut self) {
        self.backing_tex = None;
        self.textures_dirty = true;
    }

    /// Upload the photo texture and the overlay when they changed.
    pub fn sync_textures(&mut self, ctx: &egui::Context) {
        let nearest = self.view.scale >= 4.0;
        if let Some(p) = &mut self.photo
            && (p.texture.is_none() || p.nearest != nearest)
        {
            // crisp pixels when far in, smooth otherwise
            let opts = if nearest {
                TextureOptions::NEAREST
            } else {
                TextureOptions::LINEAR
            };
            let max = ctx.input(|i| i.max_texture_side);
            let img = if p.display.width().max(p.display.height()) > max {
                let f = max as f64 / f64::from(p.image.width().max(p.image.height()));
                let small = imgproc::resize_area(
                    &p.image,
                    (f64::from(p.image.width()) * f) as u32,
                    (f64::from(p.image.height()) * f) as u32,
                );
                Arc::new(ColorImage::from_rgb(
                    [small.width() as usize, small.height() as usize],
                    small.as_raw(),
                ))
            } else {
                p.display.clone()
            };
            match &mut p.texture {
                Some(t) => t.set(img, opts),
                None => p.texture = Some(ctx.load_texture("photo", img, opts)),
            }
            p.nearest = nearest;
        }
        if !self.textures_dirty {
            return;
        }
        self.textures_dirty = false;
        if let (true, false, Some(p)) = (self.show_backing, self.backing.is_empty(), &self.photo) {
            let (m, w, h) =
                detection::backing_match_image(&p.image, &self.backing, self.backing_tol);
            let px: Vec<egui::Color32> = m
                .iter()
                .map(|&b| {
                    if b {
                        egui::Color32::from_rgba_unmultiplied(255, 0, 255, 150)
                    } else {
                        egui::Color32::TRANSPARENT
                    }
                })
                .collect();
            let img = ColorImage::new([w as usize, h as usize], px);
            self.backing_tex = Some(ctx.load_texture("backing", img, TextureOptions::NEAREST));
        }
    }

    // -------------------------------------------------------------- statistics
    /// Per-group statistics (only groups with shots, only with a scale) and the photo summary.
    pub fn stats(&self) -> (Vec<Option<GroupStats>>, Summary) {
        let per: Vec<Option<GroupStats>> = (0..self.groups.len())
            .map(|gi| {
                let pts: Vec<(f64, f64)> = self
                    .members(gi)
                    .iter()
                    .map(|&i| (self.impacts[i].x, self.impacts[i].y))
                    .collect();
                self.px_per_mm.and_then(|s| group_stats(&pts, s))
            })
            .collect();
        let summary = summarize_groups(&per.iter().flatten().copied().collect::<Vec<_>>());
        (per, summary)
    }

    // -------------------------------------------------------------- persistence
    pub fn save_record(&mut self) {
        let (per, summary) = self.stats();
        let Some(px_per_mm) = self.px_per_mm.filter(|_| per.iter().any(Option::is_some)) else {
            return info(
                "Save",
                "Set the scale and detect at least one impact first.",
            );
        };
        let earlier = self
            .db
            .sessions_with_source(&self.source_name)
            .unwrap_or_default();
        if !earlier.is_empty() {
            let ids: Vec<String> = earlier.iter().map(|i| format!("#{i}")).collect();
            let msg = format!(
                "Record(s) {} were already saved from a photo named '{}'.\n\nSave another record? It gets its own number and its own photo copy, nothing is overwritten.",
                ids.join(", "),
                self.source_name
            );
            if !ask_yes_no("Save", &msg) {
                return;
            }
        }
        // coordinates and scale are stored in the copy's pixels so "Load record" lines up
        let k = self
            .photo
            .as_ref()
            .map_or(1.0, |p| stored_factor(p.image.width(), p.image.height()));
        let records: Vec<GroupRecord> = self
            .groups
            .iter()
            .enumerate()
            .filter_map(|(gi, g)| {
                let st = per[gi]?;
                let points_px = self
                    .members(gi)
                    .iter()
                    .map(|&i| {
                        (
                            self.impacts[i].x * k,
                            self.impacts[i].y * k,
                            self.impacts[i].manual,
                        )
                    })
                    .collect();
                Some(GroupRecord {
                    label: g.label.clone(),
                    stats: st,
                    points_px,
                    circle: g.circle.map(|(x, y, r)| (x * k, y * k, r * k)),
                })
            })
            .collect();
        let f = |i: usize| self.form[i].trim().to_string();
        let meta = SessionMeta {
            source_name: self.source_name.clone(),
            shot_date: f(0),
            weapon: f(1),
            distance: f(2),
            ammo: f(3),
            notes: f(4),
            ..Default::default()
        };
        let db_path = self.db.path.clone();
        let source = self.source_name.clone();
        let image = self.photo.as_ref().map(|p| &p.image);
        let mut store = |sid: i64| -> anyhow::Result<String> {
            match image {
                Some(img) => Ok(store_image(img, &db_path, &source, Some(sid))?.0),
                None => Ok(String::new()),
            }
        };
        let unit = self.unit.clone();
        match self
            .db
            .save_session(&records, px_per_mm * k, &unit, &meta, Some(&mut store))
        {
            Ok(sid) => {
                let rel = self
                    .db
                    .get_session(sid)
                    .ok()
                    .flatten()
                    .map(|s| s.image_path)
                    .filter(|p| !p.is_empty());
                let mut msg = format!(
                    "Saved record #{sid}: {} group(s), {} shots, image copy {}.",
                    records.len(),
                    summary.total_shots,
                    rel.as_deref().unwrap_or("none")
                );
                let skipped = self.groups.len() - records.len();
                if skipped > 0 {
                    msg += &format!(" {skipped} empty group(s) not stored.");
                }
                self.status = msg;
                self.refresh_records();
            }
            Err(e) => error(
                "Save",
                &format!("Could not save the record; nothing was saved:\n{e:#}"),
            ),
        }
    }

    /// Restore a saved record: stored photo copy, scale, groups, impacts, form.
    pub fn load_record_id(&mut self, sid: i64) {
        let s = match self.db.get_session(sid) {
            Ok(Some(s)) => s,
            Ok(None) => return,
            Err(e) => return error("Load", &format!("{e:#}")),
        };
        // read everything before touching the current analysis, so a failed read leaves it as it is
        let (rows, impact_rows) = match (self.db.get_groups(sid), self.db.get_impacts(sid)) {
            (Ok(g), Ok(i)) => (g, i),
            (Err(e), _) | (_, Err(e)) => {
                return error("Load", &format!("Cannot read record #{sid}:\n{e:#}"));
            }
        };
        match resolve_image_path(&s.image_path, &self.db.path) {
            Some(p) => {
                self.load_photo(&p);
            }
            None => {
                warn("Load", "Image file not found; showing data only.");
                self.photo = None;
            }
        }
        // keep the original photo name, not the name of the stored copy
        self.source_name = if s.source_name.is_empty() {
            source_name_of(&s.image_path, &Default::default())
        } else {
            s.source_name.clone()
        };
        self.unit = s.unit.clone();
        self.set_scale(s.px_per_mm, &format!("from record #{}", s.id));
        self.groups = rows
            .iter()
            .map(|r| Group {
                label: r.label.clone(),
                circle: r.circle,
            })
            .collect();
        if self.groups.is_empty() {
            self.groups.push(Group {
                label: "G1".into(),
                circle: None,
            });
        }
        self.impacts = impact_rows
            .iter()
            .map(|r| Impact {
                manual: r.manual,
                group: r
                    .group_id
                    .and_then(|g| rows.iter().position(|row| row.id == g))
                    .unwrap_or(0),
                ..Impact::at(r.x_px, r.y_px)
            })
            .collect();
        self.form = [
            s.shot_date.clone(),
            s.weapon.clone(),
            s.distance.clone(),
            s.ammo.clone(),
            s.notes.clone(),
        ];
        self.select_group(Some(0));
        self.tab = Tab::Analyse;
        self.status = format!(
            "Loaded record #{sid}: {} group(s), {} impacts.",
            self.groups.len(),
            self.impacts.len()
        );
    }

    // ----------------------------------------------------------- training label
    /// Path, relative to base, of the photo a training label refers to (a copy in
    /// training/images/ for a photo outside base or a turned photo).
    fn label_photo(&self, base: &Path, name: &str) -> anyhow::Result<PathBuf> {
        let p = self
            .photo
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no photo"))?;
        let src = std::path::absolute(&p.path)?;
        let dir = base.join(IMAGES_DIR);
        let dst = if self.rotation != 0 {
            dir.join(format!("{name}_rot{}.png", self.rotation))
        } else {
            if let Ok(rel) = src.strip_prefix(base) {
                return Ok(rel.to_path_buf());
            }
            let file = src
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (stem, ext) = (
                src.file_stem()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                src.extension()
                    .map(|e| format!(".{}", e.to_string_lossy()))
                    .unwrap_or_default(),
            );
            let mut dst = dir.join(&file);
            let mut k = 2;
            while dst.exists() && std::fs::read(&dst)? != std::fs::read(&src)? {
                dst = dir.join(format!("{stem}_{k}{ext}"));
                k += 1;
            }
            dst
        };
        std::fs::create_dir_all(&dir)?;
        if self.rotation != 0 {
            // replaces an earlier export of the same turn, only once fully written
            let tmp = dst.with_extension("png.tmp");
            let r = p
                .image
                .save_with_format(&tmp, image::ImageFormat::Png)
                .map_err(anyhow::Error::from)
                .and_then(|_| {
                    std::fs::rename(&tmp, &dst)?;
                    Ok(())
                });
            let _ = std::fs::remove_file(&tmp);
            r?;
        } else if !dst.exists() {
            std::fs::copy(&src, &dst)?;
        }
        Ok(dst.strip_prefix(base)?.to_path_buf())
    }

    pub fn save_training_label(&mut self) {
        let Some(p) = &self.photo else {
            return info("Training label", "Open an image first.");
        };
        if self.impacts.is_empty()
            && !ask_yes_no(
                "Training label",
                "There is no impact. Save the photo as an example without any hole?",
            )
        {
            return;
        }
        let Some(base) = std::path::absolute(&self.db.path)
            .ok()
            .and_then(|d| d.parent().map(Path::to_path_buf))
        else {
            return;
        };
        let name = if self.source_name.is_empty() {
            p.path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        } else {
            self.source_name.clone()
        };
        let path = label_path(&base, &name);
        let fname = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if path.exists() && !ask_yes_no("Training label", &format!("{fname} exists. Replace it?")) {
            return;
        }
        let rel = match self.label_photo(&base, &name) {
            Ok(r) => r,
            Err(e) => return error("Training label", &format!("Cannot copy the photo:\n{e:#}")),
        };
        let (w, h) = p.image.dimensions();
        let r = match self.px_per_mm {
            Some(s) => self.hole_mm / 2.0 * s,
            None if self.single_hole_area > 0.0 => {
                (self.single_hole_area / std::f64::consts::PI).sqrt()
            }
            None => f64::from(w.max(h)) / 100.0,
        };
        let r1 = |v: f64| (v * 10.0).round() / 10.0;
        let label = json!({
            "image": rel.to_string_lossy().replace('\\', "/"),
            "width": w, "height": h,
            "source": format!("app export {}", chrono::Local::now().format("%Y-%m-%d")),
            "r_default": r1(r),
            "holes": self.impacts.iter().map(|i| json!({"x": r1(i.x), "y": r1(i.y), "r": null})).collect::<Vec<_>>(),
            "ignore": [],
        });
        let Value::Object(label) = label else { return };
        match save_label(&path, &label) {
            Ok(()) => {
                self.status = format!(
                    "Training label saved: {} ({} holes). Retrain with training/train_hole_model.py.",
                    path.display(),
                    self.impacts.len()
                );
            }
            Err(e) => error(
                "Training label",
                &format!("Cannot write {}:\n{e:#}", path.display()),
            ),
        }
    }

    // ------------------------------------------------------------------ records
    pub fn refresh_records(&mut self) {
        match self.db.list_sessions() {
            Ok(rows) => self.records = rows,
            Err(e) => self.avg_text = format!("Cannot read the records: {e:#}"),
        }
        let ids: BTreeSet<i64> = self.records.iter().map(|r| r.id).collect();
        self.selected.retain(|i| ids.contains(i));
    }

    /// The records matching every filter pattern, in list order.
    pub fn listed(&self) -> Vec<&SessionRow> {
        let pats: Vec<(&str, &str)> = RECORD_FILTERS
            .iter()
            .zip(&self.filters)
            .filter(|(_, p)| !p.trim().is_empty())
            .map(|(c, p)| (c.0, p.as_str()))
            .collect();
        self.records
            .iter()
            .filter(|r| {
                impact_core::recordfilter::row_matches(|c| r.column(c), pats.iter().copied())
            })
            .collect()
    }

    /// Selected ids still listed, in list order (or every listed id).
    pub fn selected_ids(&self, all_rows: bool) -> Vec<i64> {
        self.listed()
            .iter()
            .map(|r| r.id)
            .filter(|i| all_rows || self.selected.contains(i))
            .collect()
    }

    pub fn compute_average(&mut self, all_rows: bool) {
        let ids = self.selected_ids(all_rows);
        let agg = match self.db.aggregate(&ids) {
            Ok(Some(a)) => a,
            Ok(None) => {
                self.avg_text = "No records selected.".into();
                return;
            }
            Err(e) => return error("Average", &format!("{e:#}")),
        };
        let (s, n) = agg;
        let mut lines = vec![
            format!(
                "{n} record(s), {} group(s), {} shots. Mean ± sample std-dev (σ, n-1) over the groups:",
                s.count, s.total_shots
            ),
            format!("  {:<14} {:^20}  {:^20}", "", "cm", "inch"),
        ];
        for (txt, (m, sd)) in [
            ("Width", s.width_mm),
            ("Height", s.height_mm),
            ("Diameter", s.diameter_mm),
        ] {
            let cols: Vec<String> = UNITS
                .iter()
                .map(|u| format!("{:7.2} ± {:5.2} {u:<4}", to_unit(m, u), to_unit(sd, u)))
                .collect();
            lines.push(format!("  {txt:<14} {}", cols.join("  ")));
        }
        let cols: Vec<String> = UNITS
            .iter()
            .map(|u| format!("{:7.2}          {u:<4}", to_unit(s.diameter_p90_mm, u)))
            .collect();
        lines.push(format!(
            "  {:<14} {}   (90 % of the groups are at or below)",
            "Diameter P90",
            cols.join("  ")
        ));
        lines.push(format!(
            "  {:<14} {:7.1} ± {:5.1}",
            "Shots / group", s.n_shots.0, s.n_shots.1
        ));
        self.avg_text = lines.join("\n");
    }

    pub fn load_selected_record(&mut self) {
        match self.selected_ids(false)[..] {
            [id] => self.load_record_id(id),
            _ => info("Load", "Select exactly one record."),
        }
    }

    pub fn delete_records(&mut self) {
        let ids = self.selected_ids(false);
        if ids.is_empty()
            || !ask_yes_no(
                "Delete",
                &format!("Delete {} record(s)? This cannot be undone.", ids.len()),
            )
        {
            return;
        }
        let mut removed = 0;
        for (done, &sid) in ids.iter().enumerate() {
            match self.db.delete_session(sid) {
                Ok(file) => removed += usize::from(file),
                Err(e) => {
                    self.refresh_records();
                    self.avg_text = format!("Deleted {done} of {} record(s).", ids.len());
                    return error("Delete", &format!("Cannot delete record #{sid}:\n{e:#}"));
                }
            }
        }
        self.refresh_records();
        self.avg_text = format!(
            "Deleted {} record(s) and {removed} stored image(s).",
            ids.len()
        );
    }

    /// Write the selected records (or all listed ones) to a CSV file for Excel.
    pub fn export_records(&mut self) {
        let (selected, listed) = (self.selected_ids(false), self.selected_ids(true));
        if listed.is_empty() {
            return info("Export", "There is no record to export.");
        }
        let mut ids = listed.clone();
        if !selected.is_empty() && selected.len() < listed.len() {
            let msg = format!(
                "Export only the {} selected record(s)?\n\nNo: export all {} listed records.",
                selected.len(),
                listed.len()
            );
            match ask_yes_no_cancel("Export", &msg) {
                None => return,
                Some(true) => ids = selected,
                Some(false) => {}
            }
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title("Export records")
            .add_filter("CSV for Excel", &["csv"])
            .set_file_name(format!(
                "impact-scanner-records-{}.csv",
                chrono::Local::now().format("%Y-%m-%d")
            ))
            .save_file()
        else {
            return;
        };
        let (sep, dec) = export::excel_separators();
        let sessions: Vec<SessionRow> = self
            .records
            .iter()
            .filter(|r| ids.contains(&r.id))
            .cloned()
            .collect();
        let sessions: Vec<SessionRow> = ids
            .iter()
            .filter_map(|i| sessions.iter().find(|s| s.id == *i).cloned())
            .collect();
        let groups = sessions
            .iter()
            .map(|s| (s.id, self.db.get_groups(s.id).unwrap_or_default()))
            .collect();
        let rows = export::export_rows(&sessions, &groups, &self.db.path, &self.unit, &dec);
        match export::write_csv(&path, &rows, &sep) {
            Ok(()) => {
                self.avg_text = format!(
                    "Exported {} record(s), {} group row(s), sizes in {}, to {}",
                    sessions.len(),
                    rows.len() - 1,
                    self.unit,
                    path.display()
                );
            }
            Err(e) => error("Export", &format!("Cannot write the file:\n{e}")),
        }
    }

    pub fn save_style(&self) {
        let r = self.db.set_setting(STYLE_SETTING, &self.style.to_json());
        self.report("Settings", r);
    }
}
