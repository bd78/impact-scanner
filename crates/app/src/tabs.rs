//! Window layout: coloured tab bar, Analyse (tools | photo | groups), Records & averages,
//! Parameters (ui.py `_build*`). Actions are methods of `App`.

use eframe::egui::{
    self, Align, Button, Color32, ComboBox, DragValue, Grid, Layout, RichText, ScrollArea, Sense,
    TextEdit, Ui, pos2, vec2,
};
use egui_extras::{Column, TableBuilder};
use impact_core::drawstyle::{
    DrawStyle, ELEMENTS, GROUP_COLOUR, IMPACT_SIZE_RANGE, LINE_STYLES, WIDTH_RANGE, parse_hex,
};
use impact_core::stats::to_unit;

use crate::app::{App, DETECTORS, FILTER_SUGGEST, FORM, Mode, Purpose, RECORD_FILTERS, Tab, UNITS};
use crate::draw::{self, hex};
use crate::view::{ZOOM_MAX, ZOOM_STEP};

const TABS: [(Tab, &str, &str); 3] = [
    (Tab::Analyse, "Analyse", "#2f6db3"),
    (Tab::Records, "Records & averages", "#2e8b57"),
    (Tab::Parameters, "Parameters", "#c96f1e"),
];
/// share of white mixed into the colour of an unselected tab
const TAB_TINT: f32 = 0.7;
/// background samples shown as swatches (the rest as "+n")
const MAX_SWATCHES: usize = 7;

fn tint(c: Color32, amount: f32) -> Color32 {
    let m = |v: u8| (f32::from(v) + (255.0 - f32::from(v)) * amount).round() as u8;
    Color32::from_rgb(m(c.r()), m(c.g()), m(c.b()))
}

fn heading(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).strong().size(15.0));
}

pub fn ui(app: &mut App, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    app.sync_textures(&ctx);
    egui::Panel::top("tabs").show(ui, |ui| {
        let colour = TABS
            .iter()
            .find(|t| t.0 == app.tab)
            .map_or(Color32::GRAY, |t| hex(t.2));
        ui.horizontal(|ui| {
            for (tab, name, c) in TABS {
                let c = hex(c);
                let selected = app.tab == tab;
                let text = if selected {
                    RichText::new(name).color(Color32::WHITE).strong()
                } else {
                    RichText::new(name).color(c)
                };
                let b = Button::new(text.size(14.0))
                    .fill(if selected { c } else { tint(c, TAB_TINT) })
                    .min_size(vec2(0.0, 28.0));
                if ui.add(b).clicked() && !selected {
                    app.tab = tab;
                    app.refresh_records();
                }
            }
        });
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 4.0), Sense::hover());
        ui.painter().rect_filled(r, 0.0, colour);
    });
    match app.tab {
        Tab::Analyse => analyse(app, ui),
        Tab::Records => records(app, ui),
        Tab::Parameters => parameters(app, ui),
    }
    prompt(app, &ctx);
    if app.poll_analysis() {
        // blocks edits to the photo until the result lands, like the frozen Python window did
        egui::Modal::new(egui::Id::unique("busy")).show(&ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Analysing impacts…");
            });
        });
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }
}

// --------------------------------------------------------------------- Analyse
fn analyse(app: &mut App, ui: &mut Ui) {
    egui::Panel::left("tools")
        .resizable(false)
        .exact_size(230.0)
        .show(ui, |ui| {
            ScrollArea::vertical().show(ui, |ui| tools(app, ui));
        });
    egui::Panel::right("groups")
        .resizable(false)
        .exact_size(380.0)
        .show(ui, |ui| {
            ScrollArea::vertical().show(ui, |ui| groups_panel(app, ui));
        });
    egui::CentralPanel::no_frame().show(ui, |ui| {
        egui::Panel::top("zoombar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                let size = app.photo.as_ref().map(|p| p.size());
                if ui.button(" − ").clicked()
                    && let Some(s) = size
                {
                    app.view.zoom_at(1.0 / ZOOM_STEP, None, s);
                }
                if ui.button(" + ").clicked()
                    && let Some(s) = size
                {
                    app.view.zoom_at(ZOOM_STEP, None, s);
                }
                // the slider works on log(zoom) so every notch is the same relative step
                let mut lz = app.view.zoom.ln();
                let slider = egui::Slider::new(&mut lz, 0.0..=ZOOM_MAX.ln()).show_value(false);
                if ui.add_sized([180.0, 18.0], slider).changed()
                    && let Some(s) = size
                {
                    app.view.zoom_at(lz.exp() / app.view.zoom, None, s);
                }
                if ui.button("Fit").clicked() {
                    app.view.reset();
                }
                if ui.button("Zoom to group").clicked() {
                    zoom_to_group(app);
                }
                let z = if size.is_none() {
                    "Zoom: -".to_string()
                } else if app.view.zoom == 1.0 {
                    "Zoom: fit".into()
                } else {
                    format!("Zoom: ×{:.1}", app.view.zoom)
                };
                ui.add_sized([90.0, 18.0], egui::Label::new(z));
                ui.label(
                    RichText::new("Ctrl+click: in · Ctrl+right-click: out · right-drag: pan")
                        .color(Color32::from_gray(0x99)),
                );
            });
        });
        egui::CentralPanel::no_frame().show(ui, |ui| crate::canvas::canvas(app, ui));
    });
}

/// Zoom on the selected group: its target circle, or the box of its shots.
fn zoom_to_group(app: &mut App) {
    let (Some(gi), Some(size)) = (
        app.cur_group.filter(|g| *g < app.groups.len()),
        app.photo.as_ref().map(|p| p.size()),
    ) else {
        return;
    };
    if let Some((cx, cy, r)) = app.groups[gi].circle {
        let m = r * 1.1;
        app.view.zoom_to_box((cx - m, cy - m, cx + m, cy + m), size);
        return;
    }
    let pts: Vec<(f64, f64)> = app
        .impacts
        .iter()
        .filter(|i| i.group == gi)
        .map(|i| (i.x, i.y))
        .collect();
    if pts.is_empty() {
        return;
    }
    let (x0, x1) = pts
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
    let (y0, y1) = pts
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let m = 0.25 * (x1 - x0).max(y1 - y0) + app.px_per_mm.map_or(50.0, |s| 10.0 * s);
    app.view.zoom_to_box((x0 - m, y0 - m, x1 + m, y1 + m), size);
}

fn tool_button(app: &mut App, ui: &mut Ui, text: &str, mode: Mode) {
    let b = Button::new(text).selected(app.mode == Some(mode));
    if ui.add_sized([ui.available_width(), 22.0], b).clicked() {
        app.set_mode(Some(mode));
    }
}

fn wide(ui: &mut Ui, text: &str) -> bool {
    ui.add_sized([ui.available_width(), 22.0], Button::new(text))
        .clicked()
}

fn tools(app: &mut App, ui: &mut Ui) {
    if wide(ui, "1. Open image…") {
        app.open_image();
    }
    ui.columns(2, |c| {
        if c[0]
            .add_sized([c[0].available_width(), 22.0], Button::new("⟲ Rotate left"))
            .clicked()
        {
            app.rotate_photo(false);
        }
        if c[1]
            .add_sized(
                [c[1].available_width(), 22.0],
                Button::new("Rotate right ⟳"),
            )
            .clicked()
        {
            app.rotate_photo(true);
        }
    });
    ui.separator();
    ui.label("2. Scale");
    tool_button(app, ui, "Measure 2 points", Mode::Scale);
    if wide(ui, "Auto: from outer black circle") {
        app.auto_scale();
    }
    let c = if app.px_per_mm.is_some() {
        Color32::from_rgb(0, 150, 0)
    } else {
        Color32::RED
    };
    ui.label(RichText::new(&app.scale_text).color(c));
    ui.separator();
    ui.label("3. Detection");
    Grid::new("params").num_columns(2).show(ui, |ui| {
        ui.label("Hole max bright. (% paper)");
        ui.add(DragValue::new(&mut app.paper_pct).range(1..=100));
        ui.end_row();
        ui.label("Colour saturation (0-255)");
        ui.add(DragValue::new(&mut app.sat).range(0..=255));
        ui.end_row();
        ui.label("Open kernel (px)");
        ui.add(DragValue::new(&mut app.kernel).range(1..=99));
        ui.end_row();
        ui.label("Min area (px²)");
        ui.add(DragValue::new(&mut app.min_area).range(0..=100_000));
        ui.end_row();
        ui.label("Hole core Ø (mm)");
        ui.add(
            DragValue::new(&mut app.hole_mm)
                .range(0.1..=50.0)
                .speed(0.1),
        );
        ui.end_row();
        ui.label("Shots fired (opt.)");
        ui.add(TextEdit::singleline(&mut app.shots).desired_width(50.0));
        ui.end_row();
    });
    ui.group(|ui| {
        ui.label("Hole background colour");
        tool_button(app, ui, "Pick in a hole (click)", Mode::Backing);
        ui.horizontal(|ui| {
            let mut remove = None;
            if app.backing.is_empty() {
                ui.label(RichText::new("no colour").color(Color32::GRAY));
            }
            // compact swatches, so 7 of them, "+n" and Clear fit the panel width
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.spacing_mut().button_padding = vec2(0.0, 0.0);
            for (i, smp) in app.backing.iter().take(MAX_SWATCHES).enumerate() {
                let [r, g, b] = smp.rgb();
                let sw = Button::new("")
                    .fill(Color32::from_rgb(r, g, b))
                    .min_size(vec2(14.0, 16.0));
                if ui.add(sw).on_hover_text("click to remove").clicked() {
                    remove = Some(i);
                }
            }
            if app.backing.len() > MAX_SWATCHES {
                ui.label(format!("+{}", app.backing.len() - MAX_SWATCHES));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Clear").clicked() {
                    app.clear_backing();
                }
            });
            if let Some(i) = remove {
                app.remove_backing(i);
            }
        });
        Grid::new("backing").num_columns(2).show(ui, |ui| {
            ui.label("Disc radius (screen px)");
            ui.add(DragValue::new(&mut app.brush_r).range(2..=60));
            ui.end_row();
            ui.label("Tolerance (σ)");
            if ui
                .add(
                    DragValue::new(&mut app.backing_tol)
                        .range(1.0..=8.0)
                        .speed(0.05)
                        .fixed_decimals(1),
                )
                .changed()
            {
                app.backing_changed();
            }
            ui.end_row();
        });
        ui.checkbox(&mut app.backing_only, "Use only this colour");
        if ui
            .checkbox(&mut app.show_backing, "Show matching pixels")
            .changed()
        {
            app.backing_changed();
        }
    });
    ui.horizontal(|ui| {
        ui.label("Detector");
        let before = app.detector;
        ComboBox::from_id_salt("detector")
            .selected_text(DETECTORS[app.detector])
            .show_ui(ui, |ui| {
                for (i, d) in DETECTORS.iter().enumerate() {
                    ui.selectable_value(&mut app.detector, i, *d);
                }
            });
        if app.detector != before {
            app.detector_changed();
        }
    });
    ui.label(RichText::new(&app.model_info).color(Color32::GRAY).small());
    if wide(ui, "Analyse impacts") {
        app.analyze();
    }
    ui.label("Correct manually:");
    tool_button(app, ui, "Add impact (click)", Mode::Add);
    tool_button(app, ui, "Remove impact (click)", Mode::Remove);
    tool_button(
        app,
        ui,
        "Move impact to selected group (click)",
        Mode::Assign,
    );
    if wide(ui, "Clear all impacts") {
        app.impacts.clear();
    }
    if wide(ui, "Save as training label") {
        app.save_training_label();
    }
    ui.label(RichText::new(app.mode_hint()).color(Color32::from_rgb(80, 140, 255)));
}

fn groups_panel(app: &mut App, ui: &mut Ui) {
    ui.horizontal(|ui| {
        heading(ui, "Groups");
        ui.add_space(16.0);
        ui.label("Display unit:");
        ComboBox::from_id_salt("unit")
            .selected_text(&app.unit)
            .width(60.0)
            .show_ui(ui, |ui| {
                for u in UNITS {
                    ui.selectable_value(&mut app.unit, u.to_string(), u);
                }
            });
    });
    ui.horizontal(|ui| {
        if ui.button("New").clicked() {
            app.new_group();
        }
        if ui.button("Rename").clicked() {
            app.rename_group();
        }
        if ui.button("Delete").clicked() {
            app.delete_group();
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Auto-group: target circles").clicked() {
            app.auto_group_circles();
        }
        if ui.button("Auto-group: distance").clicked() {
            app.auto_group_distance();
        }
    });
    // after the buttons: they can replace the group list, and `per` must match it
    let (per, summary) = app.stats();
    let unit = app.unit.clone();
    let fmt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{:.2}", to_unit(v, &unit)));
    let mut clicked = None;
    let mut zoom = false;
    ui.push_id("gtable", |ui| {
        TableBuilder::new(ui)
            .striped(true)
            .sense(Sense::click())
            .max_scroll_height(9.0 * 20.0)
            .columns(Column::exact(60.0), 5)
            .header(20.0, |mut h| {
                for t in ["Group", "Shots", "Width", "Height", "Diameter"] {
                    h.col(|ui| {
                        ui.strong(t);
                    });
                }
            })
            .body(|body| {
                body.rows(20.0, app.groups.len(), |mut row| {
                    let gi = row.index();
                    let n = app.impacts.iter().filter(|i| i.group == gi).count();
                    let st = per[gi];
                    row.set_selected(app.cur_group == Some(gi));
                    let grey = |s: String| {
                        if n == 0 {
                            RichText::new(s).color(Color32::GRAY)
                        } else {
                            RichText::new(s)
                        }
                    };
                    for s in [
                        app.groups[gi].label.clone(),
                        n.to_string(),
                        fmt(st.map(|s| s.width_mm)),
                        fmt(st.map(|s| s.height_mm)),
                        fmt(st.map(|s| s.diameter_mm)),
                    ] {
                        row.col(|ui| {
                            ui.add(egui::Label::new(grey(s)).selectable(false));
                        });
                    }
                    let r = row.response();
                    if r.clicked() {
                        clicked = Some(gi);
                    }
                    if r.double_clicked() {
                        clicked = Some(gi);
                        zoom = true;
                    }
                });
            });
    });
    if let Some(gi) = clicked {
        app.select_group(Some(gi));
    }
    if zoom {
        zoom_to_group(app);
    }
    ui.add_space(6.0);
    ui.strong("Selected group");
    let no_scale = app.px_per_mm.is_none();
    Grid::new("selected").num_columns(2).show(ui, |ui| {
        let gi = app.cur_group.filter(|g| *g < app.groups.len());
        let n = gi.map(|g| app.impacts.iter().filter(|i| i.group == g).count());
        ui.label("Shots:");
        ui.strong(gi.map_or("-".into(), |g| {
            format!("{}  ({})", n.unwrap_or(0), app.groups[g].label)
        }));
        ui.end_row();
        let st = gi.and_then(|g| per[g]);
        for (txt, v) in [
            ("Width:", st.map(|s| s.width_mm)),
            ("Height:", st.map(|s| s.height_mm)),
            ("Diameter (extreme spread):", st.map(|s| s.diameter_mm)),
        ] {
            ui.label(txt);
            ui.strong(match v {
                Some(v) => format!("{:.2} {unit}", to_unit(v, &unit)),
                None if n.unwrap_or(0) > 0 && no_scale => "- (set scale)".into(),
                None => "-".into(),
            });
            ui.end_row();
        }
    });
    ui.add_space(6.0);
    ui.strong("This image (all groups with shots)");
    Grid::new("summary").num_columns(2).show(ui, |ui| {
        let s = summary;
        let dash = if !app.impacts.is_empty() && no_scale {
            "- (set scale)"
        } else {
            "-"
        };
        ui.label("Groups / shots:");
        ui.strong(if s.count > 0 {
            format!("{} / {}", s.count, s.total_shots)
        } else if !app.groups.is_empty() {
            format!("{} / {}", app.groups.len(), app.impacts.len())
        } else {
            "-".into()
        });
        ui.end_row();
        for (txt, (m, sd)) in [
            ("Width mean ± σ:", s.width_mm),
            ("Height mean ± σ:", s.height_mm),
            ("Diameter mean ± σ:", s.diameter_mm),
        ] {
            ui.label(txt);
            ui.strong(if s.count > 0 {
                format!(
                    "{:.2} ± {:.2} {unit}",
                    to_unit(m, &unit),
                    to_unit(sd, &unit)
                )
            } else {
                dash.into()
            });
            ui.end_row();
        }
        ui.label("Diameter P90:");
        ui.strong(if s.count > 0 {
            format!("{:.2} {unit}", to_unit(s.diameter_p90_mm, &unit))
        } else {
            dash.into()
        });
        ui.end_row();
    });
    ui.separator();
    heading(ui, "Save record");
    Grid::new("form").num_columns(2).show(ui, |ui| {
        for (i, (_, label)) in FORM.iter().enumerate() {
            ui.label(*label);
            ui.add(TextEdit::singleline(&mut app.form[i]).desired_width(220.0));
            ui.end_row();
        }
    });
    if ui
        .add_sized(
            [ui.available_width(), 24.0],
            Button::new("Save to database"),
        )
        .clicked()
    {
        app.save_record();
    }
    ui.label(RichText::new(&app.status).color(Color32::from_rgb(0, 160, 0)));
}

// --------------------------------------------------------------------- Records
fn records(app: &mut App, ui: &mut Ui) {
    egui::CentralPanel::default().show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Refresh").clicked() {
                app.refresh_records();
            }
            if ui.button("Average of selection").clicked() {
                app.compute_average(false);
            }
            if ui.button("Average of all listed").clicked() {
                app.compute_average(true);
            }
            if ui.button("Load record").clicked() {
                app.load_selected_record();
            }
            if ui.button("Delete selected").clicked() {
                app.delete_records();
            }
            if ui.button("Export to Excel (CSV)…").clicked() {
                app.export_records();
            }
        });
        filter_box(app, ui);
        egui::Panel::bottom("avg").show(ui, |ui| {
            ui.label(RichText::new(&app.avg_text).monospace());
        });
        record_table(app, ui);
    });
}

fn filter_box(app: &mut App, ui: &mut Ui) {
    ui.group(|ui| {
        ui.label(
            RichText::new("Filter  (*text* contains, text* starts with, ? one character, >5  <=10  5..10  2026-11-01..2026-11-30, !pattern = not)")
                .small(),
        );
        ui.horizontal(|ui| {
            Grid::new("filters").num_columns(RECORD_FILTERS.len()).show(ui, |ui| {
                for (_, title, _) in RECORD_FILTERS {
                    ui.label(title);
                }
                ui.end_row();
                for (i, (col, _, width)) in RECORD_FILTERS.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let r = ui.add(TextEdit::singleline(&mut app.filters[i]).desired_width(width * 7.0));
                        if r.has_focus() && ui.input(|k| k.key_pressed(egui::Key::Escape)) {
                            app.filters[i].clear();
                        }
                        if FILTER_SUGGEST.contains(col) {
                            // editable list of the values in the database
                            let mut values: Vec<String> =
                                app.records.iter().map(|r| r.column(col)).filter(|v| !v.is_empty()).collect();
                            values.sort_by_key(|v| v.to_lowercase());
                            values.dedup();
                            ui.menu_button("▾", |ui| {
                                for v in values {
                                    if ui.button(&v).clicked() {
                                        app.filters[i] = v;
                                        ui.close();
                                    }
                                }
                            });
                        }
                    });
                }
                ui.end_row();
            });
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    if ui.button("Clear filter").clicked() {
                        app.filters = Default::default();
                    }
                    if ui.button("Select all listed").clicked() {
                        app.selected = app.selected_ids(true).into_iter().collect();
                    }
                });
                ui.horizontal(|ui| {
                    let (n, total) = (app.listed().len(), app.records.len());
                    let filtered = app.filters.iter().any(|f| !f.trim().is_empty());
                    ui.label(if filtered { format!("{n} of {total} records") } else { format!("{total} records") });
                    if ui.button("Unselect all").clicked() {
                        app.selected.clear();
                    }
                });
            });
        });
    });
}

fn record_table(app: &mut App, ui: &mut Ui) {
    let unit = app.unit.clone();
    let rows: Vec<[String; 12]> = app
        .listed()
        .iter()
        .map(|r| {
            let u = |v: f64| format!("{:.2} {unit}", to_unit(v, &unit));
            [
                r.id.to_string(),
                r.shot_date.clone(),
                r.source_name.clone(),
                r.weapon.clone(),
                r.distance.clone(),
                r.ammo.clone(),
                r.n_groups.to_string(),
                r.n_shots.to_string(),
                u(r.width_mm),
                u(r.height_mm),
                u(r.diameter_mm),
                r.notes.clone(),
            ]
        })
        .collect();
    let ids: Vec<i64> = app.listed().iter().map(|r| r.id).collect();
    let heads = [
        "id",
        "date",
        "photo",
        "weapon",
        "distance",
        "ammo",
        "groups",
        "shots",
        "mean width",
        "mean height",
        "mean diameter",
        "notes",
    ];
    let widths = [
        40.0, 90.0, 150.0, 110.0, 70.0, 100.0, 55.0, 50.0, 90.0, 90.0, 100.0, 240.0,
    ];
    let mut clicked = None;
    let mut table = TableBuilder::new(ui).striped(true).sense(Sense::click());
    for w in &widths[..11] {
        table = table.column(Column::initial(*w).resizable(true).clip(true));
    }
    table
        .column(Column::remainder().clip(true))
        .header(20.0, |mut h| {
            for t in heads {
                h.col(|ui| {
                    ui.strong(t);
                });
            }
        })
        .body(|body| {
            body.rows(20.0, rows.len(), |mut row| {
                let i = row.index();
                row.set_selected(app.selected.contains(&ids[i]));
                for v in &rows[i] {
                    row.col(|ui| {
                        ui.add(egui::Label::new(v).selectable(false));
                    });
                }
                if row.response().clicked() {
                    clicked = Some(i);
                }
                if row.response().double_clicked() {
                    app.selected = [ids[i]].into();
                }
            });
        });
    if let Some(i) = clicked {
        let id = ids[i];
        let mods = ui.input(|k| k.modifiers);
        if mods.shift
            && let Some(a) = app.anchor.and_then(|a| ids.iter().position(|x| *x == a))
        {
            // range from the last clicked row
            let (lo, hi) = (a.min(i), a.max(i));
            if !mods.command {
                app.selected.clear();
            }
            app.selected.extend(&ids[lo..=hi]);
        } else if mods.command {
            if !app.selected.remove(&id) {
                app.selected.insert(id);
            }
            app.anchor = Some(id);
        } else {
            app.selected = [id].into();
            app.anchor = Some(id);
        }
    }
}

// ------------------------------------------------------------------ Parameters
fn parameters(app: &mut App, ui: &mut Ui) {
    egui::CentralPanel::default().show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_max_width(560.0);
                heading(ui, "Display of impacts and groups");
                let mut changed = false;
                Grid::new("style").num_columns(5).spacing(vec2(12.0, 6.0)).show(ui, |ui| {
                    for t in ["Element", "Colour", "Group colour", "Line style", "Width (px)"] {
                        ui.strong(t);
                    }
                    ui.end_row();
                    for (k, (key, text)) in ELEMENTS.iter().enumerate() {
                        let custom = &mut app.custom_colours[k];
                        let Some(ls) = app.style.line_mut(key) else { continue };
                        ui.label(*text);
                        let mut group = ls.colour == GROUP_COLOUR;
                        ui.add_enabled_ui(!group, |ui| {
                            let mut rgb = parse_hex(custom).unwrap_or([0, 192, 255]);
                            if ui.color_edit_button_srgb(&mut rgb).changed() {
                                *custom = format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
                                ls.colour = custom.clone();
                                changed = true;
                            }
                        });
                        if ui.checkbox(&mut group, "").changed() {
                            ls.colour = if group { GROUP_COLOUR.into() } else { custom.clone() };
                            changed = true;
                        }
                        ComboBox::from_id_salt(("ls", k)).selected_text(&ls.style).width(90.0).show_ui(ui, |ui| {
                            for s in LINE_STYLES {
                                changed |= ui.selectable_value(&mut ls.style, s.to_string(), s).changed();
                            }
                        });
                        changed |= ui.add(DragValue::new(&mut ls.width).range(WIDTH_RANGE.0..=WIDTH_RANGE.1)).changed();
                        ui.end_row();
                    }
                    ui.label("Impact circle radius (px)");
                    ui.label("");
                    ui.label("");
                    ui.label("");
                    changed |= ui
                        .add(DragValue::new(&mut app.style.impact_size).range(IMPACT_SIZE_RANGE.0..=IMPACT_SIZE_RANGE.1))
                        .changed();
                    ui.end_row();
                });
                changed |= ui
                    .checkbox(&mut app.style.scale_with_zoom, "Impact circles grow with the zoom (same size on the photo)")
                    .changed();
                if ui.button("Reset to defaults").clicked() {
                    app.style = DrawStyle::default();
                    for ((_, l), c) in app.style.lines.iter().zip(app.custom_colours.iter_mut()) {
                        if l.colour != GROUP_COLOUR {
                            c.clone_from(&l.colour);
                        }
                    }
                    changed = true;
                }
                ui.label(
                    RichText::new(
                        "Changes apply at once to the photo and are saved in the database. 'Group colour' uses each group's own colour from the palette instead of the chosen one. The radius is in screen pixels with the whole photo shown (zoom 'fit'); line widths always stay in screen pixels.",
                    )
                    .color(Color32::GRAY),
                );
                if changed {
                    app.save_style();
                }
            });
            ui.add_space(24.0);
            ui.vertical(|ui| {
                heading(ui, "Preview");
                preview(ui, &app.style);
            });
        });
    });
}

/// Two sample groups on a paper-coloured background: one normal, one selected.
fn preview(ui: &mut Ui, style: &DrawStyle) {
    let (resp, p) = ui.allocate_painter(vec2(520.0, 330.0), Sense::hover());
    let o = resp.rect.min;
    p.rect_filled(resp.rect, 0.0, hex("#d8d2c4"));
    type Sample<'a> = (f32, usize, &'a str, bool, &'a [(f32, f32, bool)]);
    let shots: [Sample; 2] = [
        (
            135.0,
            0,
            "G1",
            false,
            &[
                (-30.0, -20.0, false),
                (10.0, -35.0, false),
                (25.0, 15.0, false),
                (-12.0, 30.0, true),
            ],
        ),
        (
            385.0,
            1,
            "G2",
            true,
            &[
                (-25.0, -30.0, false),
                (20.0, -10.0, false),
                (-5.0, 30.0, true),
            ],
        ),
    ];
    for (cx, gi, label, selected, pts) in shots {
        let c = pos2(o.x + cx, o.y + 160.0);
        for rr in [110.0, 85.0, 60.0] {
            p.circle_stroke(
                c,
                rr,
                egui::Stroke::new(if rr == 110.0 { 12.0 } else { 1.0 }, hex("#333333")),
            );
        }
        let pts: Vec<_> = pts
            .iter()
            .map(|&(dx, dy, m)| (pos2(c.x + dx, c.y + dy), m))
            .collect();
        draw::group_overlay(
            &p,
            style,
            gi,
            label,
            Some((c, 118.0)),
            &pts,
            selected,
            style.impact_size as f32,
        );
    }
    p.text(
        pos2(o.x + 10.0, o.y + 322.0),
        egui::Align2::LEFT_BOTTOM,
        "Left: a group. Right: the selected group. Impact 4 (left) and 3 (right) were added by hand.",
        egui::FontId::proportional(12.0),
        hex("#444444"),
    );
}

// ---------------------------------------------------------------------- prompt
/// The text / number prompt (askstring, askfloat, the scale dialog) as a modal window.
fn prompt(app: &mut App, ctx: &egui::Context) {
    let Some(mut p) = app.prompt.take() else {
        return;
    };
    let mut done = None;
    egui::Modal::new(egui::Id::unique("prompt")).show(ctx, |ui| {
        ui.set_min_width(320.0);
        heading(ui, &p.title);
        ui.label(&p.text);
        let r = ui.add(TextEdit::singleline(&mut p.value).desired_width(200.0));
        if ui.memory(|m| m.focused().is_none()) {
            r.request_focus();
        }
        if matches!(p.purpose, Purpose::Scale { .. }) {
            ui.horizontal(|ui| {
                for u in UNITS {
                    ui.radio_value(&mut p.unit, u.to_string(), u);
                }
            });
        }
        if !p.error.is_empty() {
            ui.colored_label(Color32::RED, &p.error);
        }
        ui.horizontal(|ui| {
            if ui.button("OK").clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                done = Some(true);
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                done = Some(false);
            }
        });
    });
    match done {
        Some(true) => {
            if let Err(e) = app.prompt_ok(&p) {
                p.error = e;
                app.prompt = Some(p);
            }
        }
        Some(false) => {
            if matches!(p.purpose, Purpose::Scale { .. }) {
                app.set_mode(None);
            }
        }
        None => app.prompt = Some(p),
    }
}
