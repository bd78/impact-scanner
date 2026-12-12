//! Target impact analyser, Rust edition: `impact-scanner [db_path]` (default `targets.db`
//! in the current folder; the Python app's database works as it is).
#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod app;
mod canvas;
mod draw;
mod tabs;
mod view;

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;
use impact_core::db::Database;

struct Gui(app::App);

impl eframe::App for Gui {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        tabs::ui(&mut self.0, ui);
    }
}

/// Windows fonts as fallbacks, for the symbols the default fonts lack (⟲ ⟳ ≈ σ ...).
fn setup_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let dir = std::env::var_os("WINDIR")
        .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from)
        .join("Fonts");
    for name in ["segoeui.ttf", "seguisym.ttf"] {
        if let Ok(bytes) = std::fs::read(dir.join(name)) {
            fonts
                .font_data
                .insert(name.into(), Arc::new(egui::FontData::from_owned(bytes)));
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts.families.entry(family).or_default().push(name.into());
            }
        }
    }
    ctx.set_fonts(fonts);
}

fn main() -> eframe::Result {
    let db_path = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("targets.db"), PathBuf::from);
    let db = match Database::open(&db_path) {
        Ok(db) => db,
        Err(e) => {
            app::error(
                "Database",
                &format!("Cannot open {}:\n{e:#}", db_path.display()),
            );
            return Ok(());
        }
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 920.0])
            .with_title("Target impact analyser"),
        ..Default::default()
    };
    eframe::run_native(
        "Target impact analyser",
        options,
        Box::new(|cc| {
            setup_fonts(&cc.egui_ctx);
            Ok(Box::new(Gui(app::App::new(db))))
        }),
    )
}
