//! Rust counterpart of `tests/check_samples.py`: run detection on `samples/`, score it
//! against `training/labels/`, write annotated images.
//!
//! Usage: cargo run -p impact-core --release --bin check_samples -- [out_dir] [--net]
//! (default out_dir: tests/out/rust). Blobs blue, impacts red, target circles green,
//! network hits magenta in `<name>_net.jpg`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_hollow_circle_mut, draw_line_segment_mut};
use impact_core::detection::{Params, detect_impacts};
use impact_core::hole_model::{HoleNet, default_model_path};
use impact_core::images::{EXTENSIONS, load_image};
use impact_core::labels::{LABELS_DIR, label_path, load_label, match_points, prf};
use impact_core::stats::group_stats;

fn circle(img: &mut RgbImage, x: f64, y: f64, r: i32, thick: i32, c: Rgb<u8>) {
    for t in 0..thick {
        draw_hollow_circle_mut(img, (x as i32, y as i32), r + t, c);
    }
}

fn main() -> anyhow::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let use_net = args.iter().any(|a| a == "--net");
    let out = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .map_or_else(|| root.join("tests/out/rust"), PathBuf::from);
    std::fs::create_dir_all(&out)?;
    let net = if use_net {
        Some(HoleNet::load(&default_model_path())?)
    } else {
        None
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("samples"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|e| EXTENSIONS.contains(&e.to_string_lossy().to_lowercase().as_str()))
        })
        .collect();
    files.sort();
    let (mut rules, mut nets) = ([0usize; 3], [0usize; 3]);
    for p in files {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Some(img) = load_image(&p) else {
            println!("{name}: cannot read");
            continue;
        };
        let t0 = Instant::now();
        let res = detect_impacts(&img, &Params::default(), None);
        let ms = t0.elapsed().as_millis();
        let px_per_mm = res.disc.map_or(1.0, |d| 2.0 * d.r / 200.0); // 200 mm black disc
        let pts: Vec<(f64, f64)> = res.impacts.iter().map(|i| (i.x, i.y)).collect();
        let counts: Vec<usize> = (0..res.groups.len())
            .map(|g| res.impacts.iter().filter(|i| i.group == g).count())
            .collect();
        let size = group_stats(&pts, px_per_mm).map_or_else(
            || "no impact".to_string(),
            |s| {
                format!(
                    "W={:.1}cm H={:.1}cm D={:.1}cm",
                    s.width_mm / 10.0,
                    s.height_mm / 10.0,
                    s.diameter_mm / 10.0
                )
            },
        );
        let mut line = format!(
            "{name}: disc={} targets={} groups={} blobs={} impacts={} single_hole_area={:.0}px2 | {size} | shots/group={counts:?} | {ms} ms",
            if res.disc.is_some() { "yes" } else { "no" },
            res.targets.len(),
            res.groups.len(),
            res.blobs.len(),
            res.impacts.len(),
            res.single_hole_area,
        );
        let lp = label_path(&root, &name);
        let label = lp
            .is_file()
            .then(|| load_label(&lp).ok())
            .flatten()
            .filter(|l| l.get("exclude").is_none());
        let hits = match &net {
            Some(n) => n.detect(&img, None, None)?,
            None => vec![],
        };
        if let Some(label) = &label {
            let m = match_points(&pts, label);
            line += &format!(" | rules TP {} FP {} FN {}", m.tp, m.fp, m.fn_);
            rules = [rules[0] + m.tp, rules[1] + m.fp, rules[2] + m.fn_];
            if net.is_some() {
                let m = match_points(&hits.iter().map(|h| (h.x, h.y)).collect::<Vec<_>>(), label);
                line += &format!(" | net TP {} FP {} FN {}", m.tp, m.fp, m.fn_);
                nets = [nets[0] + m.tp, nets[1] + m.fp, nets[2] + m.fn_];
            }
        }
        println!("{line}");
        let stem = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut vis = img.clone();
        for g in &res.groups {
            if let Some((cx, cy, r)) = g.circle {
                circle(&mut vis, cx, cy, r as i32, 2, Rgb([0, 255, 0]));
            }
        }
        for b in &res.blobs {
            for (i, a) in b.iter().enumerate() {
                let c = b[(i + 1) % b.len()];
                draw_line_segment_mut(
                    &mut vis,
                    (a.0 as f32, a.1 as f32),
                    (c.0 as f32, c.1 as f32),
                    Rgb([0, 0, 255]),
                );
            }
        }
        for i in &res.impacts {
            circle(&mut vis, i.x, i.y, 14, 3, Rgb([255, 0, 0]));
        }
        vis.save(out.join(format!("{stem}_detected.jpg")))?;
        if net.is_some() {
            let mut vis = img.clone();
            let rad = 6.max(img.width().max(img.height()) as i32 / 120);
            for h in &hits {
                circle(&mut vis, h.x, h.y, rad, 2, Rgb([255, 0, 255]));
            }
            vis.save(out.join(format!("{stem}_net.jpg")))?;
        }
    }
    for (key, [tp, fp, fn_]) in [("rules", rules), ("net", nets)] {
        if tp + fp + fn_ > 0 {
            let (p, r, f) = prf(tp, fp, fn_);
            println!(
                "total vs {LABELS_DIR} ({key}): TP {tp} FP {fp} FN {fn_} precision {p:.2} recall {r:.2} F1 {f:.2}"
            );
        }
    }
    println!("annotated images written to {}", out.display());
    Ok(())
}
