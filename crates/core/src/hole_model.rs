//! Bullet-hole detector based on the small U-Net of `training/train_hole_model.py`
//! (docs/TECHNICAL.md §10.5), run with tract (pure Rust ONNX inference).

use std::path::{Path, PathBuf};

use anyhow::Context;
use image::RgbImage;
use serde_json::Value;
use tract_onnx::prelude::*;

use crate::detection::Hit;
use crate::imgproc;

/// longest side of the photo as seen by the network
pub const NORM_SIDE: f64 = 1024.0;
/// heat-map pixels are STRIDE input pixels
pub const STRIDE: usize = 2;
/// the network downsamples 5 times: input sides must be multiples of 32
pub const MULTIPLE: u32 = 32;
/// radius (normalised px) a known hole size is brought into
pub const HINT_R_RANGE: (f64, f64) = (5.0, 18.0);
/// memory / time cap when a small hole forces an upscale
pub const MAX_INPUT_SIDE: f64 = 2560.0;
pub const DEFAULT_THRESHOLD: f64 = 0.35;

/// Resize factor original -> network input.
pub fn work_scale(w: u32, h: u32, hole_radius_px: Option<f64>) -> f64 {
    let side = f64::from(w.max(h).max(1));
    let mut s = NORM_SIDE / side;
    if let Some(r) = hole_radius_px.filter(|r| *r > 0.0) {
        let r = r * s;
        let (lo, hi) = HINT_R_RANGE;
        if r < lo {
            s *= lo / r;
        } else if r > hi {
            s *= hi / r;
        }
    }
    s.min(MAX_INPUT_SIDE / side)
}

/// Local maxima of a heat map (`w` wide) above threshold, strongest first, with plateau
/// suppression and 3 x 3 weighted-centroid refinement. (x, y, score) in heat-map indices.
pub fn decode_peaks(heat: &[f32], w: usize, threshold: f64) -> Vec<(f64, f64, f64)> {
    let h = heat.len() / w.max(1);
    let at = |x: usize, y: usize| heat[y * w + x];
    let mut peaks: Vec<(usize, usize)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = at(x, y);
            if f64::from(v) <= threshold {
                continue;
            }
            let is_max = (y.saturating_sub(1)..(y + 2).min(h))
                .all(|yy| (x.saturating_sub(1)..(x + 2).min(w)).all(|xx| at(xx, yy) <= v));
            if is_max {
                peaks.push((x, y));
            }
        }
    }
    peaks.sort_by(|a, b| at(b.0, b.1).total_cmp(&at(a.0, a.1)));
    let mut out: Vec<(f64, f64, f64)> = Vec::new();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for (x, y) in peaks {
        if kept
            .iter()
            .any(|&(px, py)| px.abs_diff(x) <= 1 && py.abs_diff(y) <= 1)
        {
            continue; // plateau: two equal neighbours are both "maxima"
        }
        kept.push((x, y));
        let (mut sw, mut sx, mut sy) = (0f64, 0f64, 0f64);
        for yy in y.saturating_sub(1)..(y + 2).min(h) {
            for xx in x.saturating_sub(1)..(x + 2).min(w) {
                let v = f64::from(at(xx, yy));
                sw += v;
                sx += xx as f64 * v;
                sy += yy as f64 * v;
            }
        }
        out.push((sx / sw, sy / sw, f64::from(at(x, y))));
    }
    out
}

/// Heat-map index coordinate -> original image index coordinate (one axis).
pub fn heat_to_image(px: f64, s: f64) -> f64 {
    let x_in = STRIDE as f64 * px + (STRIDE as f64 - 1.0) / 2.0; // centre of the STRIDE input pixels
    (x_in + 0.5) / s - 0.5 // undo the half-pixel convention of the resize
}

pub fn default_model_path() -> PathBuf {
    // next to the executable (packaged app), else the repository copy
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("models/hole_net.onnx")));
    exe.filter(|p| p.is_file()).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target_analyzer/models/hole_net.onnx")
    })
}

/// The trained network, loaded once and reused for every photo.
pub struct HoleNet {
    model: InferenceModel,
    pub threshold: f64,
    /// contents of hole_net.json (training summary)
    pub meta: Value,
}

impl HoleNet {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("loading {}", path.display()))?;
        let meta = std::fs::read_to_string(path.with_extension("json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let threshold = meta
            .get("threshold")
            .and_then(Value::as_f64)
            .unwrap_or(DEFAULT_THRESHOLD);
        Ok(Self {
            model,
            threshold,
            meta,
        })
    }

    /// Heat map (probabilities, without the padding), its width, and the per-axis factors.
    pub fn heatmap(
        &self,
        img: &RgbImage,
        scale: f64,
    ) -> anyhow::Result<(Vec<f32>, usize, f64, f64)> {
        let (sw, sh) = img.dimensions();
        let r = |v: u32| ((f64::from(v) * scale).round_ties_even() as u32).max(1);
        let (w, h) = (r(sw), r(sh));
        let small = if scale < 1.0 {
            imgproc::resize_area(img, w, h)
        } else {
            imgproc::resize_linear(img, w, h)
        };
        let pad = |v: u32| v.div_ceil(MULTIPLE) * MULTIPLE;
        let (pw, ph) = (pad(w) as usize, pad(h) as usize);
        // NCHW, BGR 0-255 (the normalisation is inside the network), edges replicated
        let input = tract_ndarray::Array4::from_shape_fn((1, 3, ph, pw), |(_, c, y, x)| {
            let p = small.get_pixel((x as u32).min(w - 1), (y as u32).min(h - 1));
            f32::from(p.0[2 - c])
        });
        let plan = self
            .model
            .clone()
            .with_input_fact(0, f32::fact([1, 3, ph, pw]).into())?
            .into_optimized()?
            .into_runnable()?;
        let out = plan.run(tvec!(Tensor::from(input).into()))?;
        let logits = out
            .first()
            .context("network returned nothing")?
            .to_plain_array_view::<f32>()?;
        let (hw, hh) = (pw / STRIDE, ph / STRIDE);
        let flat: Vec<f32> = logits.iter().copied().collect();
        anyhow::ensure!(
            flat.len() == hw * hh,
            "unexpected output size {}",
            flat.len()
        );
        let (cw, ch) = ((w as usize).div_ceil(STRIDE), (h as usize).div_ceil(STRIDE));
        let heat = (0..ch)
            .flat_map(|y| (0..cw).map(move |x| (y, x)))
            .map(|(y, x)| 1.0 / (1.0 + (-flat[y * hw + x]).exp()))
            .collect();
        Ok((
            heat,
            cw,
            f64::from(w) / f64::from(sw),
            f64::from(h) / f64::from(sh),
        ))
    }

    /// Hole centres in original pixels, strongest first.
    pub fn detect(
        &self,
        img: &RgbImage,
        hole_radius_px: Option<f64>,
        threshold: Option<f64>,
    ) -> anyhow::Result<Vec<Hit>> {
        let (heat, w, sx, sy) =
            self.heatmap(img, work_scale(img.width(), img.height(), hole_radius_px))?;
        Ok(decode_peaks(&heat, w, threshold.unwrap_or(self.threshold))
            .into_iter()
            .map(|(x, y, score)| Hit {
                x: heat_to_image(x, sx),
                y: heat_to_image(y, sy),
                score,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peaks_and_coordinates() {
        let mut heat = vec![0f32; 25];
        heat[2 * 5 + 2] = 0.9;
        heat[2 * 5 + 3] = 0.9; // plateau with its neighbour
        heat[4 * 5] = 0.5;
        let p = decode_peaks(&heat, 5, 0.3);
        assert_eq!(p.len(), 2);
        assert!((p[0].0 - 2.5).abs() < 1e-6 && (p[0].1 - 2.0).abs() < 1e-6);
        assert_eq!(heat_to_image(0.0, 1.0), 0.5);
        assert_eq!(work_scale(2048, 1000, None), 0.5);
        assert_eq!(work_scale(1024, 512, Some(2.0)), 2.5);
    }

    #[test]
    fn bundled_model_runs() -> anyhow::Result<()> {
        let path = default_model_path();
        if !path.is_file() {
            return Ok(()); // packaged without the model
        }
        let net = HoleNet::load(&path)?;
        let img = RgbImage::from_fn(200, 150, |x, y| {
            let d = (f64::from(x) - 100.0).hypot(f64::from(y) - 75.0);
            image::Rgb([if d < 6.0 { 30 } else { 230 }; 3])
        });
        let (heat, w, _, _) = net.heatmap(&img, 1.0)?;
        assert_eq!((w, heat.len()), (100, 100 * 75));
        assert!(heat.iter().all(|v| (0.0..=1.0).contains(v)));
        Ok(())
    }
}
