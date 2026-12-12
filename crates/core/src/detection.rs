//! Bullet-hole detection on printed paper targets. Port of `target_analyzer/detection.py`;
//! the pipeline, constants and their rationale are documented in docs/TECHNICAL.md §4.
//! No GUI, no SQLite. The network is passed in as a plain callable (`HoleModel`).

use image::{GrayImage, Luma, RgbImage};
use serde_json::{Value, json};

use crate::imgproc::{self, odd};

/// longest image side used for detection; parameters are tuned for it
pub const WORK_SIZE: u32 = 1920;
/// minimum spread (std-dev, OpenCV 8-bit Lab) added to every background sample (§4.10)
pub const BACKING_MIN_STD: [f64; 3] = [20.0, 5.0, 5.0];
/// share of the disc pixels kept (the rest is torn edge / print)
pub const BACKING_KEEP: f64 = 0.8;
/// a sample matching more of a solid print area than this is the print
pub const BACKING_PRINT_SHARE: f64 = 0.5;
/// smallest print area (share of the image) checked for that, any shape
pub const BACKING_PRINT_MIN: f64 = 0.005;
pub const BACKING_DEFAULT_TOL: f64 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Disc {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    /// true: filled black disc; false: outer ring of a ring target
    pub solid: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Impact {
    /// pixel coordinates in the original image
    pub x: f64,
    pub y: f64,
    pub area: f64,
    /// added by the user
    pub manual: bool,
    /// id of the torn blob the point was split from (-1: isolated)
    pub blob_id: i32,
    /// index into the group list
    pub group: usize,
}

impl Impact {
    pub fn at(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            area: 0.0,
            manual: false,
            blob_id: -1,
            group: 0,
        }
    }
}

/// A set of shots measured together: one diagram of a card, or one series.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub label: String,
    /// centre and radius (px) of the printed target the group belongs to
    pub circle: Option<(f64, f64, f64)>,
}

/// One hit of the hole network, original pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub x: f64,
    pub y: f64,
    pub score: f64,
}

/// `(image, expected hole radius in original px) -> hits`.
pub type HoleModel<'a> = &'a dyn Fn(&RgbImage, Option<f64>) -> Vec<Hit>;

#[derive(Debug, Clone, Default)]
pub struct DetectionResult {
    pub disc: Option<Disc>,
    pub impacts: Vec<Impact>,
    /// contours (original coordinates), for drawing
    pub blobs: Vec<Vec<(i32, i32)>>,
    pub single_hole_area: f64,
    /// every circular black shape, largest first
    pub targets: Vec<Disc>,
    /// impacts[i].group indexes this list
    pub groups: Vec<Group>,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub paper_ratio: f64,
    pub sat_thresh: u8,
    pub open_kernel: usize,
    pub min_area: f64,
    pub shots_fired: Option<usize>,
    /// expected area (px², original image) of a single hole core
    pub hole_area_hint: Option<f64>,
    pub ink_ratio: f64,
    pub backing: Vec<BackingSample>,
    pub backing_tol: f64,
    pub backing_only: bool,
    pub use_rules: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            paper_ratio: 0.84,
            sat_thresh: 95,
            open_kernel: 11,
            min_area: 150.0,
            shots_fired: None,
            hole_area_hint: None,
            ink_ratio: 0.45,
            backing: vec![],
            backing_tol: BACKING_DEFAULT_TOL,
            backing_only: false,
            use_rules: true,
        }
    }
}

/// Colour distribution (Lab, OpenCV 8-bit scale) of a disc sampled inside a hole.
#[derive(Debug, Clone, PartialEq)]
pub struct BackingSample {
    pub mean: [f64; 3],
    /// 3 x 3, regularised
    pub cov: [[f64; 3]; 3],
    /// pixels used
    pub n: usize,
}

fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let c = |r: usize, k: usize| {
        let (r1, r2, k1, k2) = ((r + 1) % 3, (r + 2) % 3, (k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    // inverse = adjugate / det; adjugate[i][j] = cofactor[j][i]
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| c(j, i) / det)
    }))
}

impl BackingSample {
    pub fn rgb(&self) -> [u8; 3] {
        imgproc::lab_to_rgb(self.mean.map(|v| v.clamp(0.0, 255.0).trunc()))
    }

    pub fn rgb_hex(&self) -> String {
        let [r, g, b] = self.rgb();
        format!("#{r:02x}{g:02x}{b:02x}")
    }

    pub fn to_json(&self) -> Value {
        let r = |v: f64, d: i32| (v * 10f64.powi(d)).round() / 10f64.powi(d);
        json!({"mean": self.mean.map(|v| r(v, 3)), "cov": self.cov.map(|row| row.map(|v| r(v, 4))), "n": self.n})
    }

    /// None if the value is not a valid sample (wrong shape, singular covariance).
    pub fn from_json(d: &Value) -> Option<Self> {
        let nums = |v: &Value| -> Option<[f64; 3]> {
            let a = v.as_array().filter(|a| a.len() == 3)?;
            Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
        };
        let mean = nums(d.get("mean")?)?;
        let rows = d.get("cov")?.as_array().filter(|a| a.len() == 3)?;
        let cov = [nums(&rows[0])?, nums(&rows[1])?, nums(&rows[2])?];
        inv3(&cov)?;
        let n = d.get("n").and_then(Value::as_u64).unwrap_or(0) as usize;
        Some(Self { mean, cov, n })
    }
}

fn work_scale(w: u32, h: u32) -> f64 {
    (f64::from(WORK_SIZE) / f64::from(w.max(h).max(1))).min(1.0)
}

fn to_work(img: &RgbImage) -> (RgbImage, f64) {
    let (w, h) = img.dimensions();
    let s = work_scale(w, h);
    if s < 1.0 {
        // int(W * s): truncation, as in the Python version
        (
            imgproc::resize_area(img, (f64::from(w) * s) as u32, (f64::from(h) * s) as u32),
            s,
        )
    } else {
        (img.clone(), 1.0)
    }
}

/// NumPy `quantile` (linear) of a slice.
fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let pos = (v.len().saturating_sub(1)) as f64 * q;
    let lo = pos as usize;
    let hi = (lo + 1).min(v.len().saturating_sub(1));
    v.get(lo)
        .map_or(0.0, |a| a + (v[hi] - a) * (pos - lo as f64))
}

/// Colour distribution of the disc of `radius` px centred on (x, y) (original pixels),
/// processed as the detector sees it (work resolution, 5 px median), robust to the torn
/// edge and the print (trimmed mean, twice).
pub fn sample_backing(img: &RgbImage, x: f64, y: f64, radius: f64) -> Option<BackingSample> {
    let (w, h) = img.dimensions();
    let s = work_scale(w, h);
    let m = (radius + 12.0 / s).ceil();
    let x0 = (x - m).max(0.0) as u32;
    let y0 = (y - m).max(0.0) as u32;
    let x1 = ((x + m) as i64 + 1).clamp(0, i64::from(w)) as u32;
    let y1 = ((y + m) as i64 + 1).clamp(0, i64::from(h)) as u32;
    if x1 < x0 + 3 || y1 < y0 + 3 {
        return None;
    }
    let mut crop = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
    if s < 1.0 {
        let r = |v: u32| ((f64::from(v) * s).round_ties_even() as u32).max(3);
        crop = imgproc::resize_area(&crop, r(crop.width()), r(crop.height()));
    }
    let crop = imgproc::median5(&crop);
    let (cx, cy) = ((x - f64::from(x0)) * s, (y - f64::from(y0)) * s);
    let r2 = (radius * s).max(1.0).powi(2);
    let px: Vec<[f64; 3]> = crop
        .enumerate_pixels()
        .filter(|(xx, yy, _)| (f64::from(*xx) - cx).powi(2) + (f64::from(*yy) - cy).powi(2) <= r2)
        .map(|(_, _, p)| imgproc::rgb_to_lab(p.0).map(f64::from))
        .collect();
    if px.len() < 3 {
        return None;
    }
    let mut centre: [f64; 3] =
        std::array::from_fn(|c| quantile(&mut px.iter().map(|p| p[c]).collect::<Vec<_>>(), 0.5));
    let mut keep = px.clone();
    for _ in 0..2 {
        let dist = |p: &[f64; 3]| {
            ((p[0] - centre[0]).powi(2) + (p[1] - centre[1]).powi(2) + (p[2] - centre[2]).powi(2))
                .sqrt()
        };
        keep = if px.len() > 10 {
            let lim = quantile(&mut px.iter().map(dist).collect::<Vec<_>>(), BACKING_KEEP);
            px.iter().filter(|p| dist(p) <= lim).copied().collect()
        } else {
            px.clone()
        };
        let n = keep.len() as f64;
        centre = std::array::from_fn(|c| keep.iter().map(|p| p[c]).sum::<f64>() / n);
    }
    let mut cov = [[0.0; 3]; 3];
    if keep.len() > 3 {
        let n = keep.len() as f64 - 1.0;
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = keep
                    .iter()
                    .map(|p| (p[i] - centre[i]) * (p[j] - centre[j]))
                    .sum::<f64>()
                    / n;
            }
        }
    }
    for (i, s) in BACKING_MIN_STD.iter().enumerate() {
        cov[i][i] += s * s;
    }
    Some(BackingSample {
        mean: centre,
        cov,
        n: keep.len(),
    })
}

/// Pixels of a Lab image (one [L, a, b] per pixel) within `tol` std-devs of any sample.
pub fn backing_match(lab: &[[f32; 3]], samples: &[BackingSample], tol: f64) -> Vec<bool> {
    let mut out = vec![false; lab.len()];
    let lim = (tol * tol) as f32;
    for smp in samples {
        let Some(inv) = inv3(&smp.cov) else { continue };
        let inv = inv.map(|r| r.map(|v| v as f32));
        let mean = smp.mean.map(|v| v as f32);
        for (o, p) in out.iter_mut().zip(lab) {
            let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
            let mut d2 = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    d2 += d[i] * inv[i][j] * d[j];
                }
            }
            *o |= d2 < lim;
        }
    }
    out
}

fn lab_of(img: &RgbImage) -> Vec<[f32; 3]> {
    img.pixels().map(|p| imgproc::rgb_to_lab(p.0)).collect()
}

/// `backing_match` on a whole photo at work resolution (for the preview overlay).
/// Returns the mask with its (width, height).
pub fn backing_match_image(
    img: &RgbImage,
    samples: &[BackingSample],
    tol: f64,
) -> (Vec<bool>, u32, u32) {
    let (work, _) = to_work(img);
    let blur = imgproc::median5(&work);
    (
        backing_match(&lab_of(&blur), samples, tol),
        blur.width(),
        blur.height(),
    )
}

fn to_gray(mask: &[bool], w: u32, h: u32) -> GrayImage {
    GrayImage::from_raw(
        w,
        h,
        mask.iter().map(|&b| if b { 255 } else { 0 }).collect(),
    )
    .unwrap_or_default()
}

/// Remove (in place) the background-colour matches that are really print (§4.10): large
/// solid print areas of any shape mostly covered by the match are left to the other rules.
fn drop_print_matches(
    backing: &mut [bool],
    ink: &[bool],
    disc_inside: Option<&[bool]>,
    w: u32,
    h: u32,
) {
    if let Some(inside) = disc_inside {
        let (n, hit) = inside
            .iter()
            .zip(backing.iter())
            .fold((0, 0), |(n, k), (&i, &b)| {
                (n + usize::from(i), k + usize::from(i && b))
            });
        if n > 0 && hit as f64 / n as f64 > BACKING_PRINT_SHARE {
            for (b, &i) in backing.iter_mut().zip(inside) {
                *b &= !i;
            }
        }
    }
    let k = odd(0.012 * f64::from(w.max(h)));
    let thick = imgproc::open(&to_gray(ink, w, h), k);
    let labels = imageproc::region_labelling::connected_components(
        &thick,
        imageproc::region_labelling::Connectivity::Eight,
        Luma([0u8]),
    );
    let n_labels = labels.pixels().map(|p| p.0[0]).max().unwrap_or(0) as usize;
    let (mut area, mut hit) = (vec![0usize; n_labels + 1], vec![0usize; n_labels + 1]);
    for (i, p) in labels.pixels().enumerate() {
        let l = p.0[0] as usize;
        area[l] += 1;
        hit[l] += usize::from(backing[i]);
    }
    let min_area = BACKING_PRINT_MIN * f64::from(w) * f64::from(h);
    let print: Vec<bool> = (0..=n_labels)
        .map(|l| {
            l > 0
                && area[l] as f64 >= min_area
                && hit[l] as f64 / area[l] as f64 > BACKING_PRINT_SHARE
        })
        .collect();
    if !print.iter().any(|&p| p) {
        return;
    }
    // the opening shaved the outline of the areas: widen them by the same kernel
    let areas: Vec<bool> = labels.pixels().map(|p| print[p.0[0] as usize]).collect();
    let wide = imgproc::dilate(&to_gray(&areas, w, h), k);
    for (b, p) in backing.iter_mut().zip(wide.pixels()) {
        if p.0[0] > 0 {
            *b = false;
        }
    }
}

/// Pixels far darker than the paper (printed black), as in `ink_mask`.
fn ink_mask(gray: &GrayImage, ink_ratio: f64) -> GrayImage {
    let blur = imgproc::median5_gray(gray);
    let paper = imgproc::percentile_u8(blur.as_raw(), 95.0);
    let t = (ink_ratio * paper) as u8; // int(): truncation; THRESH_BINARY_INV keeps <= t
    GrayImage::from_fn(gray.width(), gray.height(), |x, y| {
        Luma([if blur.get_pixel(x, y).0[0] > t {
            0
        } else {
            255
        }])
    })
}

/// Every closed ink blob that is roughly a circle of radius >= min_r, largest first.
fn circular_ink_shapes(gray: &GrayImage, ink_ratio: f64, min_r: f64) -> Vec<Disc> {
    let (w, h) = gray.dimensions();
    let ink = ink_mask(gray, ink_ratio);
    let f = f64::from(w.max(h)) / 1920.0;
    let closed = imgproc::close(&ink, odd(15.0 * f));
    let mut out = Vec::new();
    for c in imgproc::external_contours(&closed) {
        let ((x, y), r) = imgproc::min_enclosing_circle(&c);
        if r < min_r || imgproc::contour_area(&c) / (std::f64::consts::PI * r * r) < 0.7 {
            continue;
        }
        let (cx, cy, rr) = (x as i32, y as i32, (r * 0.95) as i32);
        let (mut n, mut on) = (0usize, 0usize);
        for yy in (cy - rr).max(0)..=(cy + rr).min(h as i32 - 1) {
            for xx in (cx - rr).max(0)..=(cx + rr).min(w as i32 - 1) {
                if (xx - cx).pow(2) + (yy - cy).pow(2) <= rr * rr {
                    n += 1;
                    on += usize::from(closed.get_pixel(xx as u32, yy as u32).0[0] > 0);
                }
            }
        }
        out.push(Disc {
            cx: x,
            cy: y,
            r,
            solid: on as f64 / n.max(1) as f64 >= 0.75,
        });
    }
    out.sort_by(|a, b| b.r.total_cmp(&a.r));
    out
}

fn median(v: &[f64]) -> f64 {
    quantile(&mut v.to_vec(), 0.5)
}

/// Largest circular black shape: a solid disc, or the outer band of a ring target.
pub fn find_disc(gray: &GrayImage, ink_ratio: f64) -> Option<Disc> {
    let side = f64::from(gray.width().max(gray.height()));
    circular_ink_shapes(gray, ink_ratio, 0.05 * side)
        .into_iter()
        .next()
}

/// All target diagrams in the photo (circular black shapes), largest first; drops shapes
/// under 60 % of the median radius and shapes centred inside a larger kept one.
pub fn find_targets(gray: &GrayImage, ink_ratio: f64) -> Vec<Disc> {
    let side = f64::from(gray.width().max(gray.height()));
    filter_targets(circular_ink_shapes(gray, ink_ratio, 0.03 * side))
}

fn filter_targets(shapes: Vec<Disc>) -> Vec<Disc> {
    if shapes.is_empty() {
        return vec![];
    }
    let median_r = median(&shapes.iter().map(|d| d.r).collect::<Vec<_>>());
    let mut kept: Vec<Disc> = Vec::new();
    for d in shapes {
        if d.r < 0.6 * median_r || kept.iter().any(|k| (d.cx - k.cx).hypot(d.cy - k.cy) < k.r) {
            continue;
        }
        kept.push(d);
    }
    kept
}

/// Rows are bands of 1.2 x the median radius, then left to right.
fn reading_order(targets: &[Disc]) -> Vec<Disc> {
    let band = 1.2 * median(&targets.iter().map(|d| d.r).collect::<Vec<_>>());
    let mut v = targets.to_vec();
    v.sort_by(|a, b| {
        (a.cy / band)
            .round_ties_even()
            .total_cmp(&(b.cy / band).round_ties_even())
            .then(a.cx.total_cmp(&b.cx))
    });
    v
}

/// Give every impact the index of the nearest target; return one group per target
/// (G1, G2, ... in reading order), or a single G1 with fewer than two targets.
pub fn assign_groups(impacts: &mut [Impact], targets: &[Disc]) -> Vec<Group> {
    if targets.len() < 2 {
        for imp in impacts.iter_mut() {
            imp.group = 0;
        }
        return vec![Group {
            label: "G1".into(),
            circle: targets.first().map(|t| (t.cx, t.cy, t.r)),
        }];
    }
    let ordered = reading_order(targets);
    for imp in impacts.iter_mut() {
        let d = |t: &Disc| (t.cx - imp.x).powi(2) + (t.cy - imp.y).powi(2);
        imp.group = (0..ordered.len())
            .min_by(|&a, &b| d(&ordered[a]).total_cmp(&d(&ordered[b])))
            .unwrap_or(0);
    }
    ordered
        .iter()
        .enumerate()
        .map(|(i, d)| Group {
            label: format!("G{}", i + 1),
            circle: Some((d.cx, d.cy, d.r)),
        })
        .collect()
}

/// Split a torn region into n centres with k-means on its filled pixel coordinates.
fn split_blob(contour: &[(i32, i32)], n: usize) -> Vec<(f64, f64)> {
    let pts: Vec<(f32, f32)> = imgproc::fill_contour(contour)
        .into_iter()
        .map(|(x, y)| (x as f32, y as f32))
        .collect();
    let n = n.min(pts.len()).max(1);
    if n == 1 {
        let (x, y, w, h) = imgproc::bounding_rect(contour);
        return vec![imgproc::contour_centroid(contour).unwrap_or((
            f64::from(x) + f64::from(w) / 2.0,
            f64::from(y) + f64::from(h) / 2.0,
        ))];
    }
    imgproc::kmeans(&pts, n)
        .into_iter()
        .map(|(x, y)| (f64::from(x), f64::from(y)))
        .collect()
}

/// Detect bullet holes in a target photo (see `detect_impacts` in detection.py for the
/// meaning of every parameter).
pub fn detect_impacts(
    original: &RgbImage,
    p: &Params,
    hole_model: Option<HoleModel>,
) -> DetectionResult {
    let (ow, oh) = original.dimensions();
    let (work, scale) = to_work(original);
    let (w, h) = work.dimensions();
    let f = f64::from(w.max(h)) / 1920.0;
    let blur = imgproc::median5(&work);
    let gray = imgproc::gray(&blur);
    let g = gray.as_raw();
    let paper_global = imgproc::percentile_u8(g, 95.0);
    let n = g.len();
    let (mut sat, mut ink) = (vec![0u8; n], vec![false; n]);
    for (i, px) in blur.pixels().enumerate() {
        let [r, gg, b] = px.0;
        let (hue, s) = imgproc::hue_sat(r, gg, b);
        let chroma = r.max(gg).max(b) - r.min(gg).min(b);
        sat[i] = s;
        // dark wood in shadow is as dark as print but strongly orange: not ink (§4.2)
        let dark_wood = s > p.sat_thresh && chroma > 40 && (hue <= 30 || hue >= 170);
        ink[i] = f64::from(g[i]) < p.ink_ratio * paper_global && !dark_wood;
    }
    let shapes = circular_ink_shapes(&gray, p.ink_ratio, 0.03 * f64::from(w.max(h)));
    let disc = shapes
        .first()
        .copied()
        .filter(|d| d.r >= 0.05 * f64::from(w.max(h)));
    let targets = filter_targets(shapes);

    // local paper level: a grey-level closing fills dark objects smaller than the kernel
    // but follows large-scale illumination steps (hard shadows)
    let local = imgproc::gaussian5(&imgproc::close(&gray, odd(101.0 * f)));
    let mut cand = vec![false; n];
    let mut coloured = vec![false; n];
    for i in 0..n {
        let gv = f64::from(g[i]);
        let rel = gv / f64::from(local[i].max(1.0));
        let midtone = rel < p.paper_ratio && !ink[i];
        coloured[i] = sat[i] > p.sat_thresh && gv < 0.9 * paper_global && !ink[i];
        cand[i] = midtone || coloured[i];
    }
    let mut inside = None;
    if let Some(d) = disc.filter(|d| d.solid) {
        let m = imgproc::disc_mask(w, h, d.cx as i32, d.cy as i32, (d.r * 0.96) as i32);
        for i in 0..n {
            if m[i] {
                // lit black print turns grey: inside the disc, holes are bright torn paper
                cand[i] = f64::from(g[i]) > 0.65 * paper_global || coloured[i];
            }
        }
        inside = Some(m);
    }
    if !p.backing.is_empty() {
        let mut bpx = backing_match(&lab_of(&blur), &p.backing, p.backing_tol);
        drop_print_matches(&mut bpx, &ink, inside.as_deref(), w, h);
        for (c, b) in cand.iter_mut().zip(&bpx) {
            *c = if p.backing_only { *b } else { *c || *b };
        }
    }
    let mask = imgproc::close(&to_gray(&cand, w, h), 5);
    let opened = imgproc::open(&mask, odd(p.open_kernel as f64));
    let max_area = 0.15 * f64::from(h) * f64::from(w);
    let keep = |c: &Vec<(i32, i32)>| {
        let area = imgproc::contour_area(c);
        if !(p.min_area <= area && area <= max_area) {
            return false;
        }
        let (x, y, bw, bh) = imgproc::bounding_rect(c);
        if x <= 1 || y <= 1 || x + bw >= w as i32 - 1 || y + bh >= h as i32 - 1 {
            return false; // touches the image border: paper edge, table
        }
        let hull = imgproc::contour_area(&imgproc::convex_hull(c));
        hull <= 0.0 || area / hull >= 0.2 // thin arcs along shadow edges are not holes
    };
    let blobs: Vec<Vec<(i32, i32)>> = if p.use_rules {
        imgproc::external_contours(&opened)
            .into_iter()
            .filter(keep)
            .collect()
    } else {
        vec![]
    };

    let unscale = |d: Disc| Disc {
        cx: d.cx / scale,
        cy: d.cy / scale,
        r: d.r / scale,
        solid: d.solid,
    };
    let disc = disc.map(unscale);
    let targets: Vec<Disc> = targets.into_iter().map(unscale).collect();
    let (mut impacts, mut single) = rule_impacts(&blobs, scale, p.hole_area_hint, p.shots_fired);
    let blobs = blobs
        .into_iter()
        .map(|c| {
            c.into_iter()
                .map(|(x, y)| ((f64::from(x) / scale) as i32, (f64::from(y) / scale) as i32))
                .collect()
        })
        .collect();
    if let Some(model) = hole_model {
        let r_hint = p
            .hole_area_hint
            .filter(|a| *a > 0.0)
            .map(|a| (a / std::f64::consts::PI).sqrt());
        let mut hits = model(original, r_hint);
        if let Some(shots) = p
            .shots_fired
            .filter(|s| *s > 0 && !p.use_rules && hits.len() > *s)
        {
            // torn regions often give several peaks: keep the strongest, as many as shots
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.truncate(shots);
        }
        let r_same = if single > 0.0 {
            (single / std::f64::consts::PI).sqrt()
        } else {
            r_hint.unwrap_or(f64::from(ow.max(oh)) / 150.0)
        };
        let area = std::f64::consts::PI * r_same * r_same;
        let net: Vec<Impact> = hits
            .iter()
            .map(|hit| Impact {
                area,
                ..Impact::at(hit.x, hit.y)
            })
            .collect();
        impacts.retain(|i| net.iter().all(|n| (i.x - n.x).hypot(i.y - n.y) > r_same));
        impacts.splice(0..0, net);
        if single <= 0.0
            && let Some(a) = p.hole_area_hint.filter(|a| *a > 0.0)
        {
            single = a;
        }
    }
    let groups = assign_groups(&mut impacts, &targets);
    DetectionResult {
        disc,
        impacts,
        blobs,
        single_hole_area: single,
        targets,
        groups,
    }
}

/// Impacts from the hole blobs (work resolution): torn blobs are split into the estimated
/// shot count. Returns the impacts and the single-hole area, both in original pixels.
fn rule_impacts(
    blobs: &[Vec<(i32, i32)>],
    scale: f64,
    hole_area_hint: Option<f64>,
    shots_fired: Option<usize>,
) -> (Vec<Impact>, f64) {
    if blobs.is_empty() {
        return (vec![], 0.0);
    }
    let areas: Vec<f64> = blobs.iter().map(|c| imgproc::contour_area(c)).collect();
    let single = match hole_area_hint.filter(|a| *a > 0.0) {
        Some(a) => a * scale * scale,
        None => {
            // the smaller half of the blobs are (almost) all single holes
            let mut sorted = areas.clone();
            sorted.sort_by(f64::total_cmp);
            median(&sorted[..(sorted.len() / 2).max(1)])
        }
    };
    let multi: Vec<bool> = areas.iter().map(|&a| a > 1.8 * single).collect();
    let mut counts = vec![1usize; blobs.len()];
    let n_single = multi.iter().filter(|m| !**m).count();
    let idx: Vec<usize> = (0..blobs.len()).filter(|&i| multi[i]).collect();
    if !idx.is_empty() {
        match shots_fired.filter(|&s| s > n_single) {
            Some(shots) => {
                let remaining = shots - n_single;
                let total: f64 = idx.iter().map(|&i| areas[i]).sum();
                let share: Vec<f64> = idx
                    .iter()
                    .map(|&i| areas[i] / total * remaining as f64)
                    .collect();
                let mut est: Vec<usize> =
                    share.iter().map(|s| (s.floor() as usize).max(1)).collect();
                let leftover = remaining.saturating_sub(est.iter().sum());
                let mut order: Vec<usize> = (0..idx.len()).collect();
                order.sort_by(|&a, &b| {
                    (share[b] - share[b].floor()).total_cmp(&(share[a] - share[a].floor()))
                });
                for &k in order.iter().take(leftover) {
                    est[k] += 1;
                }
                for (k, &i) in idx.iter().enumerate() {
                    counts[i] = est[k];
                }
            }
            None => {
                // torn regions grow much faster than linearly with the shots: sqrt(area ratio)
                for &i in &idx {
                    counts[i] =
                        ((areas[i] / single).sqrt().round_ties_even() as usize).clamp(2, 25);
                }
            }
        }
    }
    let mut impacts = Vec::new();
    for (bid, (c, (&a, &n))) in blobs.iter().zip(areas.iter().zip(&counts)).enumerate() {
        for (x, y) in split_blob(c, n) {
            impacts.push(Impact {
                area: a / n as f64 / (scale * scale),
                blob_id: if n > 1 { bid as i32 } else { -1 },
                ..Impact::at(x / scale, y / scale)
            });
        }
    }
    (impacts, single / (scale * scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// White paper with a black solid disc, two bright holes in it and one grey hole outside.
    fn synthetic() -> RgbImage {
        RgbImage::from_fn(800, 800, |x, y| {
            let d = |cx: f64, cy: f64| (f64::from(x) - cx).hypot(f64::from(y) - cy);
            let v = if d(300.0, 300.0) < 12.0 || d(360.0, 330.0) < 12.0 {
                220
            } else if d(320.0, 320.0) < 200.0 {
                20
            } else if d(650.0, 680.0) < 12.0 {
                140
            } else {
                230
            };
            image::Rgb([v, v, v])
        })
    }

    #[test]
    fn finds_disc_and_holes() {
        let res = detect_impacts(&synthetic(), &Params::default(), None);
        let disc = res.disc.unwrap_or(Disc {
            cx: 0.0,
            cy: 0.0,
            r: 0.0,
            solid: false,
        });
        assert!(disc.solid && (disc.r - 200.0).abs() < 4.0, "{disc:?}");
        let mut pts: Vec<(i64, i64)> = res
            .impacts
            .iter()
            .map(|i| (i.x.round() as i64, i.y.round() as i64))
            .collect();
        pts.sort_unstable();
        assert_eq!(pts.len(), 3, "{pts:?}");
        for ((x, y), (ex, ey)) in pts.iter().zip([(300, 300), (360, 330), (650, 680)]) {
            assert!((x - ex).abs() <= 2 && (y - ey).abs() <= 2, "{pts:?}");
        }
        assert_eq!(res.groups.len(), 1);
    }

    #[test]
    fn shots_fired_splits_a_torn_blob() {
        // one elongated torn region of two overlapping holes on grey-backed paper
        let img = RgbImage::from_fn(600, 600, |x, y| {
            let d = |cx: f64, cy: f64| (f64::from(x) - cx).hypot(f64::from(y) - cy);
            let v = if d(280.0, 300.0) < 14.0 || d(310.0, 300.0) < 14.0 || d(100.0, 100.0) < 12.0 {
                140
            } else {
                230
            };
            image::Rgb([v, v, v])
        });
        let p = Params {
            shots_fired: Some(3),
            ..Params::default()
        };
        let res = detect_impacts(&img, &p, None);
        assert_eq!(res.impacts.len(), 3, "{:?}", res.impacts);
        assert_eq!(res.impacts.iter().filter(|i| i.blob_id >= 0).count(), 2);
    }

    #[test]
    fn network_hits_replace_nearby_rule_impacts() {
        let model = |_: &RgbImage, _: Option<f64>| {
            vec![
                Hit {
                    x: 651.0,
                    y: 679.0,
                    score: 0.9,
                },
                Hit {
                    x: 50.0,
                    y: 50.0,
                    score: 0.5,
                },
            ]
        };
        let res = detect_impacts(&synthetic(), &Params::default(), Some(&model));
        assert_eq!(res.impacts.len(), 4);
        assert_eq!((res.impacts[0].x, res.impacts[0].y), (651.0, 679.0));
    }

    #[test]
    fn groups_follow_targets_in_reading_order() {
        let t = |cx, cy| Disc {
            cx,
            cy,
            r: 50.0,
            solid: false,
        };
        let mut imps = vec![Impact::at(410.0, 10.0), Impact::at(5.0, 300.0)];
        let groups = assign_groups(&mut imps, &[t(400.0, 0.0), t(0.0, 300.0), t(0.0, 0.0)]);
        let labels: Vec<_> = groups
            .iter()
            .map(|g| (g.label.as_str(), g.circle.map(|c| c.0)))
            .collect();
        assert_eq!(
            labels,
            [("G1", Some(0.0)), ("G2", Some(400.0)), ("G3", Some(0.0))]
        );
        assert_eq!((imps[0].group, imps[1].group), (1, 2));
    }

    #[test]
    fn backing_sample_round_trip_and_match() {
        let img = RgbImage::from_fn(200, 200, |x, _| {
            if x < 100 {
                image::Rgb([150, 90, 40])
            } else {
                image::Rgb([230; 3])
            }
        });
        let s = sample_backing(&img, 50.0, 100.0, 10.0);
        let Some(s) = s else { panic!("no sample") };
        assert_eq!(
            BackingSample::from_json(&s.to_json()).map(|b| b.n),
            Some(s.n)
        );
        let (m, w, _) = backing_match_image(&img, std::slice::from_ref(&s), 3.0);
        assert!(m[100 * w as usize + 20] && !m[100 * w as usize + 180]);
        assert!(
            BackingSample::from_json(
                &json!({"mean": [1, 2, 3], "cov": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]})
            )
            .is_none()
        );
        let hex = s.rgb_hex();
        assert!(hex.starts_with('#') && hex.len() == 7);
    }
}
