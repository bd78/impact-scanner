//! Pure-Rust stand-ins for the OpenCV calls the Python version uses. Each follows the
//! OpenCV convention it replaces (noted per function) so the tuned constants still hold.

use image::{GrayImage, Luma, RgbImage};

/// `cv2.resize(..., INTER_AREA)` for downscaling: every output pixel is the average of
/// the source area it covers (fractional pixel weights at the edges). Separable.
pub fn resize_area(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    let (w, h) = (w.max(1), h.max(1));
    let weights = |src: u32, dst: u32| -> Vec<Vec<(usize, f32)>> {
        let s = f64::from(src) / f64::from(dst);
        (0..dst)
            .map(|i| {
                let (a, b) = (f64::from(i) * s, (f64::from(i + 1) * s).min(f64::from(src)));
                let mut v = Vec::new();
                let mut k = a.floor();
                while k < b {
                    let cover = (k + 1.0).min(b) - k.max(a);
                    if cover > 1e-9 {
                        v.push((k as usize, (cover / (b - a)) as f32));
                    }
                    k += 1.0;
                }
                v
            })
            .collect()
    };
    let (wx, wy) = (weights(sw, w), weights(sh, h));
    let src = img.as_raw();
    // horizontal pass into f32 rows
    let mut tmp = vec![0f32; (w * sh * 3) as usize];
    for y in 0..sh as usize {
        let row = &src[y * sw as usize * 3..];
        for (x, ws) in wx.iter().enumerate() {
            for c in 0..3 {
                tmp[(y * w as usize + x) * 3 + c] =
                    ws.iter().map(|&(k, f)| f * f32::from(row[k * 3 + c])).sum();
            }
        }
    }
    let mut out = RgbImage::new(w, h);
    let dst: &mut [u8] = &mut out;
    for (y, ws) in wy.iter().enumerate() {
        for x in 0..w as usize {
            for c in 0..3 {
                let v: f32 = ws
                    .iter()
                    .map(|&(k, f)| f * tmp[(k * w as usize + x) * 3 + c])
                    .sum();
                dst[(y * w as usize + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// `cv2.resize(..., INTER_LINEAR)` (half-pixel centres, edge clamped), used for upscaling.
pub fn resize_linear(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (sw, sh) = img.dimensions();
    let (w, h) = (w.max(1), h.max(1));
    let map = |src: u32, dst: u32| -> Vec<(usize, usize, f32)> {
        let s = f64::from(src) / f64::from(dst);
        (0..dst)
            .map(|i| {
                let f = ((f64::from(i) + 0.5) * s - 0.5).max(0.0);
                let i0 = (f.floor() as usize).min(src as usize - 1);
                let i1 = (i0 + 1).min(src as usize - 1);
                (i0, i1, (f - i0 as f64) as f32)
            })
            .collect()
    };
    let (mx, my) = (map(sw, w), map(sh, h));
    RgbImage::from_fn(w, h, |x, y| {
        let (x0, x1, fx) = mx[x as usize];
        let (y0, y1, fy) = my[y as usize];
        let p = |xx: usize, yy: usize| img.get_pixel(xx as u32, yy as u32).0;
        let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
        image::Rgb(std::array::from_fn(|k| {
            let top = f32::from(a[k]) * (1.0 - fx) + f32::from(b[k]) * fx;
            let bot = f32::from(c[k]) * (1.0 - fx) + f32::from(d[k]) * fx;
            (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8
        }))
    })
}

/// `cv2.medianBlur(img, 5)` (edge replicated), per channel.
pub fn median5(img: &RgbImage) -> RgbImage {
    imageproc::filter::median_filter(img, 2, 2)
}

pub fn median5_gray(img: &GrayImage) -> GrayImage {
    imageproc::filter::median_filter(img, 2, 2)
}

/// `COLOR_RGB2GRAY` with OpenCV's fixed-point weights.
pub fn gray(img: &RgbImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| {
        let [r, g, b] = img.get_pixel(x, y).0;
        Luma([
            ((u32::from(r) * 4899 + u32::from(g) * 9617 + u32::from(b) * 1868 + 8192) >> 14) as u8,
        ])
    })
}

/// OpenCV 8-bit HSV: (hue 0-180, saturation 0-255).
pub fn hue_sat(r: u8, g: u8, b: u8) -> (u8, u8) {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let v = r.max(g).max(b);
    let diff = v - r.min(g).min(b);
    let s = if v == 0 { 0 } else { (255 * diff + v / 2) / v };
    if diff == 0 {
        return (0, s as u8);
    }
    let d = diff as f32;
    let mut h = if v == r {
        60.0 * (g - b) as f32 / d
    } else if v == g {
        120.0 + 60.0 * (b - r) as f32 / d
    } else {
        240.0 + 60.0 * (r - g) as f32 / d
    };
    if h < 0.0 {
        h += 360.0;
    }
    (((h / 2.0).round() as i32 % 180) as u8, s as u8)
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f64) -> f64 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

const D65: [f64; 3] = [0.950456, 1.0, 1.088754];

/// OpenCV 8-bit Lab (`COLOR_RGB2Lab`): L 0-255, a and b offset by 128, as f32.
pub fn rgb_to_lab([r, g, b]: [u8; 3]) -> [f32; 3] {
    let [r, g, b] = [r, g, b].map(|c| srgb_to_linear(f64::from(c) / 255.0));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / D65[0];
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / D65[2];
    let f = |t: f64| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let l = if y > 0.008856 {
        116.0 * y.cbrt() - 16.0
    } else {
        903.3 * y
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [
        (l * 255.0 / 100.0).round() as f32,
        (500.0 * (fx - fy) + 128.0).round().clamp(0.0, 255.0) as f32,
        (200.0 * (fy - fz) + 128.0).round().clamp(0.0, 255.0) as f32,
    ]
}

/// Inverse of `rgb_to_lab` (for the swatch colour of a sample).
pub fn lab_to_rgb([l, a, b]: [f64; 3]) -> [u8; 3] {
    let l = l * 100.0 / 255.0;
    let fy = (l + 16.0) / 116.0;
    let (fx, fz) = (fy + (a - 128.0) / 500.0, fy - (b - 128.0) / 200.0);
    let inv = |t: f64| {
        if t > 0.206893 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let (x, y, z) = (inv(fx) * D65[0], inv(fy), inv(fz) * D65[2]);
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bb = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [r, g, bb].map(|c| (linear_to_srgb(c.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

/// Half-widths of the rows of `cv2.getStructuringElement(MORPH_ELLIPSE, (k, k))`.
fn ellipse_rows(k: usize) -> Vec<usize> {
    let r = (k / 2) as f64;
    (0..k)
        .map(|i| {
            let dy = i as f64 - r;
            if r == 0.0 {
                0
            } else {
                (r * ((r * r - dy * dy) / (r * r)).max(0.0).sqrt()).round() as usize
            }
        })
        .collect()
}

/// Running max/min over a window of `2*hw+1` along each row (pixels outside are ignored).
fn row_extreme(src: &[u8], w: usize, h: usize, hw: usize, max: bool) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    let pick = |a: u8, b: u8| if max { a.max(b) } else { a.min(b) };
    let span = 2 * hw + 1;
    let (mut fwd, mut bwd) = (vec![0u8; w], vec![0u8; w]);
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        // van Herk / Gil-Werman: block prefix and suffix extremes, O(w) per row
        for x in 0..w {
            fwd[x] = if x % span == 0 {
                row[x]
            } else {
                pick(fwd[x - 1], row[x])
            };
        }
        for x in (0..w).rev() {
            bwd[x] = if x % span == span - 1 || x == w - 1 {
                row[x]
            } else {
                pick(bwd[x + 1], row[x])
            };
        }
        for x in 0..w {
            let (a, b) = (x.saturating_sub(hw), (x + hw).min(w - 1));
            out[y * w + x] = if a / span == b / span {
                // window inside one block: fall back to a direct scan (short at the edges)
                row[a..=b].iter().copied().fold(row[a], pick)
            } else {
                pick(bwd[a], fwd[b])
            };
        }
    }
    out
}

/// Grey-level dilation (max) or erosion (min) with an OpenCV elliptical k x k kernel.
/// Cost O(pixels x k): fine for the 101 px closing of a 1920 px photo.
fn morph(img: &GrayImage, k: usize, max: bool) -> GrayImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rows = ellipse_rows(k);
    let r = k / 2;
    let mut out = vec![if max { 0u8 } else { 255u8 }; w * h];
    let mut cache: Vec<Option<Vec<u8>>> = vec![None; r + 1];
    for (i, &hw) in rows.iter().enumerate() {
        let ext = cache[hw].get_or_insert_with(|| row_extreme(img.as_raw(), w, h, hw, max));
        let dy = i as isize - r as isize;
        for y in 0..h {
            let sy = y as isize + dy;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let (dst, src) = (
                &mut out[y * w..(y + 1) * w],
                &ext[sy as usize * w..(sy as usize + 1) * w],
            );
            for (d, s) in dst.iter_mut().zip(src) {
                *d = if max { (*d).max(*s) } else { (*d).min(*s) };
            }
        }
    }
    GrayImage::from_raw(w as u32, h as u32, out).unwrap_or_default()
}

pub fn dilate(img: &GrayImage, k: usize) -> GrayImage {
    morph(img, k, true)
}

pub fn erode(img: &GrayImage, k: usize) -> GrayImage {
    morph(img, k, false)
}

/// `MORPH_CLOSE`: dilate then erode.
pub fn close(img: &GrayImage, k: usize) -> GrayImage {
    erode(&dilate(img, k), k)
}

/// `MORPH_OPEN`: erode then dilate.
pub fn open(img: &GrayImage, k: usize) -> GrayImage {
    dilate(&erode(img, k), k)
}

/// `cv2.GaussianBlur(img, (5, 5), 0)`: kernel [1 4 6 4 1] / 16, border reflect-101.
pub fn gaussian5(img: &GrayImage) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let reflect = |i: isize, n: usize| -> usize {
        let n = n as isize;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * (n - 1) - i };
        }
        i as usize
    };
    let src = img.as_raw();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            tmp[y * w + x] = (0..5)
                .map(|k| K[k] * f32::from(src[y * w + reflect(x as isize + k as isize - 2, w)]))
                .sum();
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (0..5)
                .map(|k| K[k] * tmp[reflect(y as isize + k as isize - 2, h) * w + x])
                .sum();
        }
    }
    out
}

/// Outer contours (`RETR_EXTERNAL`) of the non-zero regions, as pixel boundary points.
pub fn external_contours(mask: &GrayImage) -> Vec<Vec<(i32, i32)>> {
    // OpenCV frames the image with zeros; imageproc never starts an outer border in
    // column 0, which also corrupts the parent links. Pad by one pixel and shift back.
    let mut padded = GrayImage::new(mask.width() + 2, mask.height() + 2);
    image::imageops::replace(&mut padded, mask, 1, 1);
    imageproc::contours::find_contours::<i32>(&padded)
        .into_iter()
        .filter(|c| c.border_type == imageproc::contours::BorderType::Outer && c.parent.is_none())
        .map(|c| c.points.into_iter().map(|p| (p.x - 1, p.y - 1)).collect())
        .collect()
}

/// `cv2.contourArea`: polygon area (shoelace).
pub fn contour_area(c: &[(i32, i32)]) -> f64 {
    let n = c.len();
    let twice: i64 = (0..n)
        .map(|i| {
            let (a, b) = (c[i], c[(i + 1) % n]);
            i64::from(a.0) * i64::from(b.1) - i64::from(b.0) * i64::from(a.1)
        })
        .sum();
    (twice as f64 / 2.0).abs()
}

/// `cv2.boundingRect`: (x, y, w, h).
pub fn bounding_rect(c: &[(i32, i32)]) -> (i32, i32, i32, i32) {
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(x, y) in c {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    if c.is_empty() {
        (0, 0, 0, 0)
    } else {
        (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }
}

/// Convex hull (monotone chain).
pub fn convex_hull(c: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut p = c.to_vec();
    p.sort_unstable();
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| {
        i64::from(a.0 - o.0) * i64::from(b.1 - o.1) - i64::from(a.1 - o.1) * i64::from(b.0 - o.0)
    };
    let mut hull: Vec<(i32, i32)> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = hull.len();
        let pts: Box<dyn Iterator<Item = &(i32, i32)>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for &q in pts {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0
            {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    hull
}

/// `cv2.minEnclosingCircle`: ((cx, cy), r), Welzl's algorithm (iterative, deterministic order).
pub fn min_enclosing_circle(c: &[(i32, i32)]) -> ((f64, f64), f64) {
    let pts: Vec<(f64, f64)> = convex_hull(c)
        .iter()
        .map(|&(x, y)| (f64::from(x), f64::from(y)))
        .collect();
    let Some(&first) = pts.first() else {
        return ((0.0, 0.0), 0.0);
    };
    let inside = |c: ((f64, f64), f64), p: (f64, f64)| {
        (p.0 - c.0.0).hypot(p.1 - c.0.1) <= c.1 * (1.0 + 1e-12) + 1e-9
    };
    let two = |a: (f64, f64), b: (f64, f64)| {
        (
            ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0),
            (a.0 - b.0).hypot(a.1 - b.1) / 2.0,
        )
    };
    let three = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
        let d = 2.0 * (a.0 * (b.1 - c.1) + b.0 * (c.1 - a.1) + c.0 * (a.1 - b.1));
        if d.abs() < 1e-12 {
            // collinear: the widest pair
            let cands = [two(a, b), two(a, c), two(b, c)];
            return cands
                .into_iter()
                .fold(cands[0], |m, x| if x.1 > m.1 { x } else { m });
        }
        let sq = |p: (f64, f64)| p.0 * p.0 + p.1 * p.1;
        let ux = (sq(a) * (b.1 - c.1) + sq(b) * (c.1 - a.1) + sq(c) * (a.1 - b.1)) / d;
        let uy = (sq(a) * (c.0 - b.0) + sq(b) * (a.0 - c.0) + sq(c) * (b.0 - a.0)) / d;
        ((ux, uy), (a.0 - ux).hypot(a.1 - uy))
    };
    let mut circ = (first, 0.0);
    for i in 0..pts.len() {
        if inside(circ, pts[i]) {
            continue;
        }
        circ = (pts[i], 0.0);
        for j in 0..i {
            if inside(circ, pts[j]) {
                continue;
            }
            circ = two(pts[i], pts[j]);
            for k in 0..j {
                if !inside(circ, pts[k]) {
                    circ = three(pts[i], pts[j], pts[k]);
                }
            }
        }
    }
    circ
}

/// Pixels of a contour filled (`drawContours(..., -1)`): boundary plus interior, by scanline.
pub fn fill_contour(c: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let (x0, y0, w, h) = bounding_rect(c);
    let mut grid = vec![false; (w.max(0) * h.max(0)) as usize];
    let mut set = |x: i32, y: i32| {
        if (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y) {
            grid[((y - y0) * w + (x - x0)) as usize] = true;
        }
    };
    let n = c.len();
    for i in 0..n {
        // the outline itself (contour points are usually adjacent; this covers sparse ones)
        let (a, b) = (c[i], c[(i + 1) % n]);
        let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).max(1);
        for s in 0..=steps {
            let t = f64::from(s) / f64::from(steps);
            set(
                (f64::from(a.0) + t * f64::from(b.0 - a.0)).round() as i32,
                (f64::from(a.1) + t * f64::from(b.1 - a.1)).round() as i32,
            );
        }
    }
    for y in y0..y0 + h {
        let yc = f64::from(y);
        let mut xs: Vec<f64> = (0..n)
            .filter_map(|i| {
                let (a, b) = (c[i], c[(i + 1) % n]);
                let (ay, by) = (f64::from(a.1), f64::from(b.1));
                ((ay <= yc) != (by <= yc))
                    .then(|| f64::from(a.0) + (yc - ay) * f64::from(b.0 - a.0) / (by - ay))
            })
            .collect();
        xs.sort_by(f64::total_cmp);
        for pair in xs.as_chunks::<2>().0 {
            for x in pair[0].ceil() as i32..=pair[1].floor() as i32 {
                set(x, y);
            }
        }
    }
    (0..h)
        .flat_map(|yy| (0..w).map(move |xx| (xx, yy)))
        .filter(|&(xx, yy)| grid[(yy * w + xx) as usize])
        .map(|(xx, yy)| (xx + x0, yy + y0))
        .collect()
}

/// Polygon centroid (`cv2.moments` m10/m00, m01/m00); None for a zero-area contour.
pub fn contour_centroid(c: &[(i32, i32)]) -> Option<(f64, f64)> {
    let n = c.len();
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (p, q) = (c[i], c[(i + 1) % n]);
        let (px, py, qx, qy) = (
            f64::from(p.0),
            f64::from(p.1),
            f64::from(q.0),
            f64::from(q.1),
        );
        let cr = px * qy - qx * py;
        a += cr;
        cx += (px + qx) * cr;
        cy += (py + qy) * cr;
    }
    (a.abs() > 1e-12).then(|| (cx / (3.0 * a), cy / (3.0 * a)))
}

/// Tiny deterministic PRNG for k-means++ seeding (splitmix64), so runs are reproducible.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `cv2.kmeans(pts, k, criteria=(EPS|MAX_ITER, 50, 0.5), attempts=5, KMEANS_PP_CENTERS)`:
/// the centres of the most compact of 5 runs.
pub fn kmeans(pts: &[(f32, f32)], k: usize) -> Vec<(f32, f32)> {
    let k = k.clamp(1, pts.len().max(1));
    if pts.is_empty() {
        return vec![];
    }
    let d2 = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2);
    let mut rng = Rng(0x1234_5678);
    let mut best: (f32, Vec<(f32, f32)>) = (f32::MAX, vec![]);
    let mut labels = vec![0usize; pts.len()];
    for _ in 0..5 {
        // k-means++ seeding
        let mut centres = vec![pts[(rng.next_f64() * pts.len() as f64) as usize % pts.len()]];
        let mut dist: Vec<f32> = pts.iter().map(|&p| d2(p, centres[0])).collect();
        while centres.len() < k {
            let total: f64 = dist.iter().map(|&d| f64::from(d)).sum();
            let mut target = rng.next_f64() * total;
            let mut idx = pts.len() - 1;
            for (i, &d) in dist.iter().enumerate() {
                target -= f64::from(d);
                if target <= 0.0 {
                    idx = i;
                    break;
                }
            }
            centres.push(pts[idx]);
            for (d, &p) in dist.iter_mut().zip(pts) {
                *d = d.min(d2(p, pts[idx]));
            }
        }
        for _ in 0..50 {
            for (l, &p) in labels.iter_mut().zip(pts) {
                *l = (0..k)
                    .min_by(|&a, &b| d2(p, centres[a]).total_cmp(&d2(p, centres[b])))
                    .unwrap_or(0);
            }
            let mut sums = vec![(0f64, 0f64, 0usize); k];
            for (&l, &p) in labels.iter().zip(pts) {
                sums[l].0 += f64::from(p.0);
                sums[l].1 += f64::from(p.1);
                sums[l].2 += 1;
            }
            let mut shift = 0f32;
            for (c, s) in centres.iter_mut().zip(&sums) {
                if s.2 > 0 {
                    let n = (s.0 / s.2 as f64) as f32;
                    let m = (s.1 / s.2 as f64) as f32;
                    shift = shift.max(d2(*c, (n, m)));
                    *c = (n, m);
                }
            }
            if shift <= 0.25 {
                break; // OpenCV compares the squared shift with epsilon^2 (0.5^2)
            }
        }
        let compact: f32 = labels
            .iter()
            .zip(pts)
            .map(|(&l, &p)| d2(p, centres[l]))
            .sum();
        if compact < best.0 {
            best = (compact, centres);
        }
    }
    best.1
}

/// The pixels of a circle of integer centre and radius (`cv2.circle(..., -1)` approximation).
pub fn disc_mask(w: u32, h: u32, cx: i32, cy: i32, r: i32) -> Vec<bool> {
    let r2 = i64::from(r) * i64::from(r);
    (0..h as i32)
        .flat_map(|y| (0..w as i32).map(move |x| (x, y)))
        .map(|(x, y)| i64::from(x - cx).pow(2) + i64::from(y - cy).pow(2) <= r2)
        .collect()
}

/// `max(3, round(v) | 1)` (Python `round`: ties to even).
pub fn odd(v: f64) -> usize {
    ((v.round_ties_even() as usize) | 1).max(3)
}

/// NumPy `percentile` (linear) of a u8 image, through its histogram.
pub fn percentile_u8(px: &[u8], q: f64) -> f64 {
    if px.is_empty() {
        return 0.0;
    }
    let mut hist = [0usize; 256];
    for &p in px {
        hist[p as usize] += 1;
    }
    let nth = |rank: usize| {
        let mut acc = 0;
        for (v, &c) in hist.iter().enumerate() {
            acc += c;
            if acc > rank {
                return v as f64;
            }
        }
        255.0
    };
    let pos = (px.len() - 1) as f64 * q / 100.0;
    let lo = pos as usize;
    let (a, b) = (nth(lo), nth((lo + 1).min(px.len() - 1)));
    a + (b - a) * (pos - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipse_kernel_matches_opencv() {
        // cv2.getStructuringElement(MORPH_ELLIPSE, (5, 5)) rows: 00100 / 11111 x3 / 00100
        assert_eq!(ellipse_rows(5), vec![0, 2, 2, 2, 0]);
        assert_eq!(ellipse_rows(3), vec![0, 1, 0]);
    }

    #[test]
    fn morphology_on_a_dot() {
        let mut img = GrayImage::new(9, 9);
        img.put_pixel(4, 4, Luma([255]));
        let d = dilate(&img, 5);
        let on: usize = d.pixels().filter(|p| p.0[0] == 255).count();
        assert_eq!(on, 1 + 5 + 5 + 5 + 1);
        assert_eq!(erode(&d, 5).pixels().filter(|p| p.0[0] == 255).count(), 1);
        assert_eq!(open(&img, 3).pixels().filter(|p| p.0[0] == 255).count(), 0);
    }

    #[test]
    fn running_extremes_match_a_direct_scan() {
        let src: Vec<u8> = (0..97u32).map(|i| ((i * 37) % 251) as u8).collect();
        for hw in [0, 1, 3, 7, 60] {
            let fast = row_extreme(&src, 97, 1, hw, true);
            for (x, &got) in fast.iter().enumerate() {
                let (a, b) = (x.saturating_sub(hw), (x + hw).min(96));
                assert_eq!(got, *src[a..=b].iter().max().unwrap_or(&0), "hw {hw} x {x}");
            }
        }
    }

    #[test]
    fn geometry() {
        let sq = [(0, 0), (10, 0), (10, 10), (0, 10)];
        assert_eq!(contour_area(&sq), 100.0);
        assert_eq!(bounding_rect(&sq), (0, 0, 11, 11));
        let ((cx, cy), r) = min_enclosing_circle(&sq);
        assert!(
            (cx - 5.0).abs() < 1e-9 && (cy - 5.0).abs() < 1e-9 && (r - 50f64.sqrt()).abs() < 1e-9
        );
        assert_eq!(fill_contour(&sq).len(), 121);
        assert_eq!(contour_centroid(&sq), Some((5.0, 5.0)));
        assert_eq!(
            convex_hull(&[(0, 0), (5, 5), (10, 0), (5, 1), (10, 10), (0, 10)]).len(),
            4
        );
    }

    #[test]
    fn contours_touching_the_left_edge() {
        // a region in column 0 and a separate blob to its right: both are external
        let img = GrayImage::from_fn(20, 10, |x, y| {
            Luma([if x < 3 || (10..13).contains(&x) && (3..6).contains(&y) {
                255
            } else {
                0
            }])
        });
        let c = external_contours(&img);
        assert_eq!(c.len(), 2);
        assert!(c.iter().any(|c| c.contains(&(0, 0))));
    }

    #[test]
    fn kmeans_finds_two_clouds() {
        let mut pts: Vec<(f32, f32)> = (0..20).map(|i| (i as f32 % 3.0, i as f32 % 2.0)).collect();
        pts.extend((0..20).map(|i| (100.0 + i as f32 % 3.0, 50.0 + i as f32 % 2.0)));
        let mut c = kmeans(&pts, 2);
        c.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(c[0].0 < 3.0 && c[1].0 > 99.0);
    }

    #[test]
    fn colour_conversions() {
        assert_eq!(hue_sat(255, 0, 0), (0, 255));
        assert_eq!(hue_sat(0, 0, 255), (120, 255));
        assert_eq!(hue_sat(128, 128, 128), (0, 0));
        assert_eq!(rgb_to_lab([255, 255, 255]), [255.0, 128.0, 128.0]);
        assert_eq!(rgb_to_lab([0, 0, 0]), [0.0, 128.0, 128.0]);
        let lab = rgb_to_lab([200, 120, 40]);
        let back = lab_to_rgb(lab.map(f64::from));
        assert!(
            back.iter()
                .zip([200u8, 120, 40])
                .all(|(a, b)| a.abs_diff(b) <= 2),
            "{back:?}"
        );
        assert_eq!(percentile_u8(&[1, 2, 3, 4], 90.0), 3.7);
        assert_eq!(odd(4.5), 5);
        assert_eq!(odd(1.0), 3);
    }

    #[test]
    fn area_resize_averages() {
        let img = RgbImage::from_fn(4, 2, |x, _| image::Rgb([if x < 2 { 0 } else { 200 }; 3]));
        let r = resize_area(&img, 2, 1);
        assert_eq!((r.get_pixel(0, 0).0[0], r.get_pixel(1, 0).0[0]), (0, 200));
    }
}
