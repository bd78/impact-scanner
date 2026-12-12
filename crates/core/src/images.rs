//! Archive copies of the analysed photos next to the database (same layout as `images.py`).
//!
//! Every saved record gets its own JPEG in `<db folder>/images/`, downscaled so the longest
//! side is at most MAX_SIDE pixels, named `<YYYYmmdd_HHMMSS>_r<record id>_<stem>.jpg` and
//! created exclusively (never overwrites; `_2`, `_3`, ... if the name is taken anyway).

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Context;
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use regex::Regex;

use crate::imgproc::resize_area;

/// longest side of the stored copy, in pixels
pub const MAX_SIDE: u32 = 2500;
pub const JPEG_QUALITY: u8 = 80;
pub const IMAGES_DIR: &str = "images";
/// extensions offered by the open dialog and scanned by check_samples
pub const EXTENSIONS: [&str; 9] = [
    "jpg", "jpeg", "jfif", "png", "bmp", "webp", "tif", "tiff", "gif",
];

/// Read a photo as RGB, honouring the EXIF rotation. None if the file cannot be read.
// shortcut: no HEIC/AVIF (no pure-Rust decoder); convert those photos to JPEG, or add
// libheif / dav1d bindings if iPhone originals must open directly.
pub fn load_image(path: &Path) -> Option<RgbImage> {
    let mut decoder = ImageReader::open(path)
        .ok()?
        .with_guessed_format()
        .ok()?
        .into_decoder()
        .ok()?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).ok()?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Some(img.to_rgb8())
}

/// The image turned by 90 degrees (exact pixel move, no resampling).
pub fn rotate_image(img: &RgbImage, clockwise: bool) -> RgbImage {
    if clockwise {
        image::imageops::rotate90(img)
    } else {
        image::imageops::rotate270(img)
    }
}

/// Where pixel (x, y) of a w x h image lands after `rotate_image`. Pixel centres are
/// integers, so 4 turns give back the same point.
pub fn rotate_xy(x: f64, y: f64, w: u32, h: u32, clockwise: bool) -> (f64, f64) {
    if clockwise {
        (f64::from(h) - 1.0 - y, x)
    } else {
        (y, f64::from(w) - 1.0 - x)
    }
}

#[allow(clippy::unwrap_used)] // constant patterns, covered by the tests
static UNSAFE_CHARS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^A-Za-z0-9_-]+").unwrap());
#[allow(clippy::unwrap_used)]
static STORED_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d{8}_\d{6}(?:_r\d+)?_(.+)\.[A-Za-z]+$").unwrap());
#[allow(clippy::unwrap_used)]
static CLASH_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.+)_(\d+)(\.[A-Za-z]+)$").unwrap());

fn stem(name: &str) -> String {
    Path::new(name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn safe_stem(name: &str) -> String {
    let s = UNSAFE_CHARS
        .replace_all(&stem(name), "_")
        .trim_matches('_')
        .to_string();
    let s: String = s.chars().take(40).collect();
    if s.is_empty() { "target".into() } else { s }
}

/// Factor (<= 1) from original pixels to the pixels of the stored copy.
pub fn stored_factor(w: u32, h: u32) -> f64 {
    (f64::from(MAX_SIDE) / f64::from(w.max(h).max(1))).min(1.0)
}

fn with_name(p: &Path, name: &str) -> String {
    p.with_file_name(name).to_string_lossy().replace('\\', "/")
}

/// Best guess of the original file name for records saved before it was kept (see
/// `images.source_name_of`): the file name of an absolute path, or the stem embedded in a
/// stored copy name. A trailing `_<n>` is dropped only when `siblings` holds the path
/// without it.
pub fn source_name_of(stored: &str, siblings: &HashSet<String>) -> String {
    if stored.is_empty() {
        return String::new();
    }
    let p = Path::new(stored);
    let mut name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if p.is_absolute() {
        return name;
    }
    if let Some(m) = CLASH_SUFFIX.captures(&name) {
        let plain = format!("{}{}", &m[1], &m[3]);
        if siblings.contains(&with_name(p, &plain)) {
            name = plain;
        }
    }
    let Some(m) = STORED_NAME.captures(&name) else {
        return name;
    };
    let inner = m[1].to_string();
    if STORED_NAME.is_match(&format!("{inner}.jpg")) {
        // a record re-saved after "Load record" by an older version took the stored copy's
        // name as its source: unwrap it as if it were that copy's path
        return source_name_of(&with_name(p, &format!("{inner}.jpg")), siblings);
    }
    inner
}

fn db_folder(db_path: &Path) -> PathBuf {
    std::path::absolute(db_path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_default()
}

/// Write a downscaled JPEG copy next to the database. Returns (relative path, factor):
/// the factor turns original pixel coordinates into stored-copy coordinates.
pub fn store_image(
    img: &RgbImage,
    db_path: &Path,
    source_name: &str,
    record_id: Option<i64>,
) -> anyhow::Result<(String, f64)> {
    let folder = db_folder(db_path).join(IMAGES_DIR);
    std::fs::create_dir_all(&folder).with_context(|| format!("creating {}", folder.display()))?;
    let (w, h) = img.dimensions();
    let factor = stored_factor(w, h);
    let small;
    let img = if factor < 1.0 {
        let r = |v: u32| (f64::from(v) * factor).round_ties_even() as u32;
        small = resize_area(img, r(w), r(h));
        &small
    } else {
        img
    };
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, JPEG_QUALITY).encode_image(img)?;
    let rid = record_id.map(|r| format!("_r{r}")).unwrap_or_default();
    let base = format!(
        "{}{rid}_{}",
        chrono::Local::now().format("%Y%m%d_%H%M%S"),
        safe_stem(source_name)
    );
    for n in 1u32.. {
        let name = if n == 1 {
            format!("{base}.jpg")
        } else {
            format!("{base}_{n}.jpg")
        };
        let target = folder.join(&name);
        // create_new = exclusive create: fails instead of overwriting, no check-then-write race
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
        {
            Ok(mut f) => {
                if let Err(e) = f.write_all(&buf) {
                    let _ = std::fs::remove_file(&target);
                    return Err(e.into());
                }
                return Ok((format!("{IMAGES_DIR}/{name}"), factor));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("no free file name for {base}")
}

/// Absolute path of a stored image, or None if it does not exist. Relative paths are
/// taken from the database folder; absolute ones (older records) are used as they are.
pub fn resolve_image_path(stored: &str, db_path: &Path) -> Option<PathBuf> {
    if stored.is_empty() {
        return None;
    }
    let p = Path::new(stored);
    let p = if p.is_absolute() {
        p.to_path_buf()
    } else {
        db_folder(db_path).join(p)
    };
    p.exists().then_some(p)
}

/// Delete a stored copy. Only files inside `<db folder>/images/` are ever removed.
/// Returns true if a file was deleted.
pub fn delete_stored_image(stored: &str, db_path: &Path) -> bool {
    if stored.is_empty() || Path::new(stored).is_absolute() {
        return false;
    }
    let base = db_folder(db_path);
    let (Ok(folder), Ok(target)) = (
        base.join(IMAGES_DIR).canonicalize(),
        base.join(stored).canonicalize(),
    ) else {
        return false;
    };
    if target == folder || !target.starts_with(&folder) || !target.is_file() {
        return false;
    }
    std::fs::remove_file(target).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_names() {
        let none = HashSet::new();
        assert_eq!(
            source_name_of("images/20261030_104309_r12_IMG_5862.jpg", &none),
            "IMG_5862"
        );
        assert_eq!(
            source_name_of("images/20261030_104309_IMG_5862_2.jpg", &none),
            "IMG_5862_2"
        );
        let sib: HashSet<String> = ["images/20261030_104309_IMG_5862.jpg".to_string()].into();
        assert_eq!(
            source_name_of("images/20261030_104309_IMG_5862_2.jpg", &sib),
            "IMG_5862"
        );
        assert_eq!(
            source_name_of(
                "images/20261030_104309_20261029_220754_IMG_5862_2.jpg",
                &none
            ),
            "IMG_5862_2"
        );
        assert_eq!(source_name_of("C:/photos/a b.jpg", &none), "a b.jpg");
        assert_eq!(source_name_of("", &none), "");
        assert_eq!(safe_stem("été photo (1).jpeg"), "t_photo_1");
        assert_eq!(safe_stem("***.jpg"), "target");
    }

    #[test]
    fn rotation_round_trip() {
        let (mut x, mut y, mut w, mut h) = (3.0, 7.0, 10u32, 20u32);
        for _ in 0..4 {
            (x, y) = rotate_xy(x, y, w, h, true);
            (w, h) = (h, w);
        }
        assert_eq!((x, y), (3.0, 7.0));
        let img = RgbImage::from_fn(3, 2, |x, y| image::Rgb([(x + 10 * y) as u8, 0, 0]));
        let r = rotate_image(&img, true);
        let (nx, ny) = rotate_xy(2.0, 1.0, 3, 2, true);
        assert_eq!(r.get_pixel(nx as u32, ny as u32), img.get_pixel(2, 1));
    }

    #[test]
    fn store_and_delete_stay_in_images() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("impact-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let db = dir.join("t.db");
        let img = RgbImage::new(3000, 1500);
        let (rel, f) = store_image(&img, &db, "IMG 1.jpeg", Some(7))?;
        assert!(
            rel.starts_with("images/") && rel.ends_with("_r7_IMG_1.jpg"),
            "{rel}"
        );
        assert!((f - 2500.0 / 3000.0).abs() < 1e-12);
        let (rel2, _) = store_image(&img, &db, "IMG 1.jpeg", Some(7))?;
        assert_ne!(rel, rel2);
        assert!(resolve_image_path(&rel, &db).is_some());
        assert!(!delete_stored_image("../t.db", &db));
        assert!(delete_stored_image(&rel, &db) && delete_stored_image(&rel2, &db));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
