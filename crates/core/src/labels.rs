//! Training labels for the hole-detection network: file format, I/O and scoring.
//! Same JSON format as `target_analyzer/labels.py` (see its docstring); key order and
//! unknown keys are preserved so files written by either app diff cleanly.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde_json::{Map, Value};

pub const LABELS_DIR: &str = "training/labels";
pub const IMAGES_DIR: &str = "training/images";

pub type Label = Map<String, Value>;

pub fn label_path(base: &Path, image_name: &str) -> PathBuf {
    let name = Path::new(image_name)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());
    base.join(LABELS_DIR)
        .join(format!("{}.json", name.unwrap_or_default()))
}

pub fn load_label(path: &Path) -> anyhow::Result<Label> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let Value::Object(mut lab) = serde_json::from_str(&text)? else {
        bail!("{}: not a JSON object", path.display());
    };
    for key in ["holes", "ignore"] {
        lab.entry(key).or_insert_with(|| Value::Array(vec![]));
    }
    Ok(lab)
}

/// `json.dumps` formatting (", " and ": " separators, no ASCII escaping).
fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), py_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// JSON with one hole / one box per line, so label files stay readable and diff well.
pub fn dumps_label(label: &Label) -> String {
    let lines: Vec<String> = label
        .iter()
        .map(|(key, value)| match value {
            Value::Array(items) if (key == "holes" || key == "ignore") && !items.is_empty() => {
                let items: Vec<String> =
                    items.iter().map(|v| format!("  {}", py_json(v))).collect();
                format!(
                    " {}: [\n{}\n ]",
                    py_json(&Value::from(key.as_str())),
                    items.join(",\n")
                )
            }
            _ => format!(
                " {}: {}",
                py_json(&Value::from(key.as_str())),
                py_json(value)
            ),
        })
        .collect();
    format!("{{\n{}\n}}\n", lines.join(",\n"))
}

pub fn save_label(path: &Path, label: &Label) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, dumps_label(label))?;
    Ok(())
}

/// The photo of a label. Its `image` field comes from a file, so it must stay inside `base`.
pub fn image_of(label: &Label, base: &Path) -> anyhow::Result<PathBuf> {
    let rel = label
        .get("image")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let base = std::path::absolute(base)?;
    let p = normalize(&base.join(rel));
    if !p.starts_with(&base) || Path::new(rel).is_absolute() {
        bail!("label image {rel:?} is outside {}", base.display());
    }
    Ok(p)
}

/// Lexical `..` / `.` removal (the file need not exist, unlike `canonicalize`).
fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64).filter(|x| *x != 0.0)
}

pub fn hole_radius(label: &Label, hole: &Value) -> f64 {
    num(hole.get("r"))
        .or_else(|| num(label.get("r_default")))
        .unwrap_or_else(|| {
            let side = |k| label.get(k).and_then(Value::as_f64).unwrap_or(1000.0);
            side("width").max(side("height")) / 100.0
        })
}

pub fn in_boxes(x: f64, y: f64, boxes: &[Value]) -> bool {
    boxes.iter().any(|b| {
        let c = |i: usize| b.get(i).and_then(Value::as_f64).unwrap_or(f64::NAN);
        c(0) <= x && x <= c(2) && c(1) <= y && y <= c(3)
    })
}

fn array<'a>(label: &'a Label, key: &str) -> &'a [Value] {
    label
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Score {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
}

/// Score predicted centres against a label: a prediction matches an unmatched hole
/// within max(3 px, r) of its centre (greedy, closest pairs first); predictions inside
/// an ignore box are not counted.
pub fn match_points(pred: &[(f64, f64)], label: &Label) -> Score {
    let holes = array(label, "holes");
    let ignore = array(label, "ignore");
    let preds: Vec<_> = pred
        .iter()
        .filter(|(x, y)| !in_boxes(*x, *y, ignore))
        .collect();
    let mut pairs = Vec::new();
    for (i, (x, y)) in preds.iter().enumerate() {
        for (j, h) in holes.iter().enumerate() {
            let c = |k| h.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
            let d = (x - c("x")).hypot(y - c("y"));
            if d <= 3f64.max(hole_radius(label, h)) {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let (mut used_p, mut used_h) = (vec![false; preds.len()], vec![false; holes.len()]);
    let mut tp = 0;
    for (_, i, j) in pairs {
        if !used_p[i] && !used_h[j] {
            used_p[i] = true;
            used_h[j] = true;
            tp += 1;
        }
    }
    Score {
        tp,
        fp: preds.len() - tp,
        fn_: holes.len() - tp,
    }
}

/// Precision, recall, F1 (1.0 when there is nothing to find and nothing found).
pub fn prf(tp: usize, fp: usize, fn_: usize) -> (f64, f64, f64) {
    let ratio = |a: usize, b: usize| {
        if a + b > 0 {
            a as f64 / (a + b) as f64
        } else {
            1.0
        }
    };
    let (p, r) = (ratio(tp, fp), ratio(tp, fn_));
    let f = if p + r > 0.0 {
        2.0 * p * r / (p + r)
    } else {
        0.0
    };
    (p, r, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn label(v: Value) -> Label {
        v.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn dumps_like_python() {
        let lab = label(
            json!({"image": "samples/é.jpg", "holes": [{"x": 1.0, "y": 2.5, "r": null}], "ignore": []}),
        );
        assert_eq!(
            dumps_label(&lab),
            "{\n \"image\": \"samples/é.jpg\",\n \"holes\": [\n  {\"x\": 1.0, \"y\": 2.5, \"r\": null}\n ],\n \"ignore\": []\n}\n"
        );
    }

    #[test]
    fn matching_is_greedy_and_skips_ignore_boxes() {
        let lab = label(
            json!({"holes": [{"x": 10.0, "y": 10.0, "r": 5.0}, {"x": 50.0, "y": 50.0}],
                               "r_default": 4.0, "ignore": [[90, 90, 110, 110]]}),
        );
        let s = match_points(
            &[(11.0, 10.0), (12.0, 10.0), (100.0, 100.0), (70.0, 70.0)],
            &lab,
        );
        assert_eq!(
            s,
            Score {
                tp: 1,
                fp: 2,
                fn_: 1
            }
        );
        assert_eq!(prf(0, 0, 0), (1.0, 1.0, 1.0));
    }

    #[test]
    fn image_must_stay_inside_base() {
        let base = Path::new("C:/repo");
        assert!(image_of(&label(json!({"image": "samples/1.jpg"})), base).is_ok());
        assert!(image_of(&label(json!({"image": "../x.jpg"})), base).is_err());
    }
}
