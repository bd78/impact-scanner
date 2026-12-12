//! Export saved records to a CSV file that Excel opens directly (same columns as
//! `export.py`): one row per group, the regional list separator and decimal mark,
//! UTF-8 with a BOM.

use std::collections::HashMap;
use std::path::Path;

use crate::db::{GroupRow, SessionRow};
use crate::stats::to_unit;

const FORMULA_START: [char; 6] = ['=', '+', '-', '@', '\t', '\r'];
pub const HEADER: [&str; 11] = [
    "Record",
    "Date",
    "Photo (full path)",
    "Photo name",
    "Weapon",
    "Distance",
    "Ammo",
    "Group",
    "Holes",
    "Width ({u})",
    "Height ({u})",
];

/// Value of `HKCU\Control Panel\International\<name>`, which holds the user's regional
/// list separator (sList) and decimal mark (sDecimal), as GetLocaleInfoEx returns them.
#[cfg(windows)]
fn regional(name: &str) -> Option<String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let out = std::process::Command::new("reg")
        .args(["query", r"HKCU\Control Panel\International", "/v", name])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.trim_start().starts_with(name))?;
    let value = line.split("REG_SZ").nth(1)?.trim();
    (!value.is_empty()).then(|| value.to_string())
}

#[cfg(not(windows))]
fn regional(_: &str) -> Option<String> {
    None
}

/// (list separator, decimal mark) Excel uses on this machine.
pub fn excel_separators() -> (String, String) {
    let sep = regional("sList").unwrap_or_else(|| ",".into());
    let dec = regional("sDecimal").unwrap_or_else(|| ".".into());
    if sep == dec {
        // unusable combination: fall back to what Excel accepts anywhere
        return ((if dec == "," { ";" } else { "," }).into(), dec);
    }
    (sep, dec)
}

/// Text cell that Excel shows as typed: a leading = + - @ would start a formula.
pub fn safe_text(s: &str) -> String {
    if s.starts_with(FORMULA_START) {
        format!("'{s}")
    } else {
        s.to_string()
    }
}

pub fn number(value: f64, decimal: &str) -> String {
    format!("{value:.2}").replace('.', decimal)
}

/// Absolute path of a record's stored photo (relative paths are from the database folder).
pub fn photo_full_path(stored: &str, db_path: &Path) -> String {
    if stored.is_empty() {
        return String::new();
    }
    let p = Path::new(stored);
    if p.is_absolute() {
        return stored.to_string();
    }
    let base = std::path::absolute(db_path)
        .ok()
        .and_then(|d| d.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    base.join(p)
        .to_string_lossy()
        .replace('/', std::path::MAIN_SEPARATOR_STR)
}

/// Header + one row per group of each session; a record without group rows gets one row
/// with its own totals.
pub fn export_rows(
    sessions: &[SessionRow],
    groups_of: &HashMap<i64, Vec<GroupRow>>,
    db_path: &Path,
    unit: &str,
    decimal: &str,
) -> Vec<Vec<String>> {
    let mut rows = vec![
        HEADER
            .iter()
            .map(|h| h.replace("{u}", unit))
            .collect::<Vec<_>>(),
    ];
    for s in sessions {
        let date = if s.shot_date.is_empty() {
            s.created_at.chars().take(10).collect()
        } else {
            s.shot_date.clone()
        };
        let head = [
            s.id.to_string(),
            safe_text(&date),
            safe_text(&photo_full_path(&s.image_path, db_path)),
            safe_text(&s.source_name),
            safe_text(&s.weapon),
            safe_text(&s.distance),
            safe_text(&s.ammo),
        ];
        let fallback = [GroupRow {
            n_shots: s.n_shots,
            width_mm: s.width_mm,
            height_mm: s.height_mm,
            ..Default::default()
        }];
        let groups = groups_of
            .get(&s.id)
            .filter(|g| !g.is_empty())
            .map_or(&fallback[..], Vec::as_slice);
        for g in groups {
            let mut row = head.to_vec();
            row.extend([
                safe_text(&g.label),
                g.n_shots.to_string(),
                number(to_unit(g.width_mm, unit), decimal),
                number(to_unit(g.height_mm, unit), decimal),
            ]);
            rows.push(row);
        }
    }
    rows
}

/// CSV text as Python's `csv.writer(QUOTE_MINIMAL)` writes it (CRLF line ends).
pub fn csv_text(rows: &[Vec<String>], sep: &str) -> String {
    let field = |f: &String| {
        if f.contains(sep) || f.contains(['"', '\r', '\n']) {
            format!("\"{}\"", f.replace('"', "\"\""))
        } else {
            f.clone()
        }
    };
    rows.iter()
        .map(|r| r.iter().map(field).collect::<Vec<_>>().join(sep) + "\r\n")
        .collect()
}

pub fn write_csv(path: &Path, rows: &[Vec<String>], sep: &str) -> std::io::Result<()> {
    std::fs::write(path, format!("\u{feff}{}", csv_text(rows, sep)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_quoting() {
        let s = SessionRow {
            id: 3,
            created_at: "2026-11-05T10:00:00".into(),
            weapon: "=cmd".into(),
            ammo: "a;b".into(),
            n_shots: 5,
            width_mm: 12.345,
            height_mm: 1.0,
            ..Default::default()
        };
        let rows = export_rows(
            std::slice::from_ref(&s),
            &HashMap::new(),
            Path::new("t.db"),
            "cm",
            ",",
        );
        assert_eq!(rows[0][9], "Width (cm)");
        assert_eq!(&rows[1][..2], &["3".to_string(), "2026-11-05".to_string()]);
        assert_eq!(
            (
                rows[1][4].as_str(),
                rows[1][8].as_str(),
                rows[1][9].as_str()
            ),
            ("'=cmd", "5", "1,23")
        );
        let text = csv_text(&rows[1..], ";");
        assert!(text.contains(";\"a;b\";") && text.ends_with("\r\n"));
    }
}
