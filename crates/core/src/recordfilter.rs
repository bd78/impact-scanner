//! Filter patterns for the Records & averages list (same syntax as `recordfilter.py`).
//!
//! A pattern is matched against the text of one column, ignoring case and spaces at both ends:
//! empty = everything; `9mm` exact; `25` the same number (25, 25.0, "25 m"); `*` and `?`
//! wildcards; `> >= < <= = <> !=` compare as numbers when both sides start with one, else
//! as text (dates); `a..b` inclusive range; `!pattern` negates.

use std::sync::LazyLock;

use regex::Regex;

const OPERATORS: [&str; 7] = [">=", "<=", "<>", "!=", ">", "<", "="];

#[allow(clippy::unwrap_used)] // constant patterns, checked by the tests
static NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*([-+]?\d+(?:[.,]\d+)?)").unwrap());
#[allow(clippy::unwrap_used)]
static PURE_NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[-+]?\d+(?:[.,]\d+)?$").unwrap());

/// Leading number of a text ('25 m' -> 25, '2,5' -> 2.5), or None when it is part of a
/// date or time (the Python regex's `(?![\d.,/:-])` lookahead; a shorter match would end
/// before one of those characters too, so checking the greedy match is enough).
fn number(text: &str) -> Option<f64> {
    let caps = NUMBER.captures(text)?;
    let whole = caps.get(0)?;
    if text[whole.end()..].starts_with(|c: char| c.is_ascii_digit() || ".,/:-".contains(c)) {
        return None;
    }
    caps.get(1)?.as_str().replace(',', ".").parse().ok()
}

fn compare(value: &str, op: &str, target: &str) -> bool {
    use std::cmp::Ordering;
    let ord = match (number(value), number(target)) {
        (Some(a), Some(b)) => a.partial_cmp(&b),
        _ => Some(value.to_lowercase().cmp(&target.to_lowercase())),
    };
    let Some(ord) = ord else {
        return matches!(op, "<>" | "!=");
    };
    match op {
        ">=" => ord != Ordering::Less,
        "<=" => ord != Ordering::Greater,
        ">" => ord == Ordering::Greater,
        "<" => ord == Ordering::Less,
        "=" => ord == Ordering::Equal,
        _ => ord != Ordering::Equal,
    }
}

/// `*` / `?` wildcard match on chars (everything else is literal, as `[` is in the Python version).
fn wildcard(text: &[char], pat: &[char]) -> bool {
    let (mut t, mut p, mut star, mut mark) = (0, 0, None, 0);
    while t < text.len() {
        if p < pat.len() && (pat[p] == '?' || pat[p] == text[t]) {
            t += 1;
            p += 1;
        } else if p < pat.len() && pat[p] == '*' {
            star = Some(p);
            mark = t;
            p += 1;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            t = mark;
        } else {
            return false;
        }
    }
    pat[p..].iter().all(|&c| c == '*')
}

/// True if the column text `value` matches `pattern`.
pub fn matches(value: &str, pattern: &str) -> bool {
    let p = pattern.trim();
    if p.is_empty() {
        return true;
    }
    if let Some(rest) = p.strip_prefix('!').filter(|_| !p.starts_with("!=")) {
        return !matches(value, rest);
    }
    let v = value.trim();
    for op in OPERATORS {
        if let Some(rest) = p.strip_prefix(op) {
            return compare(v, op, rest.trim());
        }
    }
    if let Some((lo, hi)) = p.split_once("..") {
        let (lo, hi) = (lo.trim(), hi.trim());
        return (lo.is_empty() || compare(v, ">=", lo)) && (hi.is_empty() || compare(v, "<=", hi));
    }
    if p.contains(['*', '?']) {
        let chars = |s: &str| s.to_lowercase().chars().collect::<Vec<_>>();
        return wildcard(&chars(v), &chars(p));
    }
    if PURE_NUMBER.is_match(p) {
        return number(v) == number(p);
    }
    v.to_lowercase() == p.to_lowercase()
}

/// All non-empty patterns match their column (AND). `row(col)` gives a column's text.
pub fn row_matches<'a>(
    row: impl Fn(&str) -> String,
    patterns: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> bool {
    patterns
        .into_iter()
        .all(|(col, pat)| matches(&row(col), pat))
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn patterns() {
        assert!(matches("9mm", " 9MM "));
        assert!(matches("25 m", "25") && matches("25.0", "25") && !matches("250", "25"));
        assert!(matches("Glock 17 Luger", "*luger*") && matches("IMG_5857.jpg", "img_58?7.jpg"));
        assert!(matches("a[1].jpg", "a[1]*"));
        assert!(matches("10", ">5") && !matches("10", "<5") && matches("2,5", ">=2.5"));
        assert!(matches("2026-11-03", ">=2026-11-01") && !matches("2026-10-30", ">=2026-11-01"));
        assert!(matches("7", "5..10") && !matches("12", "5..10") && matches("7", "5.."));
        assert!(matches("x", "!y") && !matches("y", "!y") && matches("3", "!=4"));
        assert!(matches("anything", "") && matches("5", "<>6"));
    }
}
