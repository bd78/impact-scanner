//! How impacts and groups are drawn on the photo: colour, line style, width.
//! Stored as JSON in the `draw_style` setting, same format as `drawstyle.py`.

use serde_json::{Value, json};

pub const LINE_STYLES: [&str; 4] = ["solid", "dashed", "dotted", "dash-dot"];
/// colour value meaning "the colour of the group (palette)"
pub const GROUP_COLOUR: &str = "group";
pub const WIDTH_RANGE: (u32, u32) = (1, 12);
pub const IMPACT_SIZE_RANGE: (u32, u32) = (3, 40);
/// Group palette, without red or yellow so the default styles stay distinct.
pub const GROUP_COLOURS: [&str; 10] = [
    "#20a0ff", "#30d030", "#e040e0", "#00d0d0", "#8080ff", "#a0ff40", "#40e0a0", "#c080ff",
    "#80c0ff", "#ff70ff",
];

/// (key, label shown in the Parameters tab)
pub const ELEMENTS: [(&str, &str); 6] = [
    ("impact", "Impact circle"),
    ("impact_manual", "Impact added by hand"),
    ("group_circle", "Group: target circle"),
    ("group_box", "Group: box and centre cross"),
    ("selected_circle", "Selected group: target circle"),
    ("selected_box", "Selected group: box and centre cross"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct LineStyle {
    /// "#rrggbb" or GROUP_COLOUR
    pub colour: String,
    /// one of LINE_STYLES
    pub style: String,
    /// screen pixels
    pub width: u32,
}

impl LineStyle {
    fn new(colour: &str, style: &str, width: u32) -> Self {
        Self {
            colour: colour.into(),
            style: style.into(),
            width,
        }
    }
}

pub fn default_lines() -> Vec<(String, LineStyle)> {
    [
        ("impact", LineStyle::new("#ffff00", "solid", 2)),
        ("impact_manual", LineStyle::new("#ffff00", "dashed", 2)),
        ("group_circle", LineStyle::new(GROUP_COLOUR, "dashed", 1)),
        ("group_box", LineStyle::new(GROUP_COLOUR, "dashed", 1)),
        ("selected_circle", LineStyle::new("#ff0000", "solid", 4)),
        ("selected_box", LineStyle::new("#ff0000", "solid", 2)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

pub fn is_hex_colour(s: &str) -> bool {
    s.len() == 7 && s.starts_with('#') && s[1..].chars().all(|c| c.is_ascii_hexdigit())
}

/// `#rrggbb` -> (r, g, b); None for anything else.
pub fn parse_hex(s: &str) -> Option<[u8; 3]> {
    if !is_hex_colour(s) {
        return None;
    }
    let c = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    Some([c(1)?, c(3)?, c(5)?])
}

#[derive(Debug, Clone, PartialEq)]
pub struct DrawStyle {
    /// in ELEMENTS order
    pub lines: Vec<(String, LineStyle)>,
    /// radius of an impact circle, screen pixels at "fit" zoom
    pub impact_size: u32,
    /// true: the radius grows with the zoom (same size on the photo)
    pub scale_with_zoom: bool,
}

impl Default for DrawStyle {
    fn default() -> Self {
        Self {
            lines: default_lines(),
            impact_size: 10,
            scale_with_zoom: true,
        }
    }
}

impl DrawStyle {
    pub fn line(&self, key: &str) -> Option<&LineStyle> {
        self.lines.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn line_mut(&mut self, key: &str) -> Option<&mut LineStyle> {
        self.lines
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Radius in screen pixels at the given zoom (1 = photo fitted to the canvas).
    pub fn impact_radius(&self, zoom: f64) -> f64 {
        let size = f64::from(self.impact_size);
        if self.scale_with_zoom {
            size * zoom
        } else {
            size
        }
    }

    pub fn to_json(&self) -> String {
        let lines: serde_json::Map<String, Value> = self
            .lines
            .iter()
            .map(|(k, l)| {
                (
                    k.clone(),
                    json!({"colour": l.colour, "style": l.style, "width": l.width}),
                )
            })
            .collect();
        json!({"lines": lines, "impact_size": self.impact_size, "scale_with_zoom": self.scale_with_zoom}).to_string()
    }

    /// Parse a stored style; anything missing or invalid falls back to the default,
    /// so a settings row from another version never breaks the display.
    pub fn from_json(text: Option<&str>) -> Self {
        let mut out = Self::default();
        let Some(Value::Object(data)) = text.and_then(|t| serde_json::from_str(t).ok()) else {
            return out;
        };
        let in_range = |v: Option<&Value>, (lo, hi): (u32, u32)| {
            v.and_then(Value::as_u64)
                .and_then(|w| u32::try_from(w).ok())
                .filter(|w| (lo..=hi).contains(w))
        };
        if let Some(Value::Object(lines)) = data.get("lines") {
            for (key, default) in &mut out.lines {
                let Some(item) = lines.get(key.as_str()).and_then(Value::as_object) else {
                    continue;
                };
                if let Some(c) = item.get("colour").and_then(Value::as_str)
                    && (c == GROUP_COLOUR || is_hex_colour(c))
                {
                    default.colour = c.to_string();
                }
                if let Some(s) = item
                    .get("style")
                    .and_then(Value::as_str)
                    .filter(|s| LINE_STYLES.contains(s))
                {
                    default.style = s.to_string();
                }
                if let Some(w) = in_range(item.get("width"), WIDTH_RANGE) {
                    default.width = w;
                }
            }
        }
        if let Some(size) = in_range(data.get("impact_size"), IMPACT_SIZE_RANGE) {
            out.impact_size = size;
        }
        if let Some(b) = data.get("scale_with_zoom").and_then(Value::as_bool) {
            out.scale_with_zoom = b;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_fallbacks() {
        let mut s = DrawStyle::default();
        if let Some(l) = s.line_mut("impact") {
            l.colour = "#123456".into();
            l.width = 5;
        }
        s.impact_size = 20;
        s.scale_with_zoom = false;
        assert_eq!(DrawStyle::from_json(Some(&s.to_json())), s);
        let bad = r##"{"lines": {"impact": {"colour": "red", "style": "wavy", "width": 99}}, "impact_size": 2}"##;
        assert_eq!(DrawStyle::from_json(Some(bad)), DrawStyle::default());
        assert_eq!(DrawStyle::from_json(Some("not json")), DrawStyle::default());
        // Python writes the same structure
        let py = r##"{"lines": {"group_box": {"colour": "group", "style": "dotted", "width": 3}}, "impact_size": 12, "scale_with_zoom": true}"##;
        let p = DrawStyle::from_json(Some(py));
        assert_eq!(
            p.line("group_box").map(|l| (l.style.as_str(), l.width)),
            Some(("dotted", 3))
        );
        assert_eq!(p.impact_size, 12);
    }
}
