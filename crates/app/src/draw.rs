//! Drawing of impacts and groups with the user's `DrawStyle`, shared by the photo canvas
//! and the preview of the Parameters tab (`_draw_group_overlay` in ui.py).

use eframe::egui::{Align2, Color32, FontId, Painter, Pos2, Shape, Stroke, pos2};
use impact_core::drawstyle::{DrawStyle, GROUP_COLOUR, GROUP_COLOURS, parse_hex};

/// screen px between a group's box and its name
pub const GROUP_LABEL_GAP: f32 = 10.0;

pub fn hex(c: &str) -> Color32 {
    parse_hex(c).map_or(Color32::WHITE, |[r, g, b]| Color32::from_rgb(r, g, b))
}

pub fn group_colour(index: usize) -> Color32 {
    hex(GROUP_COLOURS[index % GROUP_COLOURS.len()])
}

/// Colour, width and line style of a drawing element.
fn line(style: &DrawStyle, key: &str, gi: usize) -> (Color32, f32, String) {
    match style.line(key) {
        Some(l) => {
            let c = if l.colour == GROUP_COLOUR {
                group_colour(gi)
            } else {
                hex(&l.colour)
            };
            (c, l.width as f32, l.style.clone())
        }
        None => (Color32::YELLOW, 2.0, "solid".into()),
    }
}

/// A polyline in a line style; dash lengths grow with the width, like Tk's dash strings.
pub fn path(
    p: &Painter,
    mut pts: Vec<Pos2>,
    closed: bool,
    colour: Color32,
    width: f32,
    style: &str,
) {
    let stroke = Stroke::new(width, colour);
    let (dashes, gaps): (Vec<f32>, Vec<f32>) = match style {
        "dashed" => (vec![3.0 * width + 3.0], vec![2.0 * width + 2.0]),
        "dotted" => (vec![width.max(1.5)], vec![2.0 * width]),
        "dash-dot" => (
            vec![3.0 * width + 3.0, width.max(1.5)],
            vec![2.0 * width + 2.0, 2.0 * width + 2.0],
        ),
        _ => {
            p.add(if closed {
                Shape::closed_line(pts, stroke)
            } else {
                Shape::line(pts, stroke)
            });
            return;
        }
    };
    if closed && let Some(&first) = pts.first() {
        pts.push(first);
    }
    p.extend(Shape::dashed_line_with_offset(
        &pts, stroke, &dashes, &gaps, 0.0,
    ));
}

pub fn circle(p: &Painter, c: Pos2, r: f32, colour: Color32, width: f32, style: &str) {
    if style == "solid" {
        p.circle_stroke(c, r, Stroke::new(width, colour));
        return;
    }
    let n = (r * 0.6).clamp(24.0, 360.0) as usize;
    let pts = (0..n)
        .map(|i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            pos2(c.x + r * a.cos(), c.y + r * a.sin())
        })
        .collect();
    path(p, pts, true, colour, width, style);
}

/// One group in canvas coordinates: target circle, impacts (radius r) numbered within the
/// group, box around them with the centre cross, and the group name above the box's
/// top-left corner. The box of a single shot is its circle; a group without shots is
/// labelled at the box of its target circle.
#[allow(clippy::too_many_arguments)]
pub fn group_overlay(
    p: &Painter,
    style: &DrawStyle,
    gi: usize,
    label: &str,
    target: Option<(Pos2, f32)>,
    pts: &[(Pos2, bool)],
    selected: bool,
    r: f32,
) {
    let (col, w, ls) = line(
        style,
        if selected {
            "selected_circle"
        } else {
            "group_circle"
        },
        gi,
    );
    let (bcol, bw, bls) = line(
        style,
        if selected {
            "selected_box"
        } else {
            "group_box"
        },
        gi,
    );
    if let Some((c, rr)) = target {
        circle(p, c, rr, col, w, &ls);
    }
    let (x0, y0) = pts.iter().fold((f32::MAX, f32::MAX), |(a, b), (q, _)| {
        (a.min(q.x), b.min(q.y))
    });
    if pts.len() > 1 {
        let (x1, y1) = pts.iter().fold((f32::MIN, f32::MIN), |(a, b), (q, _)| {
            (a.max(q.x), b.max(q.y))
        });
        let corners = vec![
            pos2(x0 - r, y0 - r),
            pos2(x1 + r, y0 - r),
            pos2(x1 + r, y1 + r),
            pos2(x0 - r, y1 + r),
        ];
        path(p, corners, true, bcol, bw, &bls);
        let n = pts.len() as f32;
        let c = pos2(
            pts.iter().map(|q| q.0.x).sum::<f32>() / n,
            pts.iter().map(|q| q.0.y).sum::<f32>() / n,
        );
        let cross = Stroke::new(bw.max(2.0), bcol);
        p.line_segment([pos2(c.x - 8.0, c.y), pos2(c.x + 8.0, c.y)], cross);
        p.line_segment([pos2(c.x, c.y - 8.0), pos2(c.x, c.y + 8.0)], cross);
    }
    let corner = if !pts.is_empty() {
        Some((pos2(x0 - r, y0 - r), bcol))
    } else {
        target.map(|(c, rr)| (pos2(c.x - rr, c.y - rr), col))
    };
    if let Some((at, lcol)) = corner {
        let size = if selected { 15.0 } else { 14.0 };
        p.text(
            pos2(at.x, at.y - GROUP_LABEL_GAP),
            Align2::LEFT_BOTTOM,
            label,
            FontId::proportional(size),
            lcol,
        );
    }
    for (k, (q, manual)) in pts.iter().enumerate() {
        let (icol, iw, ils) = line(style, if *manual { "impact_manual" } else { "impact" }, gi);
        circle(p, *q, r, icol, iw, &ils);
        p.text(
            pos2(q.x, q.y - r - 7.0),
            Align2::CENTER_CENTER,
            (k + 1).to_string(),
            FontId::proportional(12.0),
            icol,
        );
    }
}
