//! The photo canvas of the Analyse tab: drawing, tools, zoom and pan (ui.py `redraw`,
//! `on_click`, `_pan_*`, `_ctrl_zoom`, `_on_wheel`, `_draw_scale_rubber`, `_on_motion`).

use eframe::egui::{
    self, Align2, Color32, CursorIcon, FontId, Key, PointerButton, Pos2, Rect, Sense, Stroke, Ui,
    pos2, vec2,
};
use impact_core::stats::to_unit;

use crate::app::{App, Mode, Photo};
use crate::draw;
use crate::view::ZOOM_STEP;

pub fn canvas(app: &mut App, ui: &mut Ui) {
    let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
    let rect = resp.rect;
    painter.rect_filled(rect, 0.0, Color32::from_gray(0x33));
    let Some(size) = app.photo.as_ref().map(Photo::size) else {
        return;
    };
    app.view
        .update((f64::from(rect.width()), f64::from(rect.height())), size);
    let origin = rect.min;
    let rel = |p: Pos2| (f64::from(p.x - origin.x), f64::from(p.y - origin.y));
    let hover = resp.hover_pos().map(rel);
    app.cursor = hover;

    // --- input
    let (mods, scroll) = ui.input(|i| (i.modifiers, i.smooth_scroll_delta.y));
    // keys only when no text field has the keyboard (typing "10" must not zoom)
    let keys = !ui.ctx().egui_wants_keyboard_input();
    if resp.hovered() {
        if scroll != 0.0 {
            app.view
                .zoom_at(ZOOM_STEP.powf(f64::from(scroll) / 50.0), hover, size);
        }
        let key = |k: &[Key]| keys && ui.input(|i| k.iter().any(|k| i.key_pressed(*k)));
        if key(&[Key::Plus, Key::Equals]) {
            app.view.zoom_at(ZOOM_STEP, None, size);
        }
        if key(&[Key::Minus]) {
            app.view.zoom_at(1.0 / ZOOM_STEP, None, size);
        }
        if key(&[Key::Num0, Key::Home]) {
            app.view.reset();
        }
    }
    let at = resp.interact_pointer_pos().map(rel);
    if resp.clicked_by(PointerButton::Primary) {
        if mods.ctrl {
            // Ctrl+click zooms at the cursor whatever tool is active
            let f = if mods.shift {
                ZOOM_STEP.powi(-2)
            } else {
                ZOOM_STEP.powi(2)
            };
            app.view.zoom_at(f, at, size);
        } else if let Some((vx, vy)) = at {
            let (x, y) = app.view.to_image(vx, vy);
            app.on_click(x, y);
        }
    }
    if resp.clicked_by(PointerButton::Secondary) && mods.ctrl {
        app.view.zoom_at(ZOOM_STEP.powi(-2), at, size);
    }
    // pan: right or middle drag always, left drag when no tool is active
    let panning = resp.dragged_by(PointerButton::Secondary)
        || resp.dragged_by(PointerButton::Middle)
        || (resp.dragged_by(PointerButton::Primary) && app.mode.is_none() && !mods.ctrl);
    if panning {
        let d = resp.drag_delta();
        app.view.off.0 += f64::from(d.x);
        app.view.off.1 += f64::from(d.y);
        app.view.clamp(size);
    }
    ui.ctx().set_cursor_icon(if panning {
        CursorIcon::Grabbing
    } else if resp.hovered() {
        CursorIcon::Crosshair
    } else {
        CursorIcon::Default
    });

    // --- drawing
    let v = app.view;
    let screen = |x: f64, y: f64| {
        let (vx, vy) = v.to_view(x, y);
        pos2(origin.x + vx as f32, origin.y + vy as f32)
    };
    let s = v.scale as f32;
    let img_rect =
        Rect::from_min_size(screen(0.0, 0.0), vec2(size.0 as f32 * s, size.1 as f32 * s));
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    if let Some(t) = app.photo.as_ref().and_then(|p| p.texture.as_ref()) {
        painter.image(t.id(), img_rect, uv, Color32::WHITE);
    }
    if app.show_backing
        && let Some(t) = &app.backing_tex
    {
        painter.image(t.id(), img_rect, uv, Color32::WHITE);
    }
    if let Some(d) = app
        .disc
        .filter(|_| !app.groups.iter().any(|g| g.circle.is_some()))
    {
        draw::circle(
            &painter,
            screen(d.cx, d.cy),
            d.r as f32 * s,
            Color32::GREEN,
            1.0,
            "dashed",
        );
    }
    for &(x, y) in &app.scale_points {
        painter.circle_stroke(screen(x, y), 4.0, Stroke::new(2.0, Color32::YELLOW));
    }
    if let [a, b] = app.scale_points[..] {
        painter.line_segment(
            [screen(a.0, a.1), screen(b.0, b.1)],
            Stroke::new(2.0, Color32::YELLOW),
        );
    }
    let r = app.style.impact_radius(v.zoom) as f32;
    let mut order: Vec<usize> = (0..app.groups.len())
        .filter(|g| Some(*g) != app.cur_group)
        .collect();
    order.extend(app.cur_group.filter(|g| *g < app.groups.len())); // selected group last, on top
    for gi in order {
        let g = &app.groups[gi];
        let target = g.circle.map(|(cx, cy, cr)| (screen(cx, cy), cr as f32 * s));
        let pts: Vec<(Pos2, bool)> = app
            .impacts
            .iter()
            .filter(|i| i.group == gi)
            .map(|i| (screen(i.x, i.y), i.manual))
            .collect();
        draw::group_overlay(
            &painter,
            &app.style,
            gi,
            &g.label,
            target,
            &pts,
            Some(gi) == app.cur_group,
            r,
        );
    }
    let Some(cur) = resp.hover_pos() else { return };
    // while measuring the scale: a line from the first point to the cursor, with its length
    if let (Some(Mode::Scale), [(x0, y0)]) = (app.mode, &app.scale_points[..]) {
        let p0 = screen(*x0, *y0);
        let (ix, iy) = v.to_image(f64::from(cur.x - origin.x), f64::from(cur.y - origin.y));
        let px = (ix - x0).hypot(iy - y0);
        let mut text = format!("{px:.0} px");
        if let Some(k) = app.px_per_mm {
            text += &format!("  ≈ {:.2} {}", to_unit(px / k, &app.unit), app.unit);
        }
        painter.line_segment([p0, cur], Stroke::new(4.0, Color32::BLACK));
        draw::path(
            &painter,
            vec![p0, cur],
            false,
            Color32::YELLOW,
            2.0,
            "dashed",
        );
        let right = cur.x + 180.0 < rect.max.x;
        let at = pos2(
            if right { cur.x + 14.0 } else { cur.x - 14.0 },
            if cur.y - origin.y > 24.0 {
                cur.y - 14.0
            } else {
                cur.y + 14.0
            },
        );
        let align = if right {
            Align2::LEFT_CENTER
        } else {
            Align2::RIGHT_CENTER
        };
        let galley = painter.layout_no_wrap(text, FontId::proportional(14.0), Color32::YELLOW);
        let box_ = align.anchor_size(at, galley.size()).expand2(vec2(4.0, 2.0));
        painter.rect(
            box_,
            0.0,
            Color32::BLACK,
            Stroke::new(1.0, Color32::YELLOW),
            egui::StrokeKind::Middle,
        );
        painter.galley(box_.min + vec2(4.0, 2.0), galley, Color32::YELLOW);
    }
    if app.mode == Some(Mode::Backing) {
        painter.circle_stroke(
            cur,
            app.brush_r as f32,
            Stroke::new(2.0, Color32::from_rgb(255, 0, 255)),
        );
    }
}
