//! Zoom and pan of the photo on the canvas (docs/TECHNICAL.md §5 "Zoom and pan").
//! `zoom` is relative to "fit to canvas"; `scale` = screen px per image px; `off` is the
//! canvas position of image pixel (0, 0).

pub const ZOOM_STEP: f64 = 1.25;
pub const ZOOM_MAX: f64 = 40.0;

#[derive(Debug, Clone, Copy)]
pub struct View {
    pub zoom: f64,
    pub scale: f64,
    pub off: (f64, f64),
    /// canvas size the offset was computed for (None: not laid out yet)
    pub size: Option<(f64, f64)>,
    /// last known canvas size, for actions outside the canvas (zoom buttons)
    pub canvas: (f64, f64),
}

impl Default for View {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            scale: 1.0,
            off: (0.0, 0.0),
            size: None,
            canvas: (800.0, 600.0),
        }
    }
}

impl View {
    pub fn reset(&mut self) {
        self.zoom = 1.0;
        self.size = None;
    }

    pub fn to_view(self, x: f64, y: f64) -> (f64, f64) {
        (x * self.scale + self.off.0, y * self.scale + self.off.1)
    }

    pub fn to_image(self, vx: f64, vy: f64) -> (f64, f64) {
        (
            (vx - self.off.0) / self.scale,
            (vy - self.off.1) / self.scale,
        )
    }

    /// Centre the image on an axis where it is smaller than the canvas; elsewhere keep the
    /// canvas covered (no panning past the image edge).
    pub fn clamp(&mut self, (iw, ih): (f64, f64)) {
        let (cw, ch) = self.canvas;
        let axis = |off: f64, shown: f64, size: f64| {
            if shown <= size {
                (size - shown) / 2.0
            } else {
                off.max(size - shown).min(0.0)
            }
        };
        self.off = (
            axis(self.off.0, iw * self.scale, cw),
            axis(self.off.1, ih * self.scale, ch),
        );
    }

    /// Recompute scale / offset for the canvas size and zoom; after a resize the image
    /// point at the canvas centre stays there.
    pub fn update(&mut self, canvas: (f64, f64), img: (f64, f64)) {
        self.canvas = (canvas.0.max(10.0), canvas.1.max(10.0));
        let (cw, ch) = self.canvas;
        let scale = (cw / img.0).min(ch / img.1) * self.zoom;
        match self.size {
            None => self.off = (0.0, 0.0),
            Some(old) if old != self.canvas => {
                let (px, py) = self.to_image(old.0 / 2.0, old.1 / 2.0);
                self.off = (cw / 2.0 - px * scale, ch / 2.0 - py * scale);
            }
            Some(_) => {}
        }
        self.scale = scale;
        self.size = Some(self.canvas);
        self.clamp(img);
    }

    /// Multiply the zoom by `factor`, keeping the image point under `at` (canvas
    /// coordinates, default the centre) in place.
    pub fn zoom_at(&mut self, factor: f64, at: Option<(f64, f64)>, img: (f64, f64)) {
        self.update(self.canvas, img);
        let (vx, vy) = at.unwrap_or((self.canvas.0 / 2.0, self.canvas.1 / 2.0));
        let zoom = (self.zoom * factor).clamp(1.0, ZOOM_MAX);
        if zoom == self.zoom {
            return;
        }
        let (px, py) = self.to_image(vx, vy);
        self.scale *= zoom / self.zoom;
        self.zoom = zoom;
        self.off = (vx - px * self.scale, vy - py * self.scale);
        self.clamp(img);
    }

    /// Zoom so that the image rectangle fills the canvas, centred.
    pub fn zoom_to_box(&mut self, (x0, y0, x1, y1): (f64, f64, f64, f64), img: (f64, f64)) {
        let (cw, ch) = self.canvas;
        let fit = (cw / img.0).min(ch / img.1);
        let want = (cw / (x1 - x0).max(1.0)).min(ch / (y1 - y0).max(1.0));
        self.zoom = (want / fit).clamp(1.0, ZOOM_MAX);
        self.scale = fit * self.zoom;
        self.off = (
            cw / 2.0 - (x0 + x1) / 2.0 * self.scale,
            ch / 2.0 - (y0 + y1) / 2.0 * self.scale,
        );
        self.size = Some(self.canvas);
        self.clamp(img);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_keeps_the_point_under_the_cursor() {
        let img = (1000.0, 1000.0);
        let mut v = View::default();
        v.update((500.0, 500.0), img);
        assert_eq!((v.scale, v.off), (0.5, (0.0, 0.0)));
        let before = v.to_image(100.0, 200.0);
        v.zoom_at(2.0, Some((100.0, 200.0)), img);
        let after = v.to_image(100.0, 200.0);
        assert!((before.0 - after.0).abs() < 1e-9 && (before.1 - after.1).abs() < 1e-9);
        v.zoom_at(0.01, None, img);
        assert_eq!(v.zoom, 1.0);
        v.zoom_to_box((0.0, 0.0, 100.0, 100.0), img);
        assert_eq!(v.zoom, 10.0);
        assert_eq!(v.off, (0.0, 0.0)); // clamped at the image corner
    }
}
