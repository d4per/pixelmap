//! The morph: every pixel of photo1 is a point, drawn at `p + t (m(p) - p)` where `m` is
//! the map, in photo1's colour (or cross-faded towards photo2's colour at `m(p)`).

use eframe::egui::{Color32, ColorImage};
use pixelmap::DensePhotoMap;
use rayon::prelude::*;
use spring_lab::colour::ColourFn;

pub struct Morph {
    pub w: usize,
    pub h: usize,
    rgba1: Vec<u8>,
    rgba2: Vec<u8>,
    w2: usize,
    h2: usize,
    /// Where each photo1 pixel lands in photo2, `NaN` where the map has no answer.
    targets: Vec<[f32; 2]>,
    /// Share of photo1's pixels with an answer.
    pub coverage: f32,
}

impl Morph {
    /// Looks up `map` at every pixel of its (working-resolution) photo1.
    pub fn new(map: &DensePhotoMap) -> Self {
        let (p1, p2) = (map.photo1(), map.photo2());
        let (w, h) = (p1.width(), p1.height());
        let targets: Vec<[f32; 2]> = (0..w * h)
            .into_par_iter()
            .map(|i| match map.lookup((i % w) as f32, (i / w) as f32) {
                Some((x, y)) => [x, y],
                None => [f32::NAN; 2],
            })
            .collect();
        let answered = targets.iter().filter(|t| t[0].is_finite()).count();
        Morph {
            w,
            h,
            rgba1: p1.as_rgba().to_vec(),
            rgba2: p2.as_rgba().to_vec(),
            w2: p2.width(),
            h2: p2.height(),
            coverage: answered as f32 / (w * h).max(1) as f32,
            targets,
        }
    }

    /// The frame at `t` (0: photo1's layout, 1: every point at its match in photo2).
    /// `blend` cross-fades each point's colour to photo2's at its match; `point` is the
    /// side of the square each point is drawn as.
    ///
    /// `fill_gaps` draws each point as the box reaching to where its right and lower
    /// neighbours land (up to `MAX_FILL` px), so a stretched region shows no background
    /// between its points.
    ///
    /// `correct` moves each point's colour from `c` towards `f(c)` as `t` goes to 1: photo1
    /// arrives in photo2's colours as far as the colour function `f` predicts them.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        t: f32,
        blend: bool,
        point: usize,
        fill_gaps: bool,
        background: Color32,
        correct: Option<&ColourFn>,
    ) -> ColorImage {
        self.splat(t, point, fill_gaps, background, None, |i, tx, ty| {
            let c = &self.rgba1[i * 4..i * 4 + 3];
            let mut col = [c[0], c[1], c[2]];
            if let Some(f) = correct {
                let p = f.apply([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]);
                for k in 0..3 {
                    let v = c[k] as f32 + t * (255.0 * p[k] - c[k] as f32);
                    col[k] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
            if blend {
                let (sx, sy) = (tx.round(), ty.round());
                if sx >= 0.0 && sy >= 0.0 && (sx as usize) < self.w2 && (sy as usize) < self.h2 {
                    let j = (sy as usize * self.w2 + sx as usize) * 4;
                    for k in 0..3 {
                        col[k] = (col[k] as f32 + t * (self.rgba2[j + k] as f32 - col[k] as f32)).round() as u8;
                    }
                }
            }
            Color32::from_rgb(col[0], col[1], col[2])
        })
    }

    /// Like [`render`](Self::render), but every answered photo1 pixel `i` drawn in
    /// `colour(i)`; with `ids`, also which pixel is drawn where (`u32::MAX`: none).
    pub fn render_with(
        &self,
        t: f32,
        point: usize,
        fill_gaps: bool,
        background: Color32,
        ids: Option<&mut Vec<u32>>,
        colour: impl Fn(usize) -> Color32,
    ) -> ColorImage {
        self.splat(t, point, fill_gaps, background, ids, |i, _, _| colour(i))
    }

    fn splat(
        &self,
        t: f32,
        point: usize,
        fill_gaps: bool,
        background: Color32,
        mut ids: Option<&mut Vec<u32>>,
        colour: impl Fn(usize, f32, f32) -> Color32,
    ) -> ColorImage {
        const MAX_FILL: f32 = 6.0;
        let (w, h) = (self.w, self.h);
        let mut px = vec![background; w * h];
        if let Some(ids) = ids.as_deref_mut() {
            ids.clear();
            ids.resize(w * h, u32::MAX);
        }
        let point = point.max(1) as i32;
        let half = (point - 1) / 2;
        let at = |x: usize, y: usize| -> Option<(f32, f32)> {
            let [tx, ty] = self.targets[y * w + x];
            tx.is_finite().then(|| (x as f32 + t * (tx - x as f32), y as f32 + t * (ty - y as f32)))
        };
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let [tx, ty] = self.targets[i];
                if !tx.is_finite() {
                    continue;
                }
                let qx = x as f32 + t * (tx - x as f32);
                let qy = y as f32 + t * (ty - y as f32);
                // The square of side `point` around the point, or with `fill_gaps` the box
                // up to its right/lower/diagonal neighbours if that is larger.
                let (mut x0, mut y0) = (qx.round() as i32 - half, qy.round() as i32 - half);
                let (mut x1, mut y1) = (x0 + point - 1, y0 + point - 1);
                if fill_gaps && x + 1 < w && y + 1 < h {
                    if let (Some(r), Some(d), Some(rd)) = (at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)) {
                        let (mnx, mxx) = (qx.min(r.0).min(d.0).min(rd.0), qx.max(r.0).max(d.0).max(rd.0));
                        let (mny, mxy) = (qy.min(r.1).min(d.1).min(rd.1), qy.max(r.1).max(d.1).max(rd.1));
                        if mxx - mnx <= MAX_FILL && mxy - mny <= MAX_FILL {
                            x0 = x0.min(mnx.round() as i32);
                            y0 = y0.min(mny.round() as i32);
                            x1 = x1.max(mxx.round() as i32 - 1);
                            y1 = y1.max(mxy.round() as i32 - 1);
                        }
                    }
                }
                let c = colour(i, tx, ty);
                for yy in y0.max(0)..=y1.min(h as i32 - 1) {
                    for xx in x0.max(0)..=x1.min(w as i32 - 1) {
                        let k = yy as usize * w + xx as usize;
                        px[k] = c;
                        if let Some(ids) = ids.as_deref_mut() {
                            ids[k] = i as u32;
                        }
                    }
                }
            }
        }
        ColorImage::new([w, h], px)
    }

    /// Photo1's colour at pixel `i` and photo2's (bilinear) at its match, both 0..1, and
    /// whether either is (nearly) clipped; `None` where the map has no answer or the match
    /// lies outside photo2.
    pub fn pixel_pair(&self, i: usize) -> Option<([f32; 3], [f32; 3], bool)> {
        let [tx, ty] = self.targets[i];
        if !(tx >= 0.0 && ty >= 0.0) {
            return None;
        }
        let (x0, y0) = (tx as usize, ty as usize);
        if x0 + 1 >= self.w2 || y0 + 1 >= self.h2 {
            return None;
        }
        let (fx, fy) = (tx - x0 as f32, ty - y0 as f32);
        let j = (y0 * self.w2 + x0) * 4;
        let r2 = self.w2 * 4;
        let mut c2 = [0.0f32; 3];
        for k in 0..3 {
            let v = |o: usize| self.rgba2[j + o + k] as f32;
            let top = v(0) + (v(4) - v(0)) * fx;
            let bot = v(r2) + (v(r2 + 4) - v(r2)) * fx;
            c2[k] = (top + (bot - top) * fy) / 255.0;
        }
        let c = &self.rgba1[i * 4..i * 4 + 3];
        let c1 = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0];
        let clip = |v: f32| !(0.01..0.98).contains(&v);
        let clipped = c1.iter().chain(&c2).any(|&v| clip(v));
        Some((c1, c2, clipped))
    }

    /// [`pixel_pair`](Self::pixel_pair) for every photo1 pixel.
    pub fn pixel_pairs(&self) -> Vec<Option<([f32; 3], [f32; 3], bool)>> {
        (0..self.w * self.h).into_par_iter().map(|i| self.pixel_pair(i)).collect()
    }
}
