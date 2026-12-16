//! Per-pixel accuracy of a forward map against dense ground truth, at source resolution.

use pixelmap::DensePhotoMap;

use crate::datasets::Pair;

/// Error statistics over some set of pixels.
#[derive(Clone, Copy, Default, Debug)]
pub struct Acc {
    /// Pixels in the set.
    pub n: u64,
    /// Of those, answered.
    pub answered: u64,
    pub sum_epe: f64,
    pub pck1: u64,
    pub pck3: u64,
    /// KITTI outliers among the answered: > 3 px and > 5% of the true flow.
    pub fl: u64,
}

impl Acc {
    fn push(&mut self, err: Option<f32>, gt_len: f32) {
        self.n += 1;
        if let Some(e) = err {
            self.answered += 1;
            self.sum_epe += e as f64;
            self.pck1 += (e < 1.0) as u64;
            self.pck3 += (e < 3.0) as u64;
            self.fl += (e > 3.0 && e > 0.05 * gt_len) as u64;
        }
    }

    pub fn merge(&mut self, o: &Acc) {
        self.n += o.n;
        self.answered += o.answered;
        self.sum_epe += o.sum_epe;
        self.pck1 += o.pck1;
        self.pck3 += o.pck3;
        self.fl += o.fl;
    }

    pub fn coverage(&self) -> f64 {
        pct(self.answered, self.n)
    }
    /// Mean error over the answered pixels.
    pub fn epe(&self) -> f64 {
        self.sum_epe / self.answered.max(1) as f64
    }
    /// Share of *all* pixels in the set within 1 px (unanswered count as misses).
    pub fn pck1(&self) -> f64 {
        pct(self.pck1, self.n)
    }
    pub fn pck3(&self) -> f64 {
        pct(self.pck3, self.n)
    }
    /// Outlier share among the answered.
    pub fn fl(&self) -> f64 {
        pct(self.fl, self.answered)
    }
}

fn pct(a: u64, b: u64) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

/// The sets one method is scored over.
#[derive(Clone, Copy, Default, Debug)]
pub struct Report {
    /// Pixels the baseline (pixelmap, fill off) answers: accuracy at equal coverage.
    pub base: Acc,
    /// Every pixel with ground truth.
    pub all: Acc,
    /// The least-textured fifth of the pixels with ground truth (per image).
    pub flat: Acc,
    /// Pixels the dataset marks occluded.
    pub occ: Acc,
    /// Pixels pixelmap's plain fill answers and its unfilled map does not: the fill.
    pub fill: Acc,
}

impl Report {
    pub fn merge(&mut self, o: &Report) {
        self.base.merge(&o.base);
        self.all.merge(&o.all);
        self.flat.merge(&o.flat);
        self.occ.merge(&o.occ);
        self.fill.merge(&o.fill);
    }
}

/// The error of `map` at every source pixel (`None`: unanswered or no ground truth).
pub fn errors(pair: &Pair, map: &DensePhotoMap) -> Vec<Option<f32>> {
    let (w, h) = (pair.width, pair.height);
    let scale = map.dimensions().0 as f32 / pair.img1.width() as f32;
    let mut out = vec![None; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !pair.valid[i] {
                continue;
            }
            if let Some((mx, my)) = map.lookup(x as f32 * scale, y as f32 * scale) {
                let g = pair.gt[i];
                out[i] = Some((mx / scale - (x as f32 + g[0])).hypot(my / scale - (y as f32 + g[1])));
            }
        }
    }
    out
}

/// Marks the least-textured `share` of the pixels with ground truth: mean squared
/// luminance gradient over a 9x9 box of photo1.
pub fn flat_mask(pair: &Pair, share: f32) -> Vec<bool> {
    let (w, h) = (pair.width, pair.height);
    let (pw, ph) = (pair.img1.width(), pair.img1.height());
    let raw = pair.img1.as_rgba();
    let lum = |x: usize, y: usize| -> f32 {
        let x = x.min(pw - 1);
        let y = y.min(ph - 1);
        let p = &raw[(y * pw + x) * 4..];
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    let mut g2 = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let gx = lum(x + 1, y) - lum(x.saturating_sub(1), y);
            let gy = lum(x, y + 1) - lum(x, y.saturating_sub(1));
            g2[y * w + x] = gx * gx + gy * gy;
        }
    }
    // Box mean via an integral image.
    let mut integ = vec![0.0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0.0f64;
        for x in 0..w {
            row += g2[y * w + x] as f64;
            integ[(y + 1) * (w + 1) + x + 1] = integ[y * (w + 1) + x + 1] + row;
        }
    }
    let r = 4usize;
    let mut tex = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, y0, x1, y1) = (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(w), (y + r + 1).min(h));
            let s = integ[y1 * (w + 1) + x1] - integ[y0 * (w + 1) + x1] - integ[y1 * (w + 1) + x0] + integ[y0 * (w + 1) + x0];
            tex[y * w + x] = (s / ((x1 - x0) * (y1 - y0)) as f64) as f32;
        }
    }
    let mut vals: Vec<f32> = (0..w * h).filter(|&i| pair.valid[i]).map(|i| tex[i]).collect();
    if vals.is_empty() {
        return vec![false; w * h];
    }
    let k = ((vals.len() as f32 * share) as usize).min(vals.len() - 1);
    let thr = *vals.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1;
    (0..w * h).map(|i| pair.valid[i] && tex[i] <= thr).collect()
}

/// Scores `errs` over the sets of [`Report`]; `base` marks the baseline's answers.
pub fn report(pair: &Pair, errs: &[Option<f32>], base: &[Option<f32>], plain: &[Option<f32>], flat: &[bool]) -> Report {
    let mut r = Report::default();
    for i in 0..pair.width * pair.height {
        if !pair.valid[i] {
            continue;
        }
        let g = pair.gt[i];
        let gl = g[0].hypot(g[1]);
        r.all.push(errs[i], gl);
        if base[i].is_some() {
            r.base.push(errs[i], gl);
        } else if plain[i].is_some() {
            r.fill.push(errs[i], gl);
        }
        if flat[i] {
            r.flat.push(errs[i], gl);
        }
        if pair.noc.as_ref().is_some_and(|n| !n[i]) {
            r.occ.push(errs[i], gl);
        }
    }
    r
}
