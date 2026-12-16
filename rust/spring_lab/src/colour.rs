//! A global colour function from photo1 to photo2, fitted robustly to the mean colours of
//! the matched patches.
//!
//! Each particle's patch gives one sample `(m1, m2)`: its mean colour in photo1 and in
//! photo2 where the map puts it. Correct matches agree on one function; junk (occlusions,
//! mismatches) pairs random colours with random colours. So the fit starts from the
//! *mode* of the samples — correct matches form one tight peak, junk spreads thinly —
//! and is then refined by reweighted least squares with Tukey's biweight, which gives
//! samples beyond a cutoff of a few robust standard deviations no weight at all.
//!
//! Three models, per channel `ch`:
//! - [`Model::Offset`]: `c2 = c1 + b` (the patch score ignores exactly this);
//! - [`Model::Gain`]: `c2 = a c1` (exposure / white balance: a multiplication in linear
//!   light stays one in gamma-encoded values);
//! - [`Model::Affine`]: `c2 = a c1 + b`.

use crate::relax::Patch;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Model {
    Offset,
    Gain,
    Affine,
}

impl Model {
    pub const ALL: [Model; 3] = [Model::Offset, Model::Gain, Model::Affine];

    pub fn name(self) -> &'static str {
        match self {
            Model::Offset => "offset",
            Model::Gain => "gain",
            Model::Affine => "affine",
        }
    }
}

/// `c2[ch] = a[ch] c1[ch] + b[ch]`, colours in 0..1.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ColourFn {
    pub a: [f32; 3],
    pub b: [f32; 3],
}

impl ColourFn {
    pub const IDENTITY: ColourFn = ColourFn { a: [1.0; 3], b: [0.0; 3] };

    #[inline]
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        [self.a[0] * c[0] + self.b[0], self.a[1] * c[1] + self.b[1], self.a[2] * c[2] + self.b[2]]
    }

    /// E.g. `R2 = 1.032·R1 + 4.1`, with offsets in 0..255 levels.
    pub fn describe(&self) -> String {
        ["R", "G", "B"]
            .iter()
            .enumerate()
            .map(|(c, n)| format!("{n}2 = {:.3}·{n}1 {:+.1}", self.a[c], 255.0 * self.b[c]))
            .collect::<Vec<_>>()
            .join(",  ")
    }
}

/// One patch as a sample of the colour function.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub m1: [f32; 3],
    pub m2: [f32; 3],
    /// Prior weight: patches that match badly (high score) count less.
    pub w: f32,
}

/// The samples of the scored, unclipped `patches`. Weight `1 / (1 + e / median e)`:
/// a soft preference for patches that match well, before the robust fit decides.
pub fn samples(patches: &[Patch]) -> Vec<Sample> {
    let mut es: Vec<f32> = patches.iter().filter(|p| p.valid() && !p.clipped).map(|p| p.e).collect();
    if es.is_empty() {
        return Vec::new();
    }
    let k = es.len() / 2;
    let med = (*es.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1).max(1e-9);
    patches
        .iter()
        .filter(|p| p.valid() && !p.clipped)
        .map(|p| Sample { m1: p.m1, m2: p.m2, w: 1.0 / (1.0 + p.e / med) })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub model: Model,
    pub f: ColourFn,
    /// Robust standard deviation of one channel's residual (0..1).
    pub sigma: f32,
    /// Residual norm `|f(m1) - m2|` beyond which a sample is an outlier (0..1).
    pub cutoff: f32,
    /// Share of the samples within `cutoff`.
    pub inliers: f32,
    /// Samples the fit saw.
    pub n: usize,
}

#[inline]
fn norm3(r: [f32; 3]) -> f32 {
    (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt()
}

#[inline]
fn residual(f: &ColourFn, s: &Sample) -> f32 {
    let p = f.apply(s.m1);
    norm3([p[0] - s.m2[0], p[1] - s.m2[1], p[2] - s.m2[2]])
}

/// `|f(m1) - m2|` per patch (0..1), `NaN` where the patch has no score.
pub fn residuals(patches: &[Patch], f: &ColourFn) -> Vec<f32> {
    patches
        .iter()
        .map(|p| if p.valid() { residual(f, &Sample { m1: p.m1, m2: p.m2, w: 1.0 }) } else { f32::NAN })
        .collect()
}

/// Weighted least squares of `model` with weights `t`; `None` if no weight.
fn wls(s: &[Sample], t: &[f32], model: Model) -> Option<ColourFn> {
    let mut f = ColourFn::IDENTITY;
    for c in 0..3 {
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (s, &t) in s.iter().zip(t) {
            if t <= 0.0 {
                continue;
            }
            let (x, y, t) = (s.m1[c] as f64, s.m2[c] as f64, t as f64);
            sw += t;
            sx += t * x;
            sy += t * y;
            sxx += t * x * x;
            sxy += t * x * y;
        }
        if sw <= 0.0 {
            return None;
        }
        let offset = |f: &mut ColourFn| f.b[c] = ((sy - sx) / sw) as f32;
        match model {
            Model::Offset => offset(&mut f),
            Model::Gain => {
                if sxx > 1e-12 {
                    f.a[c] = (sxy / sxx) as f32;
                } else {
                    offset(&mut f);
                }
            }
            Model::Affine => {
                let var = sxx / sw - (sx / sw).powi(2);
                if var > 1e-6 {
                    let a = (sxy / sw - sx * sy / (sw * sw)) / var;
                    f.a[c] = a as f32;
                    f.b[c] = ((sy - a * sx) / sw) as f32;
                } else {
                    offset(&mut f);
                }
            }
        }
    }
    Some(f)
}

/// The peak of the weighted 3D distribution of `v` over `[lo, hi]³`: the highest bin of a
/// lightly smoothed 64³ histogram, refined by mean shift.
fn mode3(v: &[[f32; 3]], w: &[f32], lo: f32, hi: f32) -> Option<[f32; 3]> {
    const N: usize = 64;
    let bin = (hi - lo) / N as f32;
    let idx = |x: f32| ((x - lo) / bin).floor() as isize;
    let mut hist = vec![0.0f32; N * N * N];
    for (p, &w) in v.iter().zip(w) {
        let (i, j, k) = (idx(p[0]), idx(p[1]), idx(p[2]));
        let n = N as isize;
        if (0..n).contains(&i) && (0..n).contains(&j) && (0..n).contains(&k) {
            hist[(i as usize * N + j as usize) * N + k as usize] += w;
        }
    }
    // [1 2 1] along each axis.
    for stride in [N * N, N, 1] {
        let src = hist.clone();
        for i in 0..hist.len() {
            let pos = (i / stride) % N;
            let mut acc = 2.0 * src[i];
            if pos > 0 {
                acc += src[i - stride];
            }
            if pos + 1 < N {
                acc += src[i + stride];
            }
            hist[i] = acc;
        }
    }
    let (best, &peak) = hist.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if peak <= 0.0 {
        return None;
    }
    let mut c = [
        lo + ((best / (N * N)) as f32 + 0.5) * bin,
        lo + ((best / N % N) as f32 + 0.5) * bin,
        lo + ((best % N) as f32 + 0.5) * bin,
    ];
    // Mean shift with a Gaussian kernel of one bin, cut at three.
    let h2 = bin * bin;
    for _ in 0..30 {
        let (mut acc, mut sw) = ([0.0f64; 3], 0.0f64);
        for (p, &w) in v.iter().zip(w) {
            let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
            if d2 < 9.0 * h2 {
                let k = (w * (-0.5 * d2 / h2).exp()) as f64;
                for q in 0..3 {
                    acc[q] += k * p[q] as f64;
                }
                sw += k;
            }
        }
        if sw <= 0.0 {
            break;
        }
        let n = [(acc[0] / sw) as f32, (acc[1] / sw) as f32, (acc[2] / sw) as f32];
        let moved = norm3([n[0] - c[0], n[1] - c[1], n[2] - c[2]]);
        c = n;
        if moved < 1e-3 * bin {
            break;
        }
    }
    Some(c)
}

/// The starting function for the robust fit of `model`: the mode of the per-sample
/// offsets `m2 - m1` (offset), of the log ratios (gain), or whichever of the two explains
/// more samples within 8 levels (affine).
fn start(s: &[Sample], model: Model) -> Option<ColourFn> {
    let w: Vec<f32> = s.iter().map(|s| s.w).collect();
    let offset = || {
        let d: Vec<[f32; 3]> = s.iter().map(|s| [s.m2[0] - s.m1[0], s.m2[1] - s.m1[1], s.m2[2] - s.m1[2]]).collect();
        mode3(&d, &w, -1.0, 1.0).map(|b| ColourFn { a: [1.0; 3], b })
    };
    let gain = || {
        const EPS: f32 = 0.02;
        let l = |a: f32, b: f32| (b + EPS).ln() - (a + EPS).ln();
        let d: Vec<[f32; 3]> = s.iter().map(|s| [l(s.m1[0], s.m2[0]), l(s.m1[1], s.m2[1]), l(s.m1[2], s.m2[2])]).collect();
        mode3(&d, &w, -3.0, 3.0).map(|m| ColourFn { a: m.map(f32::exp), b: [0.0; 3] })
    };
    match model {
        Model::Offset => offset(),
        Model::Gain => gain(),
        Model::Affine => {
            let near = |f: &ColourFn| s.iter().filter(|s| residual(f, s) < 8.0 / 255.0).count();
            match (offset(), gain()) {
                (Some(o), Some(g)) => Some(if near(&g) > near(&o) { g } else { o }),
                (o, g) => o.or(g),
            }
        }
    }
}

/// Median of `v` (destroys its order); `None` if empty.
fn median(v: &mut [f32]) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    let k = v.len() / 2;
    Some(*v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1)
}

/// Ratio of the median of `|r|` to the per-channel σ for a 3D Gaussian residual.
const CHI3_MEDIAN: f32 = 1.538;
/// The outlier cutoff in per-channel σ: ~99% of a 3D Gaussian's residual norms fall below.
const CUTOFF_SIGMAS: f32 = 3.5;
/// The cutoff never falls below this (0..1 units: 1.5 levels), so near-perfect data does
/// not shrink it to nothing.
const MIN_CUTOFF: f32 = 1.5 / 255.0;

/// Robust (`robust`) or plain least-squares fit of `model` to `s`.
pub fn fit(s: &[Sample], model: Model, robust: bool) -> Option<Fit> {
    if s.is_empty() {
        return None;
    }
    let mut f = if robust {
        start(s, model)?
    } else {
        wls(s, &vec![1.0; s.len()], model)?
    };
    let mut cutoff = 24.0 / 255.0;
    let mut sigma = cutoff;
    let mut t = vec![0.0f32; s.len()];
    for it in 0..30 {
        let r: Vec<f32> = s.iter().map(|s| residual(&f, s)).collect();
        // Scale from the samples within the current cutoff (on the first pass, within a
        // wide window around the start).
        let mut near: Vec<f32> = r.iter().copied().filter(|&r| r < cutoff).collect();
        if near.len() < 3 {
            near = r.clone();
        }
        sigma = median(&mut near)? / CHI3_MEDIAN;
        cutoff = (CUTOFF_SIGMAS * sigma).max(MIN_CUTOFF);
        if !robust {
            break;
        }
        for k in 0..s.len() {
            let u = r[k] / cutoff;
            t[k] = if u < 1.0 { s[k].w * (1.0 - u * u).powi(2) } else { 0.0 };
        }
        let Some(nf) = wls(s, &t, model) else { break };
        let change = (0..3).map(|c| (nf.a[c] - f.a[c]).abs() + (nf.b[c] - f.b[c]).abs()).fold(0.0f32, f32::max);
        f = nf;
        if it > 2 && change < 1e-5 {
            break;
        }
    }
    let inl = s.iter().filter(|x| residual(&f, x) < cutoff).count();
    Some(Fit { model, f, sigma, cutoff, inliers: inl as f32 / s.len() as f32, n: s.len() })
}
