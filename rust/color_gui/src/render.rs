//! Turning per-patch colour differences into pictures.
//!
//! A patch's difference `d = (dR, dG, dB)` (photo 2 minus photo 1, in levels) is split
//! the way the eye splits it:
//!
//! - **brightness** `dL = (dR + dG + dB) / 3`, the part that is the same in every channel:
//!   shading, exposure;
//! - **tint** `d - dL`, what is left: a shift in hue, such as white balance or coloured
//!   light. It sums to zero, so it lives in a plane, and the "scope" plots that plane
//!   the way a video vectorscope does: direction is hue, distance from the centre is
//!   strength.

use eframe::egui::{Color32, ColorImage};
use pixelmap::{PatchColour, PatchColours};

/// What each patch is painted with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum View {
    /// The difference as a colour on mid grey: `128 + 127 d / scale` per channel.
    Delta,
    /// `dL` on a blue (darker in photo 2), grey, red (brighter) scale.
    Brightness,
    /// `d - dL` on mid grey: hue shows which way the colour moved, saturation how far.
    Tint,
    /// One channel's difference on the blue-grey-red scale.
    Channel(usize),
    /// `|d|` on a black-to-yellow scale.
    Magnitude,
    /// What the mean difference does not explain: `sqrt(score / 3)`, the patch's
    /// leftover per-channel spread, black to yellow.
    Residual,
    /// Each cell split along its diagonal: photo 1's mean colour top left, photo 2's
    /// bottom right.
    Swatches,
}

impl View {
    pub const ALL: [View; 9] = [
        View::Delta,
        View::Brightness,
        View::Tint,
        View::Channel(0),
        View::Channel(1),
        View::Channel(2),
        View::Magnitude,
        View::Residual,
        View::Swatches,
    ];

    pub fn label(self) -> &'static str {
        match self {
            View::Delta => "Δ as colour (grey = same)",
            View::Brightness => "Brightness ΔL",
            View::Tint => "Tint (Δ − ΔL)",
            View::Channel(0) => "ΔR",
            View::Channel(1) => "ΔG",
            View::Channel(_) => "ΔB",
            View::Magnitude => "|Δ|",
            View::Residual => "Residual σ (score)",
            View::Swatches => "Mean colours (split per cell)",
        }
    }

    /// A file-name friendly tag.
    pub fn tag(self) -> &'static str {
        match self {
            View::Delta => "delta",
            View::Brightness => "brightness",
            View::Tint => "tint",
            View::Channel(0) => "dr",
            View::Channel(1) => "dg",
            View::Channel(_) => "db",
            View::Magnitude => "magnitude",
            View::Residual => "residual",
            View::Swatches => "swatches",
        }
    }

    /// Whether `scale` means anything to this view.
    pub fn scaled(self) -> bool {
        self != View::Swatches
    }

    /// Texels per cell: one, except for the swatches, which need room for a diagonal.
    pub fn texels_per_cell(self, grid_width: usize) -> usize {
        match self {
            View::Swatches => (8192 / grid_width.max(1)).clamp(1, 8),
            _ => 1,
        }
    }
}

pub fn brightness(d: [f32; 3]) -> f32 {
    (d[0] + d[1] + d[2]) / 3.0
}

pub fn tint(d: [f32; 3]) -> [f32; 3] {
    let l = brightness(d);
    [d[0] - l, d[1] - l, d[2] - l]
}

pub fn norm(d: [f32; 3]) -> f32 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The tint plane's coordinates: an orthonormal basis of the plane `r + g + b = 0`, with
/// +R at 30°, +G at 150° and +B at 270°.
pub fn tint_uv(d: [f32; 3]) -> (f32, f32) {
    let u = (d[0] - d[1]) / std::f32::consts::SQRT_2;
    let v = (d[0] + d[1] - 2.0 * d[2]) / 6f32.sqrt();
    (u, v)
}

/// The inverse of [`tint_uv`].
pub fn uv_tint(u: f32, v: f32) -> [f32; 3] {
    let (a, b) = (u / std::f32::consts::SQRT_2, v / 6f32.sqrt());
    [a + b, -a + b, -2.0 * b]
}

fn level(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// `128 + 127 d / scale`, per channel.
pub fn on_grey(d: [f32; 3], scale: f32) -> Color32 {
    let c = |v: f32| level(128.0 + 127.0 * v / scale);
    Color32::from_rgb(c(d[0]), c(d[1]), c(d[2]))
}

fn ramp(stops: &[(f32, [u8; 3])], t: f32) -> Color32 {
    let t = t.clamp(stops[0].0, stops[stops.len() - 1].0);
    for w in stops.windows(2) {
        let ((t0, a), (t1, b)) = (w[0], w[1]);
        if t <= t1 {
            let f = (t - t0) / (t1 - t0);
            let mix = |i: usize| level(a[i] as f32 + f * (b[i] as f32 - a[i] as f32));
            return Color32::from_rgb(mix(0), mix(1), mix(2));
        }
    }
    let c = stops[stops.len() - 1].1;
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Moreland's cool-warm diverging map, `t` in -1..1.
pub fn diverging(t: f32) -> Color32 {
    const STOPS: [(f32, [u8; 3]); 5] = [
        (-1.0, [59, 76, 192]),
        (-0.5, [124, 159, 249]),
        (0.0, [221, 221, 221]),
        (0.5, [244, 154, 123]),
        (1.0, [180, 4, 38]),
    ];
    ramp(&STOPS, t)
}

/// An inferno-like sequential map, `t` in 0..1.
pub fn sequential(t: f32) -> Color32 {
    const STOPS: [(f32, [u8; 3]); 5] = [
        (0.0, [0, 0, 4]),
        (0.25, [87, 16, 110]),
        (0.5, [188, 55, 84]),
        (0.75, [249, 142, 9]),
        (1.0, [252, 255, 164]),
    ];
    ramp(&STOPS, t)
}

fn rgb(c: [f32; 3]) -> Color32 {
    Color32::from_rgb(level(c[0]), level(c[1]), level(c[2]))
}

/// The colour one patch is painted with in a single-colour view.
pub fn patch_colour(p: &PatchColour, view: View, scale: f32) -> Color32 {
    let d = p.delta;
    match view {
        View::Delta => on_grey(d, scale),
        View::Brightness => diverging(brightness(d) / scale),
        View::Tint => on_grey(tint(d), scale),
        View::Channel(c) => diverging(d[c] / scale),
        View::Magnitude => sequential(norm(d) / scale),
        View::Residual => sequential(p.residual() / scale),
        View::Swatches => rgb(p.mean1),
    }
}

/// One texel per cell (more for the swatches; see [`View::texels_per_cell`]),
/// transparent where a cell has no patch.
pub fn field(colours: &PatchColours, view: View, scale: f32) -> ColorImage {
    let (gw, gh) = colours.grid_dimensions();
    let s = view.texels_per_cell(gw);
    let (w, h) = (gw * s, gh * s);
    let mut pixels = vec![Color32::TRANSPARENT; w * h];
    for gy in 0..gh {
        for gx in 0..gw {
            let Some(p) = colours.get(gx, gy) else {
                continue;
            };
            if view == View::Swatches {
                let (c1, c2) = (rgb(p.mean1), rgb(p.mean2()));
                for j in 0..s {
                    for i in 0..s {
                        // The diagonal itself goes to photo 1 when there is a single texel.
                        let c = if i + j < s { c1 } else { c2 };
                        pixels[(gy * s + j) * w + gx * s + i] = c;
                    }
                }
            } else {
                pixels[gy * w + gx] = patch_colour(&p, view, scale);
            }
        }
    }
    ColorImage::new([w, h], pixels)
}

/// Summary numbers over every patch.
pub struct Stats {
    pub n: usize,
    pub cells: usize,
    pub median: [f32; 3],
    pub p10: [f32; 3],
    pub p90: [f32; 3],
    pub median_l: f32,
    pub median_tint: [f32; 3],
    pub median_mag: f32,
    pub median_residual: f32,
    /// Per channel, the least-squares `delta = a + b * mean1`: `b` well away from 0 says
    /// the change scales with the colour (a gain) rather than adding to it (an offset).
    pub fit: [(f32, f32); 3],
}

fn quantile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * q).round() as usize]
}

impl Stats {
    pub fn new(colours: &PatchColours) -> Option<Stats> {
        let patches: Vec<PatchColour> = colours.cells().iter().flatten().copied().collect();
        if patches.is_empty() {
            return None;
        }
        let col = |f: &dyn Fn(&PatchColour) -> f32| patches.iter().map(f).collect::<Vec<f32>>();
        let mut median = [0.0; 3];
        let mut p10 = [0.0; 3];
        let mut p90 = [0.0; 3];
        let mut fit = [(0.0, 0.0); 3];
        for c in 0..3 {
            let mut v = col(&|p| p.delta[c]);
            median[c] = quantile(&mut v, 0.5);
            p10[c] = quantile(&mut v, 0.1);
            p90[c] = quantile(&mut v, 0.9);
            let n = patches.len() as f64;
            let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for p in &patches {
                let (x, y) = (p.mean1[c] as f64, p.delta[c] as f64);
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
            let var = sxx - sx * sx / n;
            let b = if var > 1e-9 {
                (sxy - sx * sy / n) / var
            } else {
                0.0
            };
            fit[c] = (((sy - b * sx) / n) as f32, b as f32);
        }
        let mut tints: [Vec<f32>; 3] = Default::default();
        for p in &patches {
            let t = tint(p.delta);
            for c in 0..3 {
                tints[c].push(t[c]);
            }
        }
        Some(Stats {
            n: patches.len(),
            cells: colours.cells().len(),
            median,
            p10,
            p90,
            median_l: quantile(&mut col(&|p| brightness(p.delta)), 0.5),
            median_tint: tints.map(|mut v| quantile(&mut v, 0.5)),
            median_mag: quantile(&mut col(&|p| norm(p.delta)), 0.5),
            median_residual: quantile(&mut col(&|p| p.residual()), 0.5),
            fit,
        })
    }
}

/// The tint scope: a `size`² density plot of every patch's tint over `±scale` levels,
/// each bin coloured by its hue and lit by the log of its count.
pub fn scope(colours: &PatchColours, scale: f32, size: usize) -> ColorImage {
    let mut counts = vec![0u32; size * size];
    let half = size as f32 / 2.0;
    for p in colours.cells().iter().flatten() {
        let (u, v) = tint_uv(p.delta);
        let x = (half + u / scale * half).floor();
        let y = (half - v / scale * half).floor();
        if x >= 0.0 && y >= 0.0 && (x as usize) < size && (y as usize) < size {
            counts[y as usize * size + x as usize] += 1;
        }
    }
    let max = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let pixels = counts
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let (x, y) = ((i % size) as f32 + 0.5, (i / size) as f32 + 0.5);
            let (u, v) = ((x - half) / half, (half - y) / half);
            let inside = u * u + v * v <= 1.0;
            let bg = if inside { 28 } else { 18 };
            if n == 0 {
                return Color32::from_gray(bg);
            }
            let lit = 0.25 + 0.75 * (1.0 + n as f32).ln() / (1.0 + max).ln();
            // The hue of this direction, at full strength; grey in the centre.
            let t = uv_tint(u, v);
            let m = t.iter().fold(0f32, |a, &c| a.max(c.abs())).max(1e-6);
            let r = (u * u + v * v).sqrt().min(1.0);
            let c = |k: usize| level(lit * (160.0 + 95.0 * r * t[k] / m));
            Color32::from_rgb(c(0), c(1), c(2))
        })
        .collect();
    ColorImage::new([size, size], pixels)
}

/// Counts of `value(patch)` in `bins` equal bins over `-range..range`; values outside
/// land in the end bins.
pub fn histogram(
    colours: &PatchColours,
    range: f32,
    bins: usize,
    value: impl Fn(&PatchColour) -> f32,
) -> Vec<u32> {
    let mut h = vec![0u32; bins];
    for p in colours.cells().iter().flatten() {
        let t = (value(p) + range) / (2.0 * range);
        let i = (t * bins as f32).floor().clamp(0.0, (bins - 1) as f32) as usize;
        h[i] += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tint_plane_round_trips_and_puts_red_at_30_degrees() {
        let d = [4.0, -3.0, 10.0];
        let t = tint(d);
        let (u, v) = tint_uv(t);
        let back = uv_tint(u, v);
        for c in 0..3 {
            assert!((back[c] - t[c]).abs() < 1e-4, "{back:?} vs {t:?}");
        }
        // Brightness has no part in the tint plane.
        let (u2, v2) = tint_uv(d);
        assert!((u - u2).abs() < 1e-4 && (v - v2).abs() < 1e-4);
        let (u, v) = tint_uv([2.0, -1.0, -1.0]);
        assert!((v.atan2(u).to_degrees() - 30.0).abs() < 1e-3);
    }
}
