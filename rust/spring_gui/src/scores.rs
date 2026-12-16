//! The particle views: every particle drawn as a cell-sized square, grey by a per-particle
//! value where lower is better — its patch score (black the best of the map, white the
//! worst), or how far the colour function misses its patch colour (black a perfect
//! prediction, white totally wrong).

use eframe::egui::{Color32, ColorImage};

/// How scores become grey levels.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Norm {
    /// Linear from the best score (black) to the worst (white).
    Linear,
    /// By rank: the grey level is the share of particles that match better. Spreads the
    /// grey evenly however skewed the scores are.
    Rank,
    /// Linear in log(score), from best to worst.
    Log,
    /// Linear from `Stats::min` (black) to `Stats::cutoff` (white); everything beyond the
    /// cutoff white too.
    Cutoff,
}

impl Norm {
    pub fn label(self) -> &'static str {
        match self {
            Norm::Linear => "linear (best → worst)",
            Norm::Rank => "rank (percentile)",
            Norm::Log => "logarithmic",
            Norm::Cutoff => "linear, perfect → outlier cutoff",
        }
    }
}

/// Colour of particles with no score: no position, or too little of the patch inside
/// both photos.
pub const NO_SCORE: Color32 = Color32::from_rgb(40, 70, 160);
pub const BACKGROUND: Color32 = Color32::from_rgb(25, 30, 45);

pub struct Stats {
    pub min: f32,
    pub max: f32,
    pub median: f32,
    pub scored: usize,
    /// Where [`Norm::Cutoff`] reaches white (defaults to `max`).
    pub cutoff: f32,
    /// Scores sorted ascending, for percentiles.
    pub sorted: Vec<f32>,
}

impl Stats {
    pub fn new(scores: &[f32]) -> Option<Self> {
        let mut sorted: Vec<f32> = scores.iter().copied().filter(|s| s.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        Some(Stats {
            min: sorted[0],
            max: sorted[sorted.len() - 1],
            median: sorted[sorted.len() / 2],
            scored: sorted.len(),
            cutoff: sorted[sorted.len() - 1],
            sorted,
        })
    }

    /// Share of scored particles with a lower (better) score than `s`, 0..1.
    pub fn percentile(&self, s: f32) -> f32 {
        self.sorted.partition_point(|v| *v < s) as f32 / self.sorted.len().max(1) as f32
    }

    /// 0 (best, black) .. 1 (worst, white).
    pub fn level(&self, s: f32, norm: Norm) -> f32 {
        match norm {
            Norm::Linear => ((s - self.min) / (self.max - self.min).max(1e-12)).clamp(0.0, 1.0),
            Norm::Cutoff => ((s - self.min) / (self.cutoff - self.min).max(1e-12)).clamp(0.0, 1.0),
            Norm::Rank => self.percentile(s),
            Norm::Log => {
                let eps = (self.max * 1e-6).max(1e-12);
                let (lo, hi) = ((self.min + eps).ln(), (self.max + eps).ln());
                (((s + eps).ln() - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0)
            }
        }
    }
}

/// The frame at `t`: particle `i` is a `cell`-sided square centred on
/// `g_i + t (p_i - g_i)`. Also returns, per pixel, the particle drawn there (`u32::MAX`:
/// none), for the hover read-out.
#[allow(clippy::too_many_arguments)]
pub fn render(
    scores: &[f32],
    stats: Option<&Stats>,
    pos: &[[f32; 2]],
    gw: usize,
    cell: usize,
    size: (usize, usize),
    t: f32,
    norm: Norm,
) -> (ColorImage, Vec<u32>) {
    let (w, h) = size;
    let mut px = vec![BACKGROUND; w * h];
    let mut ids = vec![u32::MAX; w * h];
    let c = cell as f32;
    let half = c / 2.0;
    for (i, p) in pos.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite()) {
            continue;
        }
        let g = [(i % gw) as f32 * c, (i / gw) as f32 * c];
        let q = [g[0] + t * (p[0] - g[0]), g[1] + t * (p[1] - g[1])];
        let colour = match (scores[i].is_finite(), stats) {
            (true, Some(st)) => {
                let v = (st.level(scores[i], norm) * 255.0).round() as u8;
                Color32::from_gray(v)
            }
            _ => NO_SCORE,
        };
        let (x0, y0) = ((q[0] - half).round() as i32, (q[1] - half).round() as i32);
        let (x1, y1) = ((q[0] + half).round() as i32, (q[1] + half).round() as i32);
        for y in y0.max(0)..y1.min(h as i32) {
            for x in x0.max(0)..x1.min(w as i32) {
                let k = y as usize * w + x as usize;
                px[k] = colour;
                ids[k] = i as u32;
            }
        }
    }
    (ColorImage::new([w, h], px), ids)
}
