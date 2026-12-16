//! `--colour`: how well a colour function fitted to a map's patches predicts photo2's
//! colours at the *true* correspondences.
//!
//! Per pair, every grid node with ground truth gets a patch at its true position in
//! photo2; the residual `|f(m1) - m2|` (in 0..255 levels) over those patches scores a
//! colour function `f`. Fitted from: pixelmap's unfilled map (robust), the relaxed map
//! (least squares and robust), and the ground-truth patches themselves (robust: the
//! oracle, the best any map could give).

use pixelmap::DensePhotoMap;
use spring_lab::colour::{self, ColourFn, Model};
use spring_lab::field::{Field1, Field2};
use spring_lab::relax::{patches, Patch};

use crate::datasets::Pair;

pub const SOURCES: [&str; 5] = ["off robust", "relaxed LS", "relaxed robust", "relaxed∩off robust", "gt robust"];

/// Sums over pairs of the per-pair median and 90th percentile residual (levels) and the
/// inlier share.
#[derive(Default, Clone, Copy)]
pub struct Cell {
    med: f64,
    p90: f64,
    inl: f64,
    n: usize,
}

impl Cell {
    fn push(&mut self, (med, p90): (f32, f32), inl: f32) {
        self.med += med as f64;
        self.p90 += p90 as f64;
        self.inl += inl as f64;
        self.n += 1;
    }
}

#[derive(Default)]
pub struct Acc {
    none: Cell,
    cells: [[Cell; 5]; 3],
    secs: f64,
}

fn positions(map: &DensePhotoMap) -> Vec<[f32; 2]> {
    let (gw, gh) = map.grid_dimensions();
    (0..gw * gh)
        .map(|i| {
            let (x, y) = map.grid_coordinates(i % gw, i / gw);
            [x, y]
        })
        .collect()
}

/// Where each node truly lands in photo2 (working px), `NaN` without ground truth (or
/// where the dataset marks it occluded).
fn true_positions(pair: &Pair, map: &DensePhotoMap) -> Vec<[f32; 2]> {
    let (gw, gh) = map.grid_dimensions();
    let c = map.grid_cell_size() as f32;
    let scale = map.dimensions().0 as f32 / pair.img1.width() as f32;
    (0..gw * gh)
        .map(|i| {
            let g = [(i % gw) as f32 * c, (i / gw) as f32 * c];
            let (sx, sy) = ((g[0] / scale).round() as usize, (g[1] / scale).round() as usize);
            if sx >= pair.width || sy >= pair.height {
                return [f32::NAN; 2];
            }
            let k = sy * pair.width + sx;
            if !pair.valid[k] || pair.noc.as_ref().is_some_and(|n| !n[k]) {
                return [f32::NAN; 2];
            }
            [g[0] + pair.gt[k][0] * scale, g[1] + pair.gt[k][1] * scale]
        })
        .collect()
}

/// Median and 90th percentile of the residuals (levels) of `f` over the unclipped `gt`
/// patches.
fn score(gt: &[Patch], f: &ColourFn) -> (f32, f32) {
    let mut r: Vec<f32> = gt
        .iter()
        .filter(|p| p.valid() && !p.clipped)
        .map(|p| colour::residuals(std::slice::from_ref(p), f)[0] * 255.0)
        .collect();
    if r.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    r.sort_by(|a, b| a.total_cmp(b));
    (r[r.len() / 2], r[(r.len() * 9 / 10).min(r.len() - 1)])
}

/// Fits and scores the colour functions of one pair; prints a line per pair unless
/// `quiet`.
pub fn run_pair(acc: &mut Acc, pair: &Pair, off: &DensePhotoMap, relaxed: &DensePhotoMap, blur: f32, radius: i32, quiet: bool) {
    let f1 = Field1::new(off.photo1(), blur);
    let f2 = Field2::new(off.photo2(), blur);
    let (gw, gh) = off.grid_dimensions();
    let cell = off.grid_cell_size();
    let pat = |pos: &[[f32; 2]]| patches(&f1, &f2, gw, gh, cell, radius, pos);
    let gt = pat(&true_positions(pair, off));
    let p_off = pat(&positions(off));
    let p_rel = pat(&positions(relaxed));
    // The relaxed patches only where pixelmap answered: no filled nodes.
    let p_ans: Vec<Patch> = p_rel.iter().zip(&p_off).map(|(r, o)| if o.valid() { *r } else { Patch { e: f32::NAN, ..*r } }).collect();
    let (s_gt, s_off, s_rel) = (colour::samples(&gt), colour::samples(&p_off), colour::samples(&p_rel));
    let s_ans = colour::samples(&p_ans);
    acc.none.push(score(&gt, &ColourFn::IDENTITY), 1.0);
    let mut line = String::new();
    for (m, model) in Model::ALL.into_iter().enumerate() {
        let t = std::time::Instant::now();
        let fits = [
            colour::fit(&s_off, model, true),
            colour::fit(&s_rel, model, false),
            colour::fit(&s_rel, model, true),
            colour::fit(&s_ans, model, true),
            colour::fit(&s_gt, model, true),
        ];
        acc.secs += t.elapsed().as_secs_f64() / 5.0;
        for (k, f) in fits.iter().enumerate() {
            if let Some(f) = f {
                acc.cells[m][k].push(score(&gt, &f.f), f.inliers);
            }
        }
        if let Some(f) = &fits[2] {
            line += &format!("\n      {:<6} {}  ({:.0}% inliers, σ {:.2})", model.name(), f.f.describe(), 100.0 * f.inliers, 255.0 * f.sigma);
        }
    }
    if !quiet {
        let (med, _) = score(&gt, &ColourFn::IDENTITY);
        eprintln!("    colour (relaxed, robust; uncorrected median residual {med:.1} levels):{line}");
    }
}

pub fn print(ds: &str, acc: &Acc) {
    let row = |name: &str, c: &Cell| {
        let n = c.n.max(1) as f64;
        println!("{:<15} {:<26} | {:>6.2} {:>6.2} | {:>6.1}", ds, name, c.med / n, c.p90 / n, 100.0 * c.inl / n);
    };
    println!(
        "{:<15} {:<26} | {:>6} {:>6} | {:>6}   (residual levels at the true matches; fit {:.1} ms a model)",
        "dataset",
        "colour function",
        "median",
        "p90",
        "inl%",
        1000.0 * acc.secs / (acc.none.n.max(1) * 3) as f64
    );
    row("none (identity)", &acc.none);
    for (m, model) in Model::ALL.into_iter().enumerate() {
        for (k, src) in SOURCES.iter().enumerate() {
            row(&format!("{} {}", model.name(), src), &acc.cells[m][k]);
        }
    }
}
