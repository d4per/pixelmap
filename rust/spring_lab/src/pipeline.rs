//! The steps around the relaxation that the lab and the GUI share: solving with
//! pixelmap, choosing the particles' start positions, and turning positions back into a
//! map.

use std::sync::Arc;
use std::time::Instant;

use pixelmap::{DensePhotoMap, FillMode, Photo, PixelMapProcessor, Quality, DEFAULT_SEED};

/// pixelmap's forward map with fill off and with plain fill, from one solve.
#[derive(Clone)]
pub struct Solved {
    pub off: DensePhotoMap,
    pub plain: DensePhotoMap,
    pub secs: f64,
}

/// Solves `img1 -> img2` with pixelmap at `quality`. `progress(done, total)` is called
/// after each schedule step; returning `false` abandons the solve (`None`).
pub fn solve_with(
    img1: &Arc<Photo>,
    img2: &Arc<Photo>,
    quality: Quality,
    max_round_trip: f32,
    mut progress: impl FnMut(usize, usize) -> bool,
) -> Option<Solved> {
    let t = Instant::now();
    let mut p = PixelMapProcessor::with_seed(img1.clone(), img2.clone(), quality.photo_width(), DEFAULT_SEED);
    // The fill history is only collected while a fill mode is set, so solve with Plain
    // and finish once without it.
    p.set_fill_mode(FillMode::Plain);
    let steps = quality.steps_for(img1.width());
    let total = steps.len() + 1;
    p.init();
    if !progress(1, total) {
        return None;
    }
    for (k, step) in steps.iter().enumerate() {
        step.apply(&mut p);
        if !progress(k + 2, total) {
            return None;
        }
    }
    p.set_fill_mode(FillMode::Off);
    let (off, _) = p.finish(max_round_trip);
    p.set_fill_mode(FillMode::Plain);
    let (plain, _) = p.finish(max_round_trip);
    Some(Solved { off, plain, secs: t.elapsed().as_secs_f64() })
}

/// [`solve_with`] at the library's default round trip, run to the end.
pub fn solve(img1: &Arc<Photo>, img2: &Arc<Photo>, quality: Quality) -> Solved {
    solve_with(img1, img2, quality, 2.0, |_, _| true).expect("never abandoned")
}

/// Starting positions: pixelmap's own answer, else its plain fill, else extrapolated
/// from the nearest filled ring. Also the data weight per node: 1 where pixelmap
/// answered, `filled_data` elsewhere.
pub fn initial(off: &DensePhotoMap, plain: &DensePhotoMap, filled_data: f32) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (gw, gh) = off.grid_dimensions();
    let c = off.grid_cell_size() as f32;
    let mut pos = vec![[f32::NAN; 2]; gw * gh];
    let mut dw = vec![filled_data; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let i = y * gw + x;
            let (a, b) = off.grid_coordinates(x, y);
            if a.is_finite() && b.is_finite() {
                pos[i] = [a, b];
                dw[i] = 1.0;
                continue;
            }
            let (a, b) = plain.grid_coordinates(x, y);
            if a.is_finite() && b.is_finite() {
                pos[i] = [a, b];
            }
        }
    }
    if pos.iter().all(|p| p[0].is_nan()) {
        for y in 0..gh {
            for x in 0..gw {
                pos[y * gw + x] = [x as f32 * c, y as f32 * c];
            }
        }
        return (pos, dw);
    }
    loop {
        let missing: Vec<usize> = (0..gw * gh).filter(|&i| pos[i][0].is_nan()).collect();
        if missing.is_empty() {
            break;
        }
        let mut upd = Vec::new();
        for &i in &missing {
            let (x, y) = ((i % gw) as i32, (i / gw) as i32);
            let (mut sx, mut sy, mut n) = (0.0f32, 0.0f32, 0.0f32);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                        continue;
                    }
                    let q = pos[yy as usize * gw + xx as usize];
                    if q[0].is_finite() {
                        sx += q[0] - dx as f32 * c;
                        sy += q[1] - dy as f32 * c;
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                upd.push((i, [sx / n, sy / n]));
            }
        }
        for (i, p) in upd {
            pos[i] = p;
        }
    }
    (pos, dw)
}

/// `template` (for its grid and photos) holding `pos` at every node.
pub fn with_positions(template: &DensePhotoMap, pos: &[[f32; 2]]) -> DensePhotoMap {
    let (gw, gh) = template.grid_dimensions();
    let mut map = template.clone();
    for y in 0..gh {
        for x in 0..gw {
            let p = pos[y * gw + x];
            map.set_grid_coordinates(x, y, p[0], p[1]);
        }
    }
    map
}
