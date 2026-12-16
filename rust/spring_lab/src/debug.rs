//! Debug images of one relaxation: the mesh over photo2, the data stiffness, and photo2
//! warped back onto photo1 by each map.

use std::path::Path;

use image::{Rgb, RgbImage};
use pixelmap::{DensePhotoMap, Photo};

use spring_lab::relax::{neighbour, System};

fn to_rgb(photo: &Photo, dim: f32) -> RgbImage {
    let (w, h) = (photo.width() as u32, photo.height() as u32);
    let raw = photo.as_rgba();
    RgbImage::from_fn(w, h, |x, y| {
        let p = &raw[((y * w + x) * 4) as usize..];
        Rgb([(p[0] as f32 * dim) as u8, (p[1] as f32 * dim) as u8, (p[2] as f32 * dim) as u8])
    })
}

fn line(img: &mut RgbImage, a: [f32; 2], b: [f32; 2], c: Rgb<u8>) {
    let n = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).ceil() as usize).clamp(1, 4000);
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let (x, y) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
        if x >= 0.0 && y >= 0.0 && (x as u32) < img.width() && (y as u32) < img.height() {
            img.put_pixel(x as u32, y as u32, c);
        }
    }
}

/// The axis springs drawn over photo2: green intact, yellow weakened, red broken.
pub fn mesh(sys: &System, photo2: &Photo, path: &Path) -> image::ImageResult<()> {
    let mut img = to_rgb(photo2, 0.5);
    let w = sys.spring_weights();
    for i in 0..sys.pos.len() {
        for d in 0..2 {
            if let Some(b) = neighbour(sys.gw, sys.gh, i, d) {
                let ww = w[i][d];
                let c = if ww >= 0.5 {
                    Rgb([60, 230, 60])
                } else if ww >= 0.25 {
                    Rgb([240, 220, 40])
                } else {
                    Rgb([255, 40, 40])
                };
                line(&mut img, sys.pos[i], sys.pos[b], c);
            }
        }
    }
    img.save(path)
}

/// `log(1 + lam_max(H) / median)` per node, one block per cell, as grey.
pub fn stiffness(sys: &System, path: &Path) -> image::ImageResult<()> {
    let s = sys.data_stiffness();
    let mut v: Vec<f32> = s.iter().copied().filter(|x| *x > 0.0).collect();
    let med = if v.is_empty() {
        1.0
    } else {
        let m = v.len() / 2;
        *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
    };
    let c = sys.cell as u32;
    let img = RgbImage::from_fn(sys.gw as u32 * c, sys.gh as u32 * c, |x, y| {
        let i = (y / c) as usize * sys.gw + (x / c) as usize;
        let g = ((1.0 + s[i] / med).ln() / (1.0f32 + 8.0).ln()).clamp(0.0, 1.0);
        let g = (g * 255.0) as u8;
        Rgb([g, g, g])
    });
    img.save(path)
}

/// Photo2 pulled back onto photo1's pixels by `map` (black where unanswered), and its
/// absolute difference from photo1, tripled.
pub fn warp(map: &DensePhotoMap, path_warp: &Path, path_diff: &Path) -> image::ImageResult<()> {
    let (p1, p2) = (map.photo1(), map.photo2());
    let (w, h) = (p1.width() as u32, p1.height() as u32);
    let r1 = p1.as_rgba();
    let r2 = p2.as_rgba();
    let (w2, h2) = (p2.width(), p2.height());
    let mut warped = RgbImage::new(w, h);
    let mut diff = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let Some((mx, my)) = map.lookup(x as f32, y as f32) else { continue };
            let (xi, yi) = (mx.round(), my.round());
            if xi < 0.0 || yi < 0.0 || xi as usize >= w2 || yi as usize >= h2 {
                continue;
            }
            let q = &r2[(yi as usize * w2 + xi as usize) * 4..];
            let p = &r1[((y * w + x) * 4) as usize..];
            warped.put_pixel(x, y, Rgb([q[0], q[1], q[2]]));
            let d = |c: usize| ((p[c] as i32 - q[c] as i32).unsigned_abs() * 3).min(255) as u8;
            diff.put_pixel(x, y, Rgb([d(0), d(1), d(2)]));
        }
    }
    warped.save(path_warp)?;
    diff.save(path_diff)
}
