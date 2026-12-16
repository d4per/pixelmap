//! The two photos as continuous fields: photo1 read at integer pixels, photo2 sampled
//! bilinearly at any point together with its gradient.
//!
//! Both are RGB in `0..1`, optionally pre-blurred with a Gaussian. The blur widens the
//! basin a particle's data force reaches over and makes the interpolated gradient agree
//! better with the derivative of the interpolated value.

use pixelmap::Photo;

/// Photo1: colour per pixel, read only at integer positions.
pub struct Field1 {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<[f32; 3]>,
}

/// Photo2: per pixel `[r, g, b, dr/dx, dg/dx, db/dx, dr/dy, dg/dy, db/dy]` for the
/// central-difference gradient, and plain `[r, g, b, 0]` for the exact one.
pub struct Field2 {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 9]>,
    pub rgb: Vec<[f32; 4]>,
    /// Sample the gradient as the exact derivative of the bilinear interpolation
    /// (12 loads a sample) rather than interpolating central differences (36).
    pub exact: bool,
}

pub fn rgb_of(photo: &Photo, blur: f32) -> Vec<[f32; 3]> {
    let raw = photo.as_rgba();
    let mut rgb: Vec<[f32; 3]> = raw
        .chunks_exact(4)
        .map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0])
        .collect();
    if blur > 0.0 {
        gaussian(&mut rgb, photo.width(), photo.height(), blur);
    }
    rgb
}

impl Field1 {
    pub fn new(photo: &Photo, blur: f32) -> Self {
        Field1 { w: photo.width(), h: photo.height(), rgb: rgb_of(photo, blur) }
    }

    #[inline]
    pub fn at(&self, x: i32, y: i32) -> Option<[f32; 3]> {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            None
        } else {
            Some(self.rgb[y as usize * self.w + x as usize])
        }
    }
}

impl Field2 {
    pub fn new(photo: &Photo, blur: f32) -> Self {
        let (w, h) = (photo.width(), photo.height());
        let rgb = rgb_of(photo, blur);
        let mut px = vec![[0.0f32; 9]; w * h];
        for y in 0..h {
            let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let o = &mut px[y * w + x];
                let c = rgb[y * w + x];
                let (l, r) = (rgb[y * w + xm], rgb[y * w + xp]);
                let (u, d) = (rgb[ym * w + x], rgb[yp * w + x]);
                let sx = 1.0 / (xp - xm).max(1) as f32;
                let sy = 1.0 / (yp - ym).max(1) as f32;
                for ch in 0..3 {
                    o[ch] = c[ch];
                    o[3 + ch] = (r[ch] - l[ch]) * sx;
                    o[6 + ch] = (d[ch] - u[ch]) * sy;
                }
            }
        }
        let rgb4 = rgb.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
        Field2 { w, h, px, rgb: rgb4, exact: true }
    }

    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> Option<[f32; 9]> {
        if self.exact {
            self.sample_exact(x, y)
        } else {
            self.sample_central(x, y)
        }
    }

    /// The bilinear interpolation at `(x, y)` and its exact derivative, or `None` unless
    /// `(x, y)` lies inside a pixel square of the photo.
    #[inline]
    pub fn sample_exact(&self, x: f32, y: f32) -> Option<[f32; 9]> {
        if !(x >= 0.0 && y >= 0.0) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        if x0 + 1 >= self.w || y0 + 1 >= self.h {
            return None;
        }
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let i = y0 * self.w + x0;
        let (a, b, c, d) = (&self.rgb[i], &self.rgb[i + 1], &self.rgb[i + self.w], &self.rgb[i + self.w + 1]);
        let mut o = [0.0f32; 9];
        for k in 0..3 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (d[k] - c[k]) * fx;
            o[k] = top + (bot - top) * fy;
            o[3 + k] = (b[k] - a[k]) * (1.0 - fy) + (d[k] - c[k]) * fy;
            o[6 + k] = bot - top;
        }
        Some(o)
    }

    /// Bilinear sample of colour and central-difference gradient at `(x, y)`, or `None`
    /// outside `[0, w-1] x [0, h-1]`.
    #[inline]
    pub fn sample_central(&self, x: f32, y: f32) -> Option<[f32; 9]> {
        if !(x >= 0.0 && y >= 0.0) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        if x0 + 1 >= self.w || y0 + 1 >= self.h {
            // The last row/column exactly: clamp rather than lose it.
            if x <= (self.w - 1) as f32 && y <= (self.h - 1) as f32 {
                return Some(self.px[(y.round() as usize) * self.w + x.round() as usize]);
            }
            return None;
        }
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let i = y0 * self.w + x0;
        let (a, b, c, d) = (&self.px[i], &self.px[i + 1], &self.px[i + self.w], &self.px[i + self.w + 1]);
        let (wa, wb, wc, wd) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
        let mut o = [0.0f32; 9];
        for k in 0..9 {
            o[k] = a[k] * wa + b[k] * wb + c[k] * wc + d[k] * wd;
        }
        Some(o)
    }
}

/// Separable Gaussian blur in place, edges clamped.
pub fn gaussian(img: &mut [[f32; 3]], w: usize, h: usize, sigma: f32) {
    let r = (3.0 * sigma).ceil() as i32;
    let kern: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = kern.iter().sum();
    let kern: Vec<f32> = kern.iter().map(|k| k / sum).collect();
    let mut tmp = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (j, k) in kern.iter().enumerate() {
                let xx = (x as i32 + j as i32 - r).clamp(0, w as i32 - 1) as usize;
                let p = img[y * w + xx];
                for c in 0..3 {
                    acc[c] += k * p[c];
                }
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (j, k) in kern.iter().enumerate() {
                let yy = (y as i32 + j as i32 - r).clamp(0, h as i32 - 1) as usize;
                let p = tmp[yy * w + x];
                for c in 0..3 {
                    acc[c] += k * p[c];
                }
            }
            img[y * w + x] = acc;
        }
    }
}
