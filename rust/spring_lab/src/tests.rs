//! Checks of the particle system on synthetic photos.

use pixelmap::Photo;

use crate::field::{Field1, Field2};
use crate::relax::{Params, SpringKind, System};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, a: f32) -> f32 {
        (self.next() * 2.0 - 1.0) * a
    }
}

/// A smooth random colour texture, flat grey inside `hole` (centre, radius).
struct Tex {
    waves: Vec<[f32; 5]>,
    hole: Option<(f32, f32, f32)>,
}

impl Tex {
    fn new(seed: u64, hole: Option<(f32, f32, f32)>) -> Self {
        let mut r = Rng(seed);
        let waves = (0..18)
            .map(|k| {
                let lambda = 6.0 + r.next() * 20.0;
                let ang = r.next() * std::f32::consts::TAU;
                let om = std::f32::consts::TAU / lambda;
                [om * ang.cos(), om * ang.sin(), r.next() * 6.3, 18.0 + r.next() * 20.0, (k % 3) as f32]
            })
            .collect();
        Tex { waves, hole }
    }

    fn at(&self, x: f32, y: f32) -> [u8; 3] {
        if let Some((cx, cy, rr)) = self.hole {
            if (x - cx).hypot(y - cy) < rr {
                return [128, 128, 128];
            }
        }
        let mut c = [128.0f32; 3];
        for w in &self.waves {
            c[w[4] as usize] += w[3] * (w[0] * x + w[1] * y + w[2]).sin();
        }
        c.map(|v| v.clamp(0.0, 255.0) as u8)
    }
}

/// photo1 = tex; photo2 such that photo1's `u` lands at `a u + t`.
fn pair(tex: &Tex, size: usize, a: [f32; 4], t: [f32; 2]) -> (Photo, Photo) {
    let det = a[0] * a[3] - a[1] * a[2];
    let inv = [a[3] / det, -a[1] / det, -a[2] / det, a[0] / det];
    let mut d1 = Vec::with_capacity(size * size * 4);
    let mut d2 = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let c = tex.at(x as f32, y as f32);
            d1.extend_from_slice(&[c[0], c[1], c[2], 255]);
            let (dx, dy) = (x as f32 - t[0], y as f32 - t[1]);
            let u = inv[0] * dx + inv[1] * dy;
            let v = inv[2] * dx + inv[3] * dy;
            let c = tex.at(u, v);
            d2.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    (Photo::from_rgba(size, size, d1).unwrap(), Photo::from_rgba(size, size, d2).unwrap())
}

fn truth(gw: usize, gh: usize, cell: usize, a: [f32; 4], t: [f32; 2]) -> Vec<[f32; 2]> {
    (0..gw * gh)
        .map(|i| {
            let (x, y) = (((i % gw) * cell) as f32, ((i / gw) * cell) as f32);
            [a[0] * x + a[1] * y + t[0], a[2] * x + a[3] * y + t[1]]
        })
        .collect()
}

const A: [f32; 4] = [1.02, 0.03, -0.02, 0.98];
const T: [f32; 2] = [4.3, -3.1];

#[test]
fn data_force_is_minus_the_score_gradient() {
    let tex = Tex::new(7, None);
    let (p1, p2) = pair(&tex, 96, A, T);
    let (f1, f2) = (Field1::new(&p1, 1.0), Field2::new(&p2, 1.0));
    let (gw, gh, cell) = (20, 20, 5);
    let init = truth(gw, gh, cell, A, T);
    let sys = System::new(&f1, &f2, gw, gh, cell, init.clone(), vec![1.0; gw * gh], Params::default());
    let mut checked = 0;
    for &i in &[8 * gw + 8, 10 * gw + 11, 12 * gw + 7] {
        for off in [[0.6f32, -0.4], [-1.3, 0.9]] {
            let p = [init[i][0] + off[0], init[i][1] + off[1]];
            let j = sys.jac[i];
            let d = sys.data_at(i, p, j);
            let h = 0.01;
            let e = |q: [f32; 2]| sys.data_at(i, q, j).e;
            let nx = -(e([p[0] + h, p[1]]) - e([p[0] - h, p[1]])) / (2.0 * h);
            let ny = -(e([p[0], p[1] + h]) - e([p[0], p[1] - h])) / (2.0 * h);
            let err = (d.f[0] - nx).hypot(d.f[1] - ny);
            let mag = nx.hypot(ny);
            assert!(err < 0.1 * mag + 1e-4, "node {i} off {off:?}: analytic {:?} numeric {:?}", d.f, [nx, ny]);
            checked += 1;
        }
    }
    assert_eq!(checked, 6);
}

#[test]
fn spring_forces_sum_to_zero() {
    let tex = Tex::new(3, None);
    let (p1, p2) = pair(&tex, 64, A, T);
    let (f1, f2) = (Field1::new(&p1, 1.0), Field2::new(&p2, 1.0));
    let (gw, gh, cell) = (12, 12, 5);
    for kind in [SpringKind::Vector, SpringKind::Length] {
        let mut sys = System::new(
            &f1,
            &f2,
            gw,
            gh,
            cell,
            truth(gw, gh, cell, A, T),
            vec![0.0; gw * gh],
            Params { springs: kind, ..Params::default() },
        );
        let mut r = Rng(11);
        for p in sys.pos.iter_mut() {
            p[0] += r.sym(1.5);
            p[1] += r.sym(1.5);
        }
        let f = sys.spring_forces();
        let tot = f.iter().fold([0.0f32; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        let mag: f32 = f.iter().map(|v| v[0].hypot(v[1])).sum::<f32>() / f.len() as f32;
        assert!(mag > 0.0);
        assert!(tot[0].hypot(tot[1]) < 1e-3 * mag * f.len() as f32, "{kind:?}: {tot:?} vs {mag}");
    }
}

#[test]
fn the_true_map_stays_put() {
    let tex = Tex::new(5, None);
    let (p1, p2) = pair(&tex, 96, A, T);
    let (f1, f2) = (Field1::new(&p1, 1.0), Field2::new(&p2, 1.0));
    let (gw, gh, cell) = (20, 20, 5);
    let init = truth(gw, gh, cell, A, T);
    let mut sys = System::new(
        &f1,
        &f2,
        gw,
        gh,
        cell,
        init.clone(),
        vec![1.0; gw * gh],
        Params { outer: 3, ..Params::default() },
    );
    sys.run(|_, _| {});
    // Nodes whose disc is wholly inside both photos: the edges see clipped discs.
    let mut worst = 0.0f32;
    for y in 2..gh - 3 {
        for x in 2..gw - 3 {
            let i = y * gw + x;
            worst = worst.max((sys.pos[i][0] - init[i][0]).hypot(sys.pos[i][1] - init[i][1]));
        }
    }
    assert!(worst < 0.15, "drifted {worst} px");
}

/// Textured nodes start up to ±1 px off; nodes over a flat disc start ±4 px off. Returns
/// the mean error of textured interior nodes and of hole nodes, before and after.
fn synthetic(p: Params) -> (f32, f32, f32, f32) {
    let hole = (48.0, 50.0, 18.0);
    let tex = Tex::new(9, Some(hole));
    let size = 110;
    let (p1, p2) = pair(&tex, size, A, T);
    let (f1, f2) = (Field1::new(&p1, 1.0), Field2::new(&p2, 1.0));
    let cell = 5;
    let (gw, gh) = ((size - 1) / cell + 1, (size - 1) / cell + 1);
    let gt = truth(gw, gh, cell, A, T);
    let mut r = Rng(21);
    let in_hole = |i: usize| {
        let (x, y) = (((i % gw) * cell) as f32, ((i / gw) * cell) as f32);
        (x - hole.0).hypot(y - hole.1) < hole.2 - 6.0
    };
    let init: Vec<[f32; 2]> = gt
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let a = if in_hole(i) { 4.0 } else { 1.0 };
            [g[0] + r.sym(a), g[1] + r.sym(a)]
        })
        .collect();
    let interior = |i: usize| {
        let (x, y) = (i % gw, i / gw);
        x >= 3 && y >= 3 && x + 3 < gw && y + 3 < gh
    };
    let mean_err = |pos: &[[f32; 2]], sel: &dyn Fn(usize) -> bool| {
        let (mut s, mut n) = (0.0f32, 0.0f32);
        for i in 0..pos.len() {
            if sel(i) {
                s += (pos[i][0] - gt[i][0]).hypot(pos[i][1] - gt[i][1]);
                n += 1.0;
            }
        }
        s / n
    };
    let tex_sel = |i: usize| interior(i) && !in_hole(i) && {
        let (x, y) = (((i % gw) * cell) as f32, ((i / gw) * cell) as f32);
        (x - hole.0).hypot(y - hole.1) > hole.2 + 6.0
    };
    let before = (mean_err(&init, &tex_sel), mean_err(&init, &in_hole));
    let mut sys = System::new(&f1, &f2, gw, gh, cell, init, vec![1.0; gw * gh], p);
    sys.run(|k, r| eprintln!("  round {k}: {} steps, max_v {:.4}, E {:.3}+{:.3}", r.steps, r.max_v, r.e_data, r.e_spring));
    let after = (mean_err(&sys.pos, &tex_sel), mean_err(&sys.pos, &in_hole));
    eprintln!("textured {:.3} -> {:.3}, hole {:.3} -> {:.3}", before.0, after.0, before.1, after.1);
    (before.0, after.0, before.1, after.1)
}

#[test]
fn synthetic_textured_nodes_converge_and_the_hole_interpolates() {
    let (_, tex_after, hole_before, hole_after) = synthetic(Params { outer: 20, ..Params::default() });
    assert!(tex_after < 0.1, "textured nodes end {tex_after} px off");
    assert!(hole_after < 0.5 * hole_before, "hole {hole_before} -> {hole_after}");
}

#[test]
fn synthetic_without_plasticity_keeps_the_hole_noise() {
    let (_, _, hole_before, fixed) = synthetic(Params { outer: 20, plastic: false, ..Params::default() });
    let (_, _, _, plastic) = synthetic(Params { outer: 20, ..Params::default() });
    eprintln!("hole: start {hole_before:.3}, fixed rest {fixed:.3}, plastic {plastic:.3}");
    assert!(plastic < fixed, "plastic {plastic} vs fixed {fixed}");
}

/// Samples of `truth` with 1-level noise, and `junk` share pairing random colours.
fn colour_samples(truth: crate::colour::ColourFn, junk: f32, seed: u64) -> Vec<crate::colour::Sample> {
    let mut r = Rng(seed);
    (0..20000)
        .map(|_| {
            let m1 = [0.05 + 0.85 * r.next(), 0.05 + 0.85 * r.next(), 0.05 + 0.85 * r.next()];
            let m2 = if r.next() < junk {
                [r.next(), r.next(), r.next()]
            } else {
                let p = truth.apply(m1);
                [p[0] + r.sym(1.0 / 255.0), p[1] + r.sym(1.0 / 255.0), p[2] + r.sym(1.0 / 255.0)]
            };
            crate::colour::Sample { m1, m2, w: 1.0 }
        })
        .collect()
}

#[test]
fn colour_fit_finds_the_function_among_mostly_junk() {
    use crate::colour::{fit, ColourFn, Model};
    let cases = [
        (Model::Offset, ColourFn { a: [1.0; 3], b: [0.04, -0.02, 0.06] }),
        (Model::Gain, ColourFn { a: [1.3, 0.8, 1.1], b: [0.0; 3] }),
        (Model::Affine, ColourFn { a: [0.7, 1.2, 0.9], b: [0.1, -0.05, 0.03] }),
    ];
    for (model, truth) in cases {
        let s = colour_samples(truth, 0.6, 7);
        let robust = fit(&s, model, true).unwrap();
        let ls = fit(&s, model, false).unwrap();
        // Error of the fitted function over the colour range, in levels.
        let err = |f: &ColourFn| {
            (0..=10)
                .map(|k| {
                    let c = [0.1 + 0.08 * k as f32; 3];
                    let (p, q) = (f.apply(c), truth.apply(c));
                    (0..3).map(|i| (p[i] - q[i]).abs()).fold(0.0f32, f32::max) * 255.0
                })
                .fold(0.0f32, f32::max)
        };
        eprintln!(
            "{model:?}: robust {:.2} levels ({:.0}% inliers), least squares {:.2}; {}",
            err(&robust.f),
            100.0 * robust.inliers,
            err(&ls.f),
            robust.f.describe()
        );
        assert!(err(&robust.f) < 0.5, "{model:?} robust off by {} levels", err(&robust.f));
        assert!((robust.inliers - 0.4).abs() < 0.05, "inliers {}", robust.inliers);
        assert!(err(&ls.f) > 5.0, "least squares should be pulled off by the junk");
    }
}
