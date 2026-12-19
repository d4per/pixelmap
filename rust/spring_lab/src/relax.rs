//! The particle system.
//!
//! Every grid node `i` of photo1 (at `g_i = (gx, gy) * cell`) is a particle at `p_i` in
//! photo2. It feels:
//!
//! - a **data force**, minus the gradient of pixelmap's patch score made continuous: the
//!   summed per-channel variance of `I1(g_i + o) - I2(p_i + J_i o)` over a disc of offsets
//!   `o`, with photo2 sampled bilinearly. In the same pass we accumulate the Gauss-Newton
//!   stiffness `H_i`, the "how much texture does this particle see" tensor;
//! - **springs** to its 8 grid neighbours, either vector springs
//!   (`k (p_j - p_i - r_ij)`, rest *offsets*) or scalar ones (`k (|p_j - p_i| - L_ij)`,
//!   rest *lengths*), optionally robust (Geman-McClure, so an over-stretched spring
//!   weakens and in effect breaks) and optionally weakened across photo1 edges.
//!
//! `J_i`, the particle's affine matrix, is not a state of its own: it is the weighted
//! least-squares fit to where its neighbours sit.
//!
//! Integration is damped semi-implicit Euler with dt = 1 and a per-particle mass equal
//! to its own stiffness (data + springs). That is Jacobi preconditioning in physical
//! clothes: every particle settles in about the same number of steps however much
//! texture it sees, so one global time step is stable.
//!
//! After the particles settle, each spring's rest offset (or length) becomes the average
//! of the current offsets of the parallel springs around it ("plasticity"), the
//! Jacobians are refitted, and it all runs again.

use rayon::prelude::*;

use crate::field::{Field1, Field2};

/// The four springs a node owns, to `i + DIRS[d]`. The other four of its eight are owned
/// by the neighbours on the other side.
pub const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpringKind {
    Vector,
    Length,
}

#[derive(Clone, Debug)]
pub struct Params {
    /// Disc radius of the data term, working pixels.
    pub radius: i32,
    /// Spring constant, relative to the median data stiffness `trace(H)` of the map.
    pub k: f32,
    /// Fraction of the velocity lost per step.
    pub damping: f32,
    /// Maximum steps per settle.
    pub inner: usize,
    /// Settle / plastic-update rounds.
    pub outer: usize,
    /// A settle ends when at most `settled_share` of the particles move more than this
    /// (working px per step).
    pub tol: f32,
    pub settled_share: f32,
    /// Geman-McClure scale of the spring strain in working px; `None`: plain springs.
    pub robust: Option<f32>,
    /// Spring weight `exp(-|dc|^2 / edge^2)` for a photo1 colour step `dc` (RGB in 0..1)
    /// between its ends; `None`: no edge weight.
    pub edge: Option<f32>,
    pub springs: SpringKind,
    /// Update rest offsets between rounds. Off: rest offsets stay at the initial map.
    pub plastic: bool,
    /// Refit Jacobians every N steps inside a settle as well; 0: only between rounds.
    pub jacobian_every: usize,
    /// Weight of the diagonal springs relative to the axis ones.
    pub diag_weight: f32,
    /// Factor on the data force of nodes pixelmap did not map itself.
    pub filled_data: f32,
    /// Multiplier on the mass; above 1 is more cautious.
    pub mass_scale: f32,
    /// Evaluate the data term every N steps and use its linearisation
    /// `f0 - H0 (p - p0)` in between.
    pub data_every: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            radius: 5,
            k: 0.3,
            damping: 0.3,
            inner: 15,
            outer: 16,
            tol: 0.01,
            settled_share: 0.001,
            robust: Some(2.0),
            edge: None,
            springs: SpringKind::Vector,
            plastic: true,
            jacobian_every: 0,
            diag_weight: 0.5,
            filled_data: 1.0,
            mass_scale: 1.0,
            data_every: 1,
        }
    }
}

/// What the data term says at one particle.
#[derive(Clone, Copy, Default, Debug)]
pub struct Data {
    /// `-dE/dp`.
    pub f: [f32; 2],
    /// Gauss-Newton `d2E/dp2` as `[xx, xy, yy]`.
    pub h: [f32; 3],
    /// The score itself.
    pub e: f32,
    /// Whether enough of the disc landed in both photos to say anything.
    pub valid: bool,
}

/// One settle / plastic round, for the log.
#[derive(Clone, Copy, Debug)]
pub struct Round {
    pub steps: usize,
    pub max_v: f32,
    pub e_data: f64,
    pub e_spring: f64,
    /// Share of springs whose robust weight is below 0.25 (strain above σ_s).
    pub broken: f32,
    /// Seconds in the integration steps, and in the plastic update + refit + energy.
    pub secs_steps: f64,
    pub secs_other: f64,
}

pub struct System<'a> {
    f1: &'a Field1,
    f2: &'a Field2,
    pub gw: usize,
    pub gh: usize,
    pub cell: i32,
    pub pos: Vec<[f32; 2]>,
    vel: Vec<[f32; 2]>,
    pub jac: Vec<[f32; 4]>,
    rest: Vec<[[f32; 2]; 4]>,
    rest_len: Vec<[f32; 4]>,
    has: Vec<[bool; 4]>,
    edge_w: Vec<[f32; 4]>,
    data_w: Vec<f32>,
    disc: Vec<(i32, i32)>,
    min_samples: usize,
    pub k_abs: f32,
    eps: f32,
    pub p: Params,
    /// The data term as last evaluated, and where: `(p0, data)`.
    lin: Vec<([f32; 2], Data)>,
    steps_done: usize,
}

#[inline]
fn lam_max(h: [f32; 3]) -> f32 {
    let tr = h[0] + h[2];
    let det = h[0] * h[2] - h[1] * h[1];
    let disc = (tr * tr * 0.25 - det).max(0.0).sqrt();
    (tr * 0.5 + disc).max(0.0)
}

#[inline]
fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn norm(a: [f32; 2]) -> f32 {
    a[0].hypot(a[1])
}

impl<'a> System<'a> {
    /// `init` must be finite at every node. `data_w` scales each node's data force.
    pub fn new(
        f1: &'a Field1,
        f2: &'a Field2,
        gw: usize,
        gh: usize,
        cell: usize,
        init: Vec<[f32; 2]>,
        data_w: Vec<f32>,
        p: Params,
    ) -> Self {
        assert_eq!(init.len(), gw * gh);
        assert!(init.iter().all(|q| q[0].is_finite() && q[1].is_finite()));
        let (disc, min_samples) = disc(p.radius);
        let n = gw * gh;
        let mut has = vec![[false; 4]; n];
        let mut rest = vec![[[0.0f32; 2]; 4]; n];
        let mut rest_len = vec![[0.0f32; 4]; n];
        for i in 0..n {
            for d in 0..4 {
                if let Some(b) = neighbour(gw, gh, i, d) {
                    has[i][d] = true;
                    rest[i][d] = sub(init[b], init[i]);
                    rest_len[i][d] = norm(rest[i][d]);
                }
            }
        }
        let cell = cell as i32;
        let edge_w = match p.edge {
            None => vec![[1.0f32; 4]; n],
            Some(s) => {
                let mean = |i: usize| {
                    let (x, y) = ((i % gw) as i32 * cell, (i / gw) as i32 * cell);
                    let mut acc = [0.0f32; 3];
                    let mut k = 0.0f32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(c) = f1.at(x + dx, y + dy) {
                                for ch in 0..3 {
                                    acc[ch] += c[ch];
                                }
                                k += 1.0;
                            }
                        }
                    }
                    acc.map(|a| a / k.max(1.0))
                };
                let means: Vec<[f32; 3]> = (0..n).map(mean).collect();
                (0..n)
                    .map(|i| {
                        let mut w = [1.0f32; 4];
                        for d in 0..4 {
                            if let Some(b) = neighbour(gw, gh, i, d) {
                                let dc: f32 = (0..3).map(|c| (means[b][c] - means[i][c]).powi(2)).sum();
                                w[d] = (-dc / (s * s)).exp();
                            }
                        }
                        w
                    })
                    .collect()
            }
        };
        let mut sys = System {
            f1,
            f2,
            gw,
            gh,
            cell,
            pos: init,
            vel: vec![[0.0; 2]; n],
            jac: vec![[1.0, 0.0, 0.0, 1.0]; n],
            rest,
            rest_len,
            has,
            edge_w,
            data_w,
            disc,
            min_samples,
            k_abs: 0.0,
            eps: 0.0,
            p,
            lin: vec![([0.0; 2], Data::default()); n],
            steps_done: 0,
        };
        sys.fit_jacobians();
        let mut traces: Vec<f32> = (0..n)
            .into_par_iter()
            .filter_map(|i| {
                let d = sys.data_at(i, sys.pos[i], sys.jac[i]);
                d.valid.then_some(d.h[0] + d.h[2])
            })
            .collect();
        let med = if traces.is_empty() {
            1.0
        } else {
            let m = traces.len() / 2;
            *traces.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
        };
        let med = if med > 0.0 { med } else { 1.0 };
        sys.k_abs = sys.p.k * med;
        sys.eps = 1e-3 * med;
        sys
    }

    /// The owner of the live spring `d` that ends at `i`.
    #[inline]
    fn back(&self, i: usize, d: usize) -> Option<usize> {
        back_neighbour(self.gw, self.gh, i, d).filter(|&a| self.has[a][d])
    }

    /// Takes the `flag`ged particles out: no data force, and no springs between them and
    /// the rest (springs among flagged particles stay, so they move as a sheet).
    pub fn cut(&mut self, flag: &[bool]) {
        for i in 0..self.pos.len() {
            if flag[i] {
                self.data_w[i] = 0.0;
            }
            for d in 0..4 {
                if let Some(b) = neighbour(self.gw, self.gh, i, d) {
                    if flag[i] != flag[b] {
                        self.has[i][d] = false;
                    }
                }
            }
        }
    }

    #[inline]
    fn node_xy(&self, i: usize) -> (i32, i32) {
        ((i % self.gw) as i32 * self.cell, (i / self.gw) as i32 * self.cell)
    }

    /// The data term of node `i` were it at `p` with matrix `j`.
    pub fn data_at(&self, i: usize, p: [f32; 2], j: [f32; 4]) -> Data {
        let (gx, gy) = self.node_xy(i);
        data_term(self.f1, self.f2, &self.disc, self.min_samples, gx, gy, p, j)
    }

    #[inline]
    fn robust_w(&self, e: f32) -> f32 {
        match self.p.robust {
            Some(s) => {
                let t = e / s;
                let q = 1.0 + t * t;
                1.0 / (q * q)
            }
            None => 1.0,
        }
    }

    #[inline]
    fn robust_rho(&self, e: f32) -> f32 {
        match self.p.robust {
            Some(s) => 0.5 * s * s * e * e / (s * s + e * e),
            None => 0.5 * e * e,
        }
    }

    #[inline]
    fn base(&self, a: usize, d: usize) -> f32 {
        let bw = if d >= 2 { self.p.diag_weight } else { 1.0 };
        self.k_abs * bw * self.edge_w[a][d]
    }

    /// The strain of spring `(a, d)` at `pos`: its residual vector (vector springs) or
    /// its length change along the unit vector a->b (length springs).
    #[inline]
    fn strain(&self, a: usize, d: usize, pos: &[[f32; 2]]) -> ([f32; 2], f32) {
        let b = neighbour(self.gw, self.gh, a, d).unwrap();
        let off = sub(pos[b], pos[a]);
        match self.p.springs {
            SpringKind::Vector => {
                let r = sub(off, self.rest[a][d]);
                (r, norm(r))
            }
            SpringKind::Length => {
                let l = norm(off).max(1e-6);
                let dl = l - self.rest_len[a][d];
                ([off[0] / l * dl, off[1] / l * dl], dl.abs())
            }
        }
    }

    /// Force on the owner `a` of spring `(a, d)` (the other end gets minus it), and the
    /// stiffness it adds to the mass of either end. That is the spring's full stiffness,
    /// not its robust weight times it: a particle whose springs have all broken and whose
    /// disc has left photo2 would otherwise have no mass, and fly off at the slightest
    /// force. Overestimating the mass only overdamps.
    #[inline]
    fn spring(&self, a: usize, d: usize, pos: &[[f32; 2]]) -> ([f32; 2], f32) {
        let (r, e) = self.strain(a, d, pos);
        let b = self.base(a, d);
        let s = b * self.robust_w(e);
        ([r[0] * s, r[1] * s], b)
    }

    /// Total spring force on node `i`, and its spring stiffness.
    fn spring_force(&self, i: usize, pos: &[[f32; 2]]) -> ([f32; 2], f32) {
        let mut f = [0.0f32; 2];
        let mut m = 0.0f32;
        for d in 0..4 {
            if self.has[i][d] {
                let (fs, s) = self.spring(i, d, pos);
                f = add(f, fs);
                m += s;
            }
            if let Some(a) = self.back(i, d) {
                let (fs, s) = self.spring(a, d, pos);
                f = sub(f, fs);
                m += s;
            }
        }
        (f, m)
    }

    /// Spring forces at every node, for the tests.
    #[cfg(test)]
    pub fn spring_forces(&self) -> Vec<[f32; 2]> {
        (0..self.pos.len()).map(|i| self.spring_force(i, &self.pos).0).collect()
    }

    /// One integration step; returns the largest velocity and how many particles moved
    /// more than `tol`.
    pub fn step(&mut self) -> (f32, usize) {
        let beta = 1.0 - self.p.damping;
        let fresh = self.steps_done % self.p.data_every.max(1) == 0;
        self.steps_done += 1;
        let pos = &self.pos;
        let out: Vec<([f32; 2], [f32; 2], Option<([f32; 2], Data)>)> = (0..pos.len())
            .into_par_iter()
            .map(|i| {
                let dw = self.data_w[i];
                let (mut f, mut m) = self.spring_force(i, pos);
                let mut lin = None;
                if dw > 0.0 {
                    let d = if fresh {
                        let d = self.data_at(i, pos[i], self.jac[i]);
                        lin = Some((pos[i], d));
                        d
                    } else {
                        // f0 - H0 (p - p0)
                        let (p0, d0) = self.lin[i];
                        let (dx, dy) = (pos[i][0] - p0[0], pos[i][1] - p0[1]);
                        Data {
                            f: [d0.f[0] - d0.h[0] * dx - d0.h[1] * dy, d0.f[1] - d0.h[1] * dx - d0.h[2] * dy],
                            ..d0
                        }
                    };
                    if d.valid {
                        f = add(f, [d.f[0] * dw, d.f[1] * dw]);
                        m += lam_max(d.h) * dw;
                    }
                }
                let m = m * self.p.mass_scale + self.eps;
                let v = [beta * self.vel[i][0] + f[0] / m, beta * self.vel[i][1] + f[1] / m];
                (add(pos[i], v), v, lin)
            })
            .collect();
        let mut max_v = 0.0f32;
        let mut moving = 0;
        for (i, (p, v, lin)) in out.into_iter().enumerate() {
            if let Some(l) = lin {
                self.lin[i] = l;
            }
            self.pos[i] = p;
            self.vel[i] = v;
            let s = norm(v);
            max_v = max_v.max(s);
            moving += (s > self.p.tol) as usize;
        }
        (max_v, moving)
    }

    /// Weighted least-squares fit of every node's 2x2 matrix to its neighbours' positions.
    /// A fit that is degenerate, folded or wildly scaled keeps the previous matrix.
    pub fn fit_jacobians(&mut self) {
        let c = self.cell as f32;
        let pos = &self.pos;
        let new: Vec<[f32; 4]> = (0..pos.len())
            .into_par_iter()
            .map(|i| {
                let mut a = [0.0f32; 4];
                let mut b = [0.0f32; 3];
                let mut acc = |dg: [f32; 2], dp: [f32; 2], w: f32| {
                    a[0] += w * dp[0] * dg[0];
                    a[1] += w * dp[0] * dg[1];
                    a[2] += w * dp[1] * dg[0];
                    a[3] += w * dp[1] * dg[1];
                    b[0] += w * dg[0] * dg[0];
                    b[1] += w * dg[0] * dg[1];
                    b[2] += w * dg[1] * dg[1];
                };
                for d in 0..4 {
                    let (dx, dy) = DIRS[d];
                    let dg = [dx as f32 * c, dy as f32 * c];
                    if self.has[i][d] {
                        let j = neighbour(self.gw, self.gh, i, d).unwrap();
                        let w = self.robust_w(self.strain(i, d, pos).1);
                        acc(dg, sub(pos[j], pos[i]), w);
                    }
                    if let Some(j) = self.back(i, d) {
                        let w = self.robust_w(self.strain(j, d, pos).1);
                        acc([-dg[0], -dg[1]], sub(pos[j], pos[i]), w);
                    }
                }
                let det = b[0] * b[2] - b[1] * b[1];
                if det <= 1e-6 * c.powi(4) {
                    return self.jac[i];
                }
                let inv = [b[2] / det, -b[1] / det, -b[1] / det, b[0] / det];
                let j = [
                    a[0] * inv[0] + a[1] * inv[2],
                    a[0] * inv[1] + a[1] * inv[3],
                    a[2] * inv[0] + a[3] * inv[2],
                    a[2] * inv[1] + a[3] * inv[3],
                ];
                let jdet = j[0] * j[3] - j[1] * j[2];
                let ok = jdet > 0.05
                    && j[0].hypot(j[1]) < 4.0
                    && j[2].hypot(j[3]) < 4.0
                    && j.iter().all(|v| v.is_finite());
                if ok {
                    j
                } else {
                    self.jac[i]
                }
            })
            .collect();
        self.jac = new;
    }

    /// Plasticity: every rest offset (length) becomes the average of the current offsets
    /// (lengths) of the parallel springs in the 3x3 block around it, weighted by their
    /// robust weight and, with robust springs, by how similar they are to its own.
    pub fn plastic_update(&mut self) {
        let n = self.pos.len();
        let (gw, gh) = (self.gw, self.gh);
        let mut off = vec![[[0.0f32; 2]; 4]; n];
        let mut wcur = vec![[0.0f32; 4]; n];
        for i in 0..n {
            for d in 0..4 {
                if let Some(b) = neighbour(gw, gh, i, d) {
                    off[i][d] = sub(self.pos[b], self.pos[i]);
                    wcur[i][d] = self.robust_w(self.strain(i, d, &self.pos).1) * self.edge_w[i][d];
                }
            }
        }
        let sigma = self.p.robust;
        let kind = self.p.springs;
        let upd: Vec<([[f32; 2]; 4], [f32; 4])> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % gw) as i32, (i / gw) as i32);
                let mut r = self.rest[i];
                let mut rl = self.rest_len[i];
                for d in 0..4 {
                    if !self.has[i][d] {
                        continue;
                    }
                    let own = off[i][d];
                    let own_l = norm(own);
                    let (mut sx, mut sy, mut sl, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (xx, yy) = (x + dx, y + dy);
                            if xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                                continue;
                            }
                            let k = yy as usize * gw + xx as usize;
                            if !self.has[k][d] {
                                continue;
                            }
                            let o = off[k][d];
                            let sim = match sigma {
                                Some(s) => {
                                    let e = match kind {
                                        SpringKind::Vector => norm(sub(o, own)),
                                        SpringKind::Length => norm(o) - own_l,
                                    };
                                    (-(e * e) / (2.0 * s * s)).exp()
                                }
                                None => 1.0,
                            };
                            let w = wcur[k][d].max(1e-6) * sim;
                            sx += w * o[0];
                            sy += w * o[1];
                            sl += w * norm(o);
                            sw += w;
                        }
                    }
                    r[d] = [sx / sw, sy / sw];
                    rl[d] = sl / sw;
                }
                (r, rl)
            })
            .collect();
        for (i, (r, rl)) in upd.into_iter().enumerate() {
            self.rest[i] = r;
            self.rest_len[i] = rl;
        }
    }

    /// Total data and spring energy, and the share of broken springs.
    pub fn energy(&self) -> (f64, f64, f32) {
        let ed: f64 = (0..self.pos.len())
            .into_par_iter()
            .map(|i| {
                let d = self.data_at(i, self.pos[i], self.jac[i]);
                if d.valid {
                    (d.e * self.data_w[i]) as f64
                } else {
                    0.0
                }
            })
            .sum();
        let mut es = 0.0f64;
        let (mut broken, mut total) = (0usize, 0usize);
        for i in 0..self.pos.len() {
            for d in 0..4 {
                if self.has[i][d] {
                    let e = self.strain(i, d, &self.pos).1;
                    es += (self.base(i, d) * self.robust_rho(e)) as f64;
                    total += 1;
                    broken += (self.robust_w(e) < 0.25) as usize;
                }
            }
        }
        (ed, es, broken as f32 / total.max(1) as f32)
    }

    /// The `n` fastest particles: index, speed, data valid, `lam_max(H)`, data weight,
    /// mass, position.
    pub fn fastest(&self, n: usize) -> Vec<(usize, f32, bool, f32, f32, f32, [f32; 2])> {
        let mut idx: Vec<usize> = (0..self.pos.len()).collect();
        idx.sort_by(|&a, &b| norm(self.vel[b]).total_cmp(&norm(self.vel[a])));
        idx.truncate(n);
        idx.into_iter()
            .map(|i| {
                let d = self.data_at(i, self.pos[i], self.jac[i]);
                let m = self.spring_force(i, &self.pos).1 + if d.valid { lam_max(d.h) * self.data_w[i] } else { 0.0 };
                (i, norm(self.vel[i]), d.valid, lam_max(d.h), self.data_w[i], m, self.pos[i])
            })
            .collect()
    }

    /// How many particles move faster than `v`.
    pub fn count_faster(&self, v: f32) -> usize {
        self.vel.iter().filter(|q| norm(**q) > v).count()
    }

    /// Robust weight of every spring, `NaN` where there is none.
    pub fn spring_weights(&self) -> Vec<[f32; 4]> {
        (0..self.pos.len())
            .map(|i| {
                let mut w = [f32::NAN; 4];
                for d in 0..4 {
                    if self.has[i][d] {
                        w[d] = self.robust_w(self.strain(i, d, &self.pos).1);
                    }
                }
                w
            })
            .collect()
    }

    /// `lam_max(H)` of every node at its current position (0 where invalid).
    pub fn data_stiffness(&self) -> Vec<f32> {
        (0..self.pos.len())
            .into_par_iter()
            .map(|i| {
                let d = self.data_at(i, self.pos[i], self.jac[i]);
                if d.valid {
                    lam_max(d.h)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Per-particle warning signals at the current state, for `spring_lab --diagnose`.
    /// `search`: half-width (working px) of the brute-force search for the particle's own
    /// best score around where it sits.
    pub fn diagnostics(&self, search: i32) -> Vec<NodeDiag> {
        let k = self.k_abs.max(1e-12);
        (0..self.pos.len())
            .into_par_iter()
            .map(|i| {
                let (gx, gy) = self.node_xy(i);
                let p = self.pos[i];
                let j = self.jac[i];
                let mut out = NodeDiag::default();
                let (fs, _) = self.spring_force(i, &self.pos);
                out.f_spring = norm(fs) / k;
                let mut nsp = 0;
                for d in 0..4 {
                    let mut one = |a: usize| {
                        let e = self.strain(a, d, &self.pos).1;
                        out.strain_sum += e;
                        out.strain_max = out.strain_max.max(e);
                        out.broken += (self.robust_w(e) < 0.25) as u8;
                        nsp += 1;
                    };
                    if self.has[i][d] {
                        one(i);
                    }
                    if let Some(a) = self.back(i, d) {
                        one(a);
                    }
                }
                out.strain_sum /= nsp.max(1) as f32;
                let s = patch_stats(self.f1, self.f2, &self.disc, self.min_samples, gx, gy, p, j);
                let Some(s) = s else { return out };
                let d = self.data_at(i, p, j);
                out.valid = d.valid;
                out.e = s.e;
                out.v1 = s.v1;
                out.v2 = s.v2;
                out.lam_min = lam_min(d.h);
                out.lam_max = lam_max(d.h);
                out.f_data = norm(d.f) / k;
                let mut best = (s.e, [0.0f32; 2]);
                for dy in -search..=search {
                    for dx in -search..=search {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let q = [p[0] + dx as f32, p[1] + dy as f32];
                        if let Some(t) = patch_stats(self.f1, self.f2, &self.disc, self.min_samples, gx, gy, q, j) {
                            if t.e < best.0 {
                                best = (t.e, [dx as f32, dy as f32]);
                            }
                        }
                    }
                }
                out.pull = norm(best.1);
                out.gain = if s.e > 0.0 { 1.0 - best.0 / s.e } else { 0.0 };
                out
            })
            .collect()
    }

    /// Settles, then updates rest offsets and Jacobians, `outer` times.
    pub fn run(&mut self, mut log: impl FnMut(usize, &Round)) -> Vec<Round> {
        let mut rounds = Vec::new();
        for outer in 0..self.p.outer {
            self.vel.iter_mut().for_each(|v| *v = [0.0; 2]);
            let mut steps = 0;
            let mut max_v = 0.0;
            let t0 = std::time::Instant::now();
            self.steps_done = 0;
            let allowed = (self.p.settled_share * self.pos.len() as f32) as usize;
            for s in 0..self.p.inner {
                let moving;
                (max_v, moving) = self.step();
                steps = s + 1;
                if self.p.jacobian_every > 0 && steps % self.p.jacobian_every == 0 {
                    self.fit_jacobians();
                }
                if moving <= allowed {
                    break;
                }
            }
            let secs_steps = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if self.p.plastic {
                self.plastic_update();
            }
            self.fit_jacobians();
            let (e_data, e_spring, broken) = self.energy();
            let secs_other = t1.elapsed().as_secs_f64();
            let r = Round { steps, max_v, e_data, e_spring, broken, secs_steps, secs_other };
            log(outer, &r);
            rounds.push(r);
        }
        rounds
    }
}

/// The data term of the photo1 node at `(gx, gy)` placed at `p` in photo2 with matrix
/// `j`, over the offsets of `disc`; invalid when fewer than `min_samples` of them land in
/// both photos.
#[allow(clippy::too_many_arguments)]
pub fn data_term(
f1: &Field1,
f2: &Field2,
disc: &[(i32, i32)],
min_samples: usize,
gx: i32,
gy: i32,
p: [f32; 2],
j: [f32; 4],
) -> Data {
    let mut n = 0usize;
    let mut sd = [0.0f32; 3];
    let mut sd2 = 0.0f32;
    let mut sdg = [[0.0f32; 2]; 3];
    let mut sg = [[0.0f32; 2]; 3];
    let mut sgg = [0.0f32; 3];
    for &(dx, dy) in disc {
        let Some(c1) = f1.at(gx + dx, gy + dy) else { continue };
        let (ox, oy) = (dx as f32, dy as f32);
        let qx = p[0] + j[0] * ox + j[1] * oy;
        let qy = p[1] + j[2] * ox + j[3] * oy;
        let Some(s) = f2.sample(qx, qy) else { continue };
        n += 1;
        for c in 0..3 {
            let d = c1[c] - s[c];
            let (gxv, gyv) = (s[3 + c], s[6 + c]);
            sd[c] += d;
            sd2 += d * d;
            sdg[c][0] += d * gxv;
            sdg[c][1] += d * gyv;
            sg[c][0] += gxv;
            sg[c][1] += gyv;
            sgg[0] += gxv * gxv;
            sgg[1] += gxv * gyv;
            sgg[2] += gyv * gyv;
        }
    }
    if n < min_samples {
        return Data::default();
    }
    let inv = 1.0 / n as f32;
    let mut e = sd2 * inv;
    let mut f = [0.0f32; 2];
    let mut h = sgg;
    for c in 0..3 {
        let mean = sd[c] * inv;
        e -= mean * mean;
        f[0] += sdg[c][0] - mean * sg[c][0];
        f[1] += sdg[c][1] - mean * sg[c][1];
        h[0] -= sg[c][0] * sg[c][0] * inv;
        h[1] -= sg[c][0] * sg[c][1] * inv;
        h[2] -= sg[c][1] * sg[c][1] * inv;
    }
    // Fade the force in with the share of the disc that landed in both photos, so a
    // particle whose disc crosses photo2's edge does not see its data term switch on
    // and off — that made such particles chatter forever.
    let share = n as f32 / disc.len() as f32;
    let fade = ((share - 0.5) / 0.25).clamp(0.0, 1.0);
    let s = 2.0 * inv * fade;
    Data { f: [f[0] * s, f[1] * s], h: [h[0] * s, h[1] * s, h[2] * s], e, valid: true }
}


/// Per-particle warning signals; see [`System::diagnostics`].
#[derive(Clone, Copy, Default, Debug)]
pub struct NodeDiag {
    /// The data term could be evaluated.
    pub valid: bool,
    /// The score, and the summed per-channel variance of the disc in photo1 and of its
    /// image in photo2 (texture).
    pub e: f32,
    pub v1: f32,
    pub v2: f32,
    /// Eigenvalues of the data stiffness `H`.
    pub lam_min: f32,
    pub lam_max: f32,
    /// |data force| and |net spring force|, divided by the spring constant: px of
    /// equivalent stretch.
    pub f_data: f32,
    pub f_spring: f32,
    /// Mean and largest strain of the particle's (up to 8) springs, px, and how many of
    /// them are broken (robust weight below 0.25).
    pub strain_sum: f32,
    pub strain_max: f32,
    pub broken: u8,
    /// How far (px) the best score within the search window lies, and the relative score
    /// drop there, `1 - e_best / e`.
    pub pull: f32,
    pub gain: f32,
}

/// Score and texture of one disc: `e` as in [`data_term`], plus the photo1 and photo2
/// variances (summed over channels).
#[derive(Clone, Copy, Debug)]
pub struct PatchStats {
    pub e: f32,
    pub v1: f32,
    pub v2: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn patch_stats(
    f1: &Field1,
    f2: &Field2,
    disc: &[(i32, i32)],
    min_samples: usize,
    gx: i32,
    gy: i32,
    p: [f32; 2],
    j: [f32; 4],
) -> Option<PatchStats> {
    let mut n = 0usize;
    let (mut s1, mut s2, mut sd) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
    let (mut q1, mut q2, mut qd) = (0.0f32, 0.0f32, 0.0f32);
    for &(dx, dy) in disc {
        let Some(c1) = f1.at(gx + dx, gy + dy) else { continue };
        let (ox, oy) = (dx as f32, dy as f32);
        let Some(c2) = f2.sample(p[0] + j[0] * ox + j[1] * oy, p[1] + j[2] * ox + j[3] * oy) else { continue };
        n += 1;
        for c in 0..3 {
            let d = c1[c] - c2[c];
            s1[c] += c1[c];
            s2[c] += c2[c];
            sd[c] += d;
            q1 += c1[c] * c1[c];
            q2 += c2[c] * c2[c];
            qd += d * d;
        }
    }
    if n < min_samples {
        return None;
    }
    let inv = 1.0 / n as f32;
    let var = |q: f32, s: [f32; 3]| (q * inv - s.iter().map(|v| (v * inv).powi(2)).sum::<f32>()).max(0.0);
    Some(PatchStats { e: var(qd, sd), v1: var(q1, s1), v2: var(q2, s2) })
}

#[inline]
fn lam_min(h: [f32; 3]) -> f32 {
    let tr = h[0] + h[2];
    let det = h[0] * h[2] - h[1] * h[1];
    let disc = (tr * tr * 0.25 - det).max(0.0).sqrt();
    (tr * 0.5 - disc).max(0.0)
}

/// The disc of offsets a data term of radius `r` compares, and how many of them must land
/// in both photos for it to count.
pub fn disc(r: i32) -> (Vec<(i32, i32)>, usize) {
    let d: Vec<(i32, i32)> = (-r..=r)
        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
        .filter(|(dx, dy)| dx * dx + dy * dy <= r * r)
        .collect();
    let min = d.len() / 2;
    (d, min)
}

/// The affine matrix of node `i` least-squares fitted to where its answered neighbours
/// sit (identity if it has too few, or the fit is degenerate, folded or extreme).
pub fn fitted_jacobian(pos: &[[f32; 2]], gw: usize, gh: usize, cell: usize, i: usize) -> [f32; 4] {
    let c = cell as f32;
    let ok = |i: usize| pos[i][0].is_finite() && pos[i][1].is_finite();
    let (x, y) = ((i % gw) as i32, (i / gw) as i32);
    let mut a = [0.0f32; 4];
    let mut b = [0.0f32; 3];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (xx, yy) = (x + dx, y + dy);
            if (dx, dy) == (0, 0) || xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                continue;
            }
            let j = yy as usize * gw + xx as usize;
            if !ok(j) {
                continue;
            }
            let dg = [dx as f32 * c, dy as f32 * c];
            let dp = sub(pos[j], pos[i]);
            a[0] += dp[0] * dg[0];
            a[1] += dp[0] * dg[1];
            a[2] += dp[1] * dg[0];
            a[3] += dp[1] * dg[1];
            b[0] += dg[0] * dg[0];
            b[1] += dg[0] * dg[1];
            b[2] += dg[1] * dg[1];
        }
    }
    let det = b[0] * b[2] - b[1] * b[1];
    if det > 1e-6 * c.powi(4) {
        let inv = [b[2] / det, -b[1] / det, -b[1] / det, b[0] / det];
        let j = [
            a[0] * inv[0] + a[1] * inv[2],
            a[0] * inv[1] + a[1] * inv[3],
            a[2] * inv[0] + a[3] * inv[2],
            a[2] * inv[1] + a[3] * inv[3],
        ];
        let jdet = j[0] * j[3] - j[1] * j[2];
        if jdet > 0.05 && j[0].hypot(j[1]) < 4.0 && j[2].hypot(j[3]) < 4.0 && j.iter().all(|v| v.is_finite()) {
            return j;
        }
    }
    [1.0, 0.0, 0.0, 1.0]
}

/// One particle's patch: its score and its mean colour in each photo.
#[derive(Clone, Copy, Debug)]
pub struct Patch {
    /// The data term's energy (summed per-channel variance of the colour difference over
    /// the disc, lower is better); `NaN` where the node has no position or too little of
    /// its disc lands in both photos.
    pub e: f32,
    /// Mean colour (0..1) of the disc in photo1, and of its affine image in photo2.
    pub m1: [f32; 3],
    pub m2: [f32; 3],
    /// Some channel of some sample in either photo is (nearly) black or white: the patch
    /// may be clipped, and its colours say little about a colour function.
    pub clipped: bool,
}

impl Patch {
    pub fn valid(&self) -> bool {
        self.e.is_finite()
    }
}

/// The [`Patch`] of every node at `pos`, each with the affine matrix fitted to its
/// neighbours ([`fitted_jacobian`]).
pub fn patches(f1: &Field1, f2: &Field2, gw: usize, gh: usize, cell: usize, radius: i32, pos: &[[f32; 2]]) -> Vec<Patch> {
    const LOW: f32 = 0.01;
    const HIGH: f32 = 0.98;
    let (disc, min_samples) = disc(radius);
    let none = Patch { e: f32::NAN, m1: [f32::NAN; 3], m2: [f32::NAN; 3], clipped: false };
    (0..gw * gh)
        .into_par_iter()
        .map(|i| {
            let p = pos[i];
            if !(p[0].is_finite() && p[1].is_finite()) {
                return none;
            }
            let jac = fitted_jacobian(pos, gw, gh, cell, i);
            let (gx, gy) = ((i % gw) as i32 * cell as i32, (i / gw) as i32 * cell as i32);
            let d = data_term(f1, f2, &disc, min_samples, gx, gy, p, jac);
            if !d.valid {
                return none;
            }
            let (mut s1, mut s2, mut n) = ([0.0f32; 3], [0.0f32; 3], 0usize);
            let mut clipped = false;
            for &(dx, dy) in &disc {
                let Some(c1) = f1.at(gx + dx, gy + dy) else { continue };
                let (ox, oy) = (dx as f32, dy as f32);
                let Some(c2) = f2.sample(p[0] + jac[0] * ox + jac[1] * oy, p[1] + jac[2] * ox + jac[3] * oy) else { continue };
                n += 1;
                for c in 0..3 {
                    s1[c] += c1[c];
                    s2[c] += c2[c];
                    clipped |= c1[c] <= LOW || c1[c] >= HIGH || c2[c] <= LOW || c2[c] >= HIGH;
                }
            }
            let inv = 1.0 / n.max(1) as f32;
            Patch { e: d.e, m1: s1.map(|v| v * inv), m2: s2.map(|v| v * inv), clipped }
        })
        .collect()
}

/// The patch score of every node at `pos` (see [`Patch::e`]).
pub fn scores(f1: &Field1, f2: &Field2, gw: usize, gh: usize, cell: usize, radius: i32, pos: &[[f32; 2]]) -> Vec<f32> {
    patches(f1, f2, gw, gh, cell, radius, pos).iter().map(|p| p.e).collect()
}

/// The node at `i + DIRS[d]`, if inside the grid.
#[inline]
pub fn neighbour(gw: usize, gh: usize, i: usize, d: usize) -> Option<usize> {
    let (x, y) = ((i % gw) as i32 + DIRS[d].0, (i / gw) as i32 + DIRS[d].1);
    (x >= 0 && y >= 0 && (x as usize) < gw && (y as usize) < gh).then(|| y as usize * gw + x as usize)
}

/// The node at `i - DIRS[d]` (the owner of the spring `d` that ends at `i`), if inside.
#[inline]
pub fn back_neighbour(gw: usize, gh: usize, i: usize, d: usize) -> Option<usize> {
    let (x, y) = ((i % gw) as i32 - DIRS[d].0, (i / gw) as i32 - DIRS[d].1);
    (x >= 0 && y >= 0 && (x as usize) < gw && (y as usize) < gh).then(|| y as usize * gw + x as usize)
}
