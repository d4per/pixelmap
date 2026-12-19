//! `--diagnose`: which per-particle signals tell where the relaxation went wrong?
//!
//! Every particle (grid node) of every pair is labelled from the ground truth:
//!
//! - `err`: its distance to the true match, source px (where the dataset has one);
//! - `nocorr`: it has no match: occluded, or its true match leaves photo2 (hpatches:
//!   outside the overlap);
//! - `edge`: the true flow has a discontinuity (second difference > 1 working px) within
//!   its disc: a motion edge or a crease the springs could smooth away;
//!
//! and each signal (all oriented "higher = more suspicious") is graded by its AUC at
//! telling `bad` (visible, err > 3 px), `nocorr` and `edge` particles from the others,
//! and by how well masking the most suspicious particles works: keeping, per image, as
//! many particles as pixelmap answered itself, how many are within 1 / 3 px?

use std::collections::VecDeque;
use std::fs;
use std::io::Write;
use std::sync::Arc;

use pixelmap::DensePhotoMap;
use spring_lab::field;
use spring_lab::pipeline::{initial, with_positions, Solved};
use spring_lab::relax::{self, System};

use crate::datasets::{self, Pair, Res};
use crate::{solve_cached, Args};

pub const SIGNALS: [&str; 18] = [
    "e",          // score (summed per-channel variance of the difference)
    "e_norm",     // e / (v1 + v2): ~ 1 - correlation, texture-normalised
    "low_tex1",   // -v1: photo1 disc variance
    "low_lam",    // -lam_min(H): weakest direction of the data stiffness
    "f_spring",   // |net spring force| / k, px
    "f_data",     // |data force| / k, px
    "strain",     // mean spring strain vs rest offsets, px
    "strain_max", // largest spring strain, px
    "broken",     // springs with robust weight < 0.25
    "pull",       // distance to the best score within ±4 px
    "gain",       // relative score drop there
    "drift",      // distance moved from the start (pixelmap / plain fill)
    "de",         // score now minus score at the start
    "e_ratio",    // e now / e at start
    "hole",       // size (nodes) of pixelmap's hole the node is in; 0: answered
    "dist",       // grid steps to the nearest node pixelmap answered
    "outside",    // px outside photo2
    "fb",         // forward-backward inconsistency of the relaxed maps, px (--fb)
];
const NS: usize = SIGNALS.len();

#[derive(Clone)]
struct Rec {
    img: u32,
    answered: bool,
    err: Option<f32>,
    err_off: Option<f32>,
    nocorr: Option<bool>,
    edge: Option<bool>,
    sig: [f32; NS],
}

impl Rec {
    fn visible_err(&self) -> Option<f32> {
        (self.nocorr == Some(false)).then_some(self.err).flatten()
    }
}

struct Relaxed {
    pos: Vec<[f32; 2]>,
    init: Vec<[f32; 2]>,
    diags: Vec<relax::NodeDiag>,
    e_init: Vec<f32>,
    e_final: Vec<f32>,
}

fn relax_quiet(s: &Solved, args: &Args, start: Option<&[[f32; 2]]>) -> Relaxed {
    let f1 = field::Field1::new(s.off.photo1(), args.blur);
    let mut f2 = field::Field2::new(s.off.photo2(), args.blur);
    f2.exact = !args.central;
    let (gw, gh) = s.off.grid_dimensions();
    let cell = s.off.grid_cell_size();
    let (mut init, dw) = initial(&s.off, &s.plain, args.p.filled_data);
    if let Some(st) = start {
        init = st.to_vec();
    }
    let mut sys = System::new(&f1, &f2, gw, gh, cell, init.clone(), dw, args.p.clone());
    sys.run(|_, _| {});
    let diags = sys.diagnostics(4);
    let e_init = relax::scores(&f1, &f2, gw, gh, cell, args.p.radius, &init);
    let e_final = relax::scores(&f1, &f2, gw, gh, cell, args.p.radius, &sys.pos);
    Relaxed { pos: sys.pos.clone(), init, diags, e_init, e_final }
}

/// Size of the 8-connected hole of unanswered nodes each node is in (0: answered), and
/// grid distance (chessboard) to the nearest answered node.
fn holes(ans: &[bool], gw: usize, gh: usize) -> (Vec<u32>, Vec<u32>) {
    let n = gw * gh;
    let nb = |i: usize| {
        let (x, y) = ((i % gw) as i32, (i / gw) as i32);
        (-1..=1).flat_map(move |dy| (-1..=1).map(move |dx| (x + dx, y + dy))).filter_map(move |(xx, yy)| {
            (xx >= 0 && yy >= 0 && (xx as usize) < gw && (yy as usize) < gh && (xx, yy) != (x, y))
                .then(|| yy as usize * gw + xx as usize)
        })
    };
    let mut size = vec![0u32; n];
    let mut seen = vec![false; n];
    for s in 0..n {
        if ans[s] || seen[s] {
            continue;
        }
        let mut comp = vec![s];
        seen[s] = true;
        let mut k = 0;
        while k < comp.len() {
            let i = comp[k];
            k += 1;
            for j in nb(i) {
                if !ans[j] && !seen[j] {
                    seen[j] = true;
                    comp.push(j);
                }
            }
        }
        for &i in &comp {
            size[i] = comp.len() as u32;
        }
    }
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    for i in 0..n {
        if ans[i] {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        for j in nb(i) {
            if dist[j] == u32::MAX {
                dist[j] = dist[i] + 1;
                q.push_back(j);
            }
        }
    }
    let far = (gw.max(gh)) as u32;
    (size, dist.into_iter().map(|d| d.min(far)).collect())
}

fn records(ds: &str, img: u32, pair: &Pair, s: &Solved, rel: &Relaxed, fb: Option<&DensePhotoMap>, radius: i32) -> Vec<Rec> {
    let (gw, gh) = s.off.grid_dimensions();
    let cell = s.off.grid_cell_size() as f32;
    let scale = s.off.dimensions().0 as f32 / pair.img1.width() as f32;
    let (w2w, h2w) = (s.off.photo2().width(), s.off.photo2().height());
    let (w2s, h2s) = (pair.img2.width() as f32, pair.img2.height() as f32);
    let ans: Vec<bool> = (0..gw * gh)
        .map(|i| {
            let (a, b) = s.off.grid_coordinates(i % gw, i / gw);
            a.is_finite() && b.is_finite()
        })
        .collect();
    let (hole, dist) = holes(&ans, gw, gh);
    let rr = ((radius as f32 + 1.0) / scale).ceil() as i32;
    let mut out = Vec::with_capacity(gw * gh);
    for i in 0..gw * gh {
        let (x, y) = (i % gw, i / gw);
        let g = [x as f32 * cell, y as f32 * cell];
        let src = [g[0] / scale, g[1] / scale];
        let (sx, sy) = (src[0].round() as i32, src[1].round() as i32);
        if sx < 0 || sy < 0 || sx as usize >= pair.width || sy as usize >= pair.height {
            continue;
        }
        let si = sy as usize * pair.width + sx as usize;
        let p = rel.pos[i];
        let (mut err, mut err_off, mut nocorr, mut edge) = (None, None, None, None);
        if pair.valid[si] {
            let gt = pair.gt[si];
            let t = [src[0] + gt[0], src[1] + gt[1]];
            err = Some((p[0] / scale - t[0]).hypot(p[1] / scale - t[1]));
            let (a, b) = s.off.grid_coordinates(x, y);
            if a.is_finite() && b.is_finite() {
                err_off = Some((a / scale - t[0]).hypot(b / scale - t[1]));
            }
            let out_frame = t[0] < 0.0 || t[1] < 0.0 || t[0] > w2s - 1.0 || t[1] > h2s - 1.0;
            let occ = pair.noc.as_ref().is_some_and(|n| !n[si]);
            nocorr = Some(out_frame || occ);
            // A discontinuity, not a smooth change: the largest second difference of the
            // true flow along x or y within the disc, working px.
            let mut jump = 0.0f32;
            let at = |xx: i32, yy: i32| -> Option<[f32; 2]> {
                (xx >= 0 && yy >= 0 && (xx as usize) < pair.width && (yy as usize) < pair.height)
                    .then(|| yy as usize * pair.width + xx as usize)
                    .filter(|&k| pair.valid[k])
                    .map(|k| pair.gt[k])
            };
            for dy in -rr..=rr {
                for dx in -rr..=rr {
                    let (xx, yy) = (sx + dx, sy + dy);
                    let Some(c) = at(xx, yy) else { continue };
                    for (ax, ay) in [(1, 0), (0, 1)] {
                        if let (Some(l), Some(r)) = (at(xx - ax, yy - ay), at(xx + ax, yy + ay)) {
                            let d = [l[0] - 2.0 * c[0] + r[0], l[1] - 2.0 * c[1] + r[1]];
                            jump = jump.max(d[0].hypot(d[1]) * scale);
                        }
                    }
                }
            }
            edge = Some(jump > 1.0);
        } else if ds.starts_with("hpatches") {
            nocorr = Some(true);
        }
        let d = rel.diags[i];
        let worst = f32::MAX;
        let ok = d.valid;
        let pick = |v: f32| if ok && v.is_finite() { v } else { worst };
        let outside = {
            let ox = (-p[0]).max(p[0] - (w2w as f32 - 1.0)).max(0.0);
            let oy = (-p[1]).max(p[1] - (h2w as f32 - 1.0)).max(0.0);
            ox.hypot(oy)
        };
        let (ei, ef) = (rel.e_init[i], rel.e_final[i]);
        let fbv = match fb {
            None => 0.0,
            Some(m) => match m.lookup(p[0], p[1]) {
                Some((qx, qy)) => (qx - g[0]).hypot(qy - g[1]),
                None => worst,
            },
        };
        let sig = [
            pick(d.e),
            pick(d.e / (d.v1 + d.v2 + 2e-4)),
            pick(-d.v1),
            pick(-d.lam_min),
            d.f_spring,
            pick(d.f_data),
            d.strain_sum,
            d.strain_max,
            d.broken as f32,
            pick(d.pull),
            pick(d.gain),
            (p[0] - rel.init[i][0]).hypot(p[1] - rel.init[i][1]),
            if ef.is_finite() && ei.is_finite() { ef - ei } else { worst },
            if ef.is_finite() && ei.is_finite() { ef / (ei + 1e-5) } else { worst },
            hole[i] as f32,
            dist[i] as f32,
            outside,
            fbv,
        ];
        out.push(Rec { img, answered: ans[i], err, err_off, nocorr, edge, sig });
    }
    out
}

/// Mann-Whitney AUC: chance a random positive scores above a random negative (ties half).
fn auc(pairs: &mut [(f32, bool)]) -> Option<f64> {
    let pos = pairs.iter().filter(|p| p.1).count();
    let neg = pairs.len() - pos;
    if pos < 20 || neg < 20 {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0f64;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let r = (i + j + 1) as f64 / 2.0; // ranks are 1-based
        rank_sum += r * pairs[i..j].iter().filter(|p| p.1).count() as f64;
        i = j;
    }
    Some((rank_sum - pos as f64 * (pos as f64 + 1.0) / 2.0) / (pos as f64 * neg as f64))
}

fn fmt_auc(a: Option<f64>) -> String {
    a.map_or("     -".into(), |v| format!("{:6.3}", v))
}

/// Keeps, per image, the `keep` least suspicious nodes by `score`; returns PCK1, PCK3
/// over all nodes with ground truth, and the share of kept nodes that are bad (> 3 px).
fn sparsify(recs: &[Rec], score: impl Fn(&Rec) -> f32, keep: &dyn Fn(u32) -> usize) -> (f64, f64, f64) {
    let mut by_img: std::collections::BTreeMap<u32, Vec<&Rec>> = Default::default();
    for r in recs.iter().filter(|r| r.err.is_some()) {
        by_img.entry(r.img).or_default().push(r);
    }
    let (mut n, mut p1, mut p3, mut kept, mut bad) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (img, mut v) in by_img {
        n += v.len();
        v.sort_by(|a, b| score(a).total_cmp(&score(b)));
        for r in v.iter().take(keep(img)) {
            let e = r.err.unwrap();
            p1 += (e < 1.0) as usize;
            p3 += (e < 3.0) as usize;
            bad += (e >= 3.0) as usize;
            kept += 1;
        }
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    (pct(p1, n), pct(p3, n), pct(bad, kept))
}

fn analyse(ds: &str, recs: &[Rec], fb: bool) {
    let vis: Vec<&Rec> = recs.iter().filter(|r| r.visible_err().is_some()).collect();
    let known: Vec<&Rec> = recs.iter().filter(|r| r.nocorr.is_some()).collect();
    let n_bad = vis.iter().filter(|r| r.err.unwrap() > 3.0).count();
    let n_noc = known.iter().filter(|r| r.nocorr == Some(true)).count();
    let n_edge = vis.iter().filter(|r| r.edge == Some(true)).count();
    let filled_noc = known.iter().filter(|r| !r.answered && r.nocorr == Some(true)).count();
    let filled = known.iter().filter(|r| !r.answered).count();
    println!(
        "\n== {ds}: {} nodes, {} visible with gt ({:.1}% bad > 3 px), {} with known correspondence ({:.1}% none), {:.1}% of visible at edges; pixelmap left {} unanswered, {:.1}% of them have no match",
        recs.len(),
        vis.len(),
        100.0 * n_bad as f64 / vis.len().max(1) as f64,
        known.len(),
        100.0 * n_noc as f64 / known.len().max(1) as f64,
        100.0 * n_edge as f64 / vis.len().max(1) as f64,
        filled,
        100.0 * filled_noc as f64 / filled.max(1) as f64
    );
    println!(
        "{:<11} | {:^20} | {:^20} | {:^13} | {:^6}",
        "", "AUC bad (vis, >3px)", "AUC no match", "AUC reject", "AUC"
    );
    println!(
        "{:<11} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>6}",
        "signal", "all", "answ", "filled", "all", "answ", "filled", "all", "answ", "edge"
    );
    for k in 0..NS {
        if SIGNALS[k] == "fb" && !fb {
            continue;
        }
        let bad = |f: &dyn Fn(&Rec) -> bool| {
            let mut v: Vec<(f32, bool)> = vis.iter().filter(|r| f(r)).map(|r| (r.sig[k], r.err.unwrap() > 3.0)).collect();
            auc(&mut v)
        };
        let noc = |f: &dyn Fn(&Rec) -> bool| {
            let mut v: Vec<(f32, bool)> = known.iter().filter(|r| f(r)).map(|r| (r.sig[k], r.nocorr == Some(true))).collect();
            auc(&mut v)
        };
        // Reject-worthy: no match, or visible and > 3 px off.
        let rej = |f: &dyn Fn(&Rec) -> bool| {
            let mut v: Vec<(f32, bool)> = known
                .iter()
                .filter(|r| f(r) && (r.nocorr == Some(true) || r.err.is_some()))
                .map(|r| (r.sig[k], r.nocorr == Some(true) || r.err.unwrap() > 3.0))
                .collect();
            auc(&mut v)
        };
        let mut ev: Vec<(f32, bool)> = vis.iter().map(|r| (r.sig[k], r.edge == Some(true))).collect();
        println!(
            "{:<11} | {} {} {} | {} {} {} | {} {} | {}",
            SIGNALS[k],
            fmt_auc(bad(&|_| true)),
            fmt_auc(bad(&|r| r.answered)),
            fmt_auc(bad(&|r| !r.answered)),
            fmt_auc(noc(&|_| true)),
            fmt_auc(noc(&|r| r.answered)),
            fmt_auc(noc(&|r| !r.answered)),
            fmt_auc(rej(&|_| true)),
            fmt_auc(rej(&|r| r.answered)),
            fmt_auc(auc(&mut ev)),
        );
    }

    // The damage at edges: pixelmap vs relaxed on the nodes pixelmap answered.
    println!("  edges, on visible nodes pixelmap answered: PCK1 / PCK3 (source px)");
    for (name, want) in [("edge", true), ("non-edge", false)] {
        let v: Vec<&&Rec> = vis.iter().filter(|r| r.answered && r.edge == Some(want) && r.err_off.is_some()).collect();
        let pc = |f: &dyn Fn(&Rec) -> f32, t: f32| 100.0 * v.iter().filter(|r| f(r) < t).count() as f64 / v.len().max(1) as f64;
        println!(
            "    {:<9} n {:>7}: pixelmap {:5.1} / {:5.1}   relaxed {:5.1} / {:5.1}",
            name,
            v.len(),
            pc(&|r| r.err_off.unwrap(), 1.0),
            pc(&|r| r.err_off.unwrap(), 3.0),
            pc(&|r| r.err.unwrap(), 1.0),
            pc(&|r| r.err.unwrap(), 3.0)
        );
    }

    // Masking at pixelmap's own coverage (per image).
    let mut answered_per: std::collections::BTreeMap<u32, usize> = Default::default();
    for r in recs.iter().filter(|r| r.err.is_some() && r.answered) {
        *answered_per.entry(r.img).or_default() += 1;
    }
    let keep_off = |img: u32| *answered_per.get(&img).unwrap_or(&0);
    let keep_all = |_: u32| usize::MAX;
    println!("  masking: kept at pixelmap's coverage per image; PCK over all nodes with gt, share of kept > 3 px");
    let off = {
        let gt: Vec<&Rec> = recs.iter().filter(|r| r.err.is_some()).collect();
        let pct = |t: f32| 100.0 * gt.iter().filter(|r| r.err_off.is_some_and(|e| e < t)).count() as f64 / gt.len().max(1) as f64;
        let ans = gt.iter().filter(|r| r.err_off.is_some()).count();
        let bad = gt.iter().filter(|r| r.err_off.is_some_and(|e| e >= 3.0)).count();
        (pct(1.0), pct(3.0), 100.0 * bad as f64 / ans.max(1) as f64)
    };
    let row = |name: &str, (a, b, c): (f64, f64, f64)| println!("    {:<20} PCK1 {:6.2}  PCK3 {:6.2}  bad {:6.2}", name, a, b, c);
    row("pixelmap (off)", off);
    row("relaxed, unmasked", sparsify(recs, |_| 0.0, &keep_all));
    row("relaxed, oracle", sparsify(recs, |r| r.err.unwrap(), &keep_off));
    for k in 0..NS {
        if SIGNALS[k] == "fb" && !fb {
            continue;
        }
        // Ties (hole = 0, broken = 0) are broken by the score.
        row(&format!("relaxed, by {}", SIGNALS[k]), sparsify(recs, |r| r.sig[k] + 1e-6 * r.sig[1].min(1e3), &keep_off));
    }
}

fn dump(path: &std::path::Path, ds: &str, recs: &[Rec], first: bool) -> Res<()> {
    let mut f = fs::OpenOptions::new().create(true).append(!first).write(true).truncate(first).open(path)?;
    if first {
        writeln!(f, "dataset,img,answered,err,err_off,nocorr,edge,{}", SIGNALS.join(","))?;
    }
    let o = |v: Option<f32>| v.map_or(String::new(), |x| format!("{x:.3}"));
    let b = |v: Option<bool>| v.map_or(String::new(), |x| (x as u8).to_string());
    for r in recs {
        let sig: Vec<String> = r.sig.iter().map(|v| if *v == f32::MAX { "inf".into() } else { format!("{v:.5}") }).collect();
        writeln!(f, "{ds},{},{},{},{},{},{},{}", r.img, r.answered as u8, o(r.err), o(r.err_off), b(r.nocorr), b(r.edge), sig.join(","))?;
    }
    Ok(())
}

pub fn run(a: &Args) -> Res<()> {
    let mut first = true;
    for ds in &a.datasets {
        let mut specs = datasets::list(ds)?;
        if let Some(l) = a.limit {
            let step = (specs.len() / l.max(1)).max(1);
            specs = specs.into_iter().step_by(step).take(l).collect();
        }
        let mut recs = Vec::new();
        for (k, spec) in specs.iter().enumerate() {
            let pair = datasets::load(spec)?;
            let (i1, i2) = (Arc::new(pair.img1.clone()), Arc::new(pair.img2.clone()));
            let dir = a.cache.join(format!("{:?}", a.quality).to_lowercase()).join(ds);
            let s = solve_cached(&i1, &i2, a.quality, &dir.join(format!("{}.bin", pair.name)))?;
            let rel = relax_quiet(&s, a, None);
            let rmap = if a.fb {
                let rs = solve_cached(&i2, &i1, a.quality, &dir.join(format!("{}_rev.bin", pair.name)))?;
                let rr = relax_quiet(&rs, a, None);
                Some(with_positions(&rs.off, &rr.pos))
            } else {
                None
            };
            recs.extend(records(ds, k as u32, &pair, &s, &rel, rmap.as_ref(), a.p.radius));
            if !a.quiet {
                eprintln!("  {ds} {}", pair.name);
            }
        }
        analyse(ds, &recs, a.fb);
        if let Some(p) = &a.dump {
            dump(p, ds, &recs, first)?;
            first = false;
        }
    }
    Ok(())
}
