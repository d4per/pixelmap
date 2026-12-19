//! Flagging particles the relaxation probably got wrong, from signals it can see itself
//! (no ground truth): rules like `e_norm>0.5,dist>0&pull>2` (a particle is flagged when
//! any comma-separated term holds; a term is one or more `&`-joined conditions). See `spring_lab --diagnose` for how well each signal works.

use std::str::FromStr;

use crate::relax::NodeDiag;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sig {
    E,
    ENorm,
    Tex1,
    LamMin,
    FSpring,
    FData,
    Strain,
    StrainMax,
    Pull,
    Gain,
    Drift,
    Dist,
    Broken,
}

impl Sig {
    pub const ALL: [Sig; 13] = [
        Sig::E,
        Sig::ENorm,
        Sig::Tex1,
        Sig::LamMin,
        Sig::FSpring,
        Sig::FData,
        Sig::Strain,
        Sig::StrainMax,
        Sig::Broken,
        Sig::Pull,
        Sig::Gain,
        Sig::Drift,
        Sig::Dist,
    ];

    /// The name rules use.
    pub fn name(self) -> &'static str {
        match self {
            Sig::E => "e",
            Sig::ENorm => "e_norm",
            Sig::Tex1 => "tex1",
            Sig::LamMin => "lam_min",
            Sig::FSpring => "f_spring",
            Sig::FData => "f_data",
            Sig::Strain => "strain",
            Sig::StrainMax => "strain_max",
            Sig::Pull => "pull",
            Sig::Gain => "gain",
            Sig::Drift => "drift",
            Sig::Dist => "dist",
            Sig::Broken => "broken",
        }
    }

    /// One line on what it is and what it was found to tell (spring_lab --diagnose).
    pub fn describe(self) -> &'static str {
        match self {
            Sig::E => "Patch score (summed per-channel variance of the colour difference). Rises at motion edges; also with texture.",
            Sig::ENorm => "Score / (photo1 + photo2 patch variance) ≈ 1 − correlation. Best detector of no-match areas inside pixelmap's holes; also high in hard but correct areas.",
            Sig::Tex1 => "Photo1 patch variance (texture). Low in no-match areas and in flat surfaces alike.",
            Sig::LamMin => "Weakest eigenvalue of the data stiffness: how well the patch pins the particle in its worst direction. Low = textureless or an edge (aperture).",
            Sig::FSpring => "|net spring force| / k, px: tension. High at smoothed corners and next to no-match areas; NOT in no-match areas themselves.",
            Sig::FData => "|data force| / k, px: how hard the patch pulls the particle away from where the springs hold it.",
            Sig::Strain => "Mean spring strain vs the rest offsets, px: local non-smoothness. Best detector of wrong particles in matched areas and of motion edges.",
            Sig::StrainMax => "Largest strain of the particle's springs, px.",
            Sig::Broken => "Springs with robust weight below 0.25.",
            Sig::Pull => "Distance (px) to the best score within ±4 px: where the particle would rather be.",
            Sig::Gain => "Relative score drop at that best spot, 1 − e_best / e.",
            Sig::Drift => "Distance moved from the start (pixelmap's answer or its plain fill), px.",
            Sig::Dist => "Grid steps to the nearest particle pixelmap answered (0: answered). >0 = inside one of pixelmap's holes.",
        }
    }
}

impl FromStr for Sig {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "e" => Sig::E,
            "e_norm" => Sig::ENorm,
            "tex1" => Sig::Tex1,
            "lam_min" => Sig::LamMin,
            "f_spring" => Sig::FSpring,
            "f_data" => Sig::FData,
            "strain" => Sig::Strain,
            "strain_max" => Sig::StrainMax,
            "pull" => Sig::Pull,
            "gain" => Sig::Gain,
            "drift" => Sig::Drift,
            "dist" => Sig::Dist,
            "broken" => Sig::Broken,
            _ => return Err(format!("unknown signal {s}")),
        })
    }
}

/// One condition: `(signal, greater_than, threshold)`.
pub type Cond = (Sig, bool, f32);

/// Any of the terms, each all of its conditions.
#[derive(Clone, Debug, Default)]
pub struct Rule {
    pub terms: Vec<Vec<Cond>>,
    /// Grow the flagged set by this many grid steps (8-neighbourhood).
    pub dilate: usize,
}

impl FromStr for Rule {
    type Err = String;
    /// `sig>thr,sig<thr&sig>thr,...[,dilate=n]`
    fn from_str(s: &str) -> Result<Self, String> {
        let mut r = Rule::default();
        for t in s.split(',').filter(|t| !t.is_empty()) {
            if let Some(n) = t.strip_prefix("dilate=") {
                r.dilate = n.parse().map_err(|e| format!("{t}: {e}"))?;
                continue;
            }
            let mut term = Vec::new();
            for c in t.split('&') {
                let (gt, (a, b)) = match (c.split_once('>'), c.split_once('<')) {
                    (Some(p), _) => (true, p),
                    (_, Some(p)) => (false, p),
                    _ => return Err(format!("{c}: expected sig>thr or sig<thr")),
                };
                term.push((a.parse()?, gt, b.parse().map_err(|e| format!("{c}: {e}"))?));
            }
            r.terms.push(term);
        }
        Ok(r)
    }
}

/// What the rule looks at, per particle.
pub struct Inputs<'a> {
    pub diags: &'a [NodeDiag],
    pub pos: &'a [[f32; 2]],
    pub init: &'a [[f32; 2]],
    /// Grid steps to the nearest node pixelmap answered.
    pub dist: &'a [u32],
    pub gw: usize,
    pub gh: usize,
}

/// Signal `s` of particle `i` (`NaN` where its data term cannot be evaluated).
pub fn value(s: Sig, inp: &Inputs, i: usize) -> f32 {
    let d = &inp.diags[i];
    let need = |v: f32| if d.valid { v } else { f32::NAN };
    match s {
        Sig::E => need(d.e),
        Sig::ENorm => need(d.e / (d.v1 + d.v2 + 2e-4)),
        Sig::Tex1 => need(d.v1),
        Sig::LamMin => need(d.lam_min),
        Sig::FSpring => d.f_spring,
        Sig::FData => need(d.f_data),
        Sig::Strain => d.strain_sum,
        Sig::StrainMax => d.strain_max,
        Sig::Pull => need(d.pull),
        Sig::Gain => need(d.gain),
        Sig::Drift => (inp.pos[i][0] - inp.init[i][0]).hypot(inp.pos[i][1] - inp.init[i][1]),
        Sig::Dist => inp.dist[i] as f32,
        Sig::Broken => d.broken as f32,
    }
}

/// The flagged particles. A particle whose data term cannot be evaluated (its disc left
/// photo2) is always flagged.
pub fn flags(rule: &Rule, inp: &Inputs) -> Vec<bool> {
    let n = inp.diags.len();
    let mut f: Vec<bool> = (0..n)
        .map(|i| {
            !inp.diags[i].valid
                || rule.terms.iter().any(|term| {
                    term.iter().all(|&(s, gt, t)| {
                        let v = value(s, inp, i);
                        v.is_nan() || if gt { v > t } else { v < t }
                    })
                })
        })
        .collect();
    for _ in 0..rule.dilate {
        let prev = f.clone();
        for i in 0..n {
            if prev[i] {
                continue;
            }
            let (x, y) = ((i % inp.gw) as i32, (i / inp.gw) as i32);
            'n: for dy in -1..=1 {
                for dx in -1..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < inp.gw && (yy as usize) < inp.gh && prev[yy as usize * inp.gw + xx as usize] {
                        f[i] = true;
                        break 'n;
                    }
                }
            }
        }
    }
    f
}

/// Chessboard grid distance to the nearest `answered` node (capped at the grid size).
pub fn distance(answered: &[bool], gw: usize, gh: usize) -> Vec<u32> {
    let n = gw * gh;
    let mut dist = vec![u32::MAX; n];
    let mut q = std::collections::VecDeque::new();
    for i in 0..n {
        if answered[i] {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        let (x, y) = ((i % gw) as i32, (i / gw) as i32);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xx, yy) = (x + dx, y + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < gw && (yy as usize) < gh {
                    let j = yy as usize * gw + xx as usize;
                    if dist[j] == u32::MAX {
                        dist[j] = dist[i] + 1;
                        q.push_back(j);
                    }
                }
            }
        }
    }
    let far = gw.max(gh) as u32;
    dist.into_iter().map(|d| d.min(far)).collect()
}
