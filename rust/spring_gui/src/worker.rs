//! The background job: pixelmap (unless its result can be reused), then the relaxation
//! one round at a time, reporting after each so the GUI can show it live. The relaxation
//! has up to three phases: the main one; optionally flagging suspicious particles,
//! cutting them loose and settling the rest again; optionally a second, softer stage
//! started from the result (so a stiff first stage can fill and smooth, and the soft one
//! give corners back).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use pixelmap::{Photo, Quality};
use spring_lab::field::{Field1, Field2};
use spring_lab::pipeline::{initial, solve_with, Solved};
use spring_lab::relax::{patches, NodeDiag, Params, Patch, Round, System};
use spring_lab::suspect::{self, Rule};

/// What decides pixelmap's result: when it is unchanged, the last solve is reused.
#[derive(Clone, PartialEq, Debug)]
pub struct SolveKey {
    pub photo1: String,
    pub photo2: String,
    pub quality: Quality,
    pub max_round_trip: f32,
}

/// Flag suspicious particles after the main phase, cut them loose (no data force, no
/// springs to the rest) and settle the rest again.
#[derive(Clone)]
pub struct Flagging {
    pub on: bool,
    pub rule: Rule,
    /// Rounds to settle after the cut.
    pub cut_outer: usize,
}

/// A second relaxation started from the first one's result.
#[derive(Clone)]
pub struct Stage2 {
    pub on: bool,
    pub k: f32,
    pub robust: Option<f32>,
    pub outer: usize,
}

pub const DEFAULT_RULE: &str = "dist>0&e_norm>0.3";

#[derive(Clone)]
pub struct Settings {
    pub quality: Quality,
    pub max_round_trip: f32,
    pub blur: f32,
    pub exact_gradient: bool,
    pub p: Params,
    pub flag: Flagging,
    pub stage2: Stage2,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            quality: Quality::High,
            max_round_trip: 2.0,
            blur: 0.5,
            exact_gradient: true,
            p: Params::default(),
            flag: Flagging { on: false, rule: DEFAULT_RULE.parse().unwrap(), cut_outer: 8 },
            stage2: Stage2 { on: false, k: 0.3, robust: Some(2.0), outer: 16 },
        }
    }
}

/// The stiff → cut → soft combination that scored best in spring_lab's remedy runs:
/// k 10, robust 20; flag `DEFAULT_RULE`, cut, 8 rounds; second stage k 0.3, robust 2, 16
/// rounds.
pub fn apply_preset(st: &mut Settings) {
    st.p.k = 10.0;
    st.p.robust = Some(20.0);
    st.flag = Flagging { on: true, rule: DEFAULT_RULE.parse().unwrap(), cut_outer: 8 };
    st.stage2 = Stage2 { on: true, k: 0.3, robust: Some(2.0), outer: 16 };
}

/// The per-particle warning signals at the end of a phase.
pub struct SignalData {
    pub diags: Vec<NodeDiag>,
    /// Where each particle started (pixelmap's answer or its fill), and where it was.
    pub init: Vec<[f32; 2]>,
    pub pos: Vec<[f32; 2]>,
    /// Grid steps to the nearest particle pixelmap answered.
    pub dist: Vec<u32>,
    /// The flagged particles, once flagging has run.
    pub flags: Option<Vec<bool>>,
    pub gw: usize,
    pub gh: usize,
}

impl SignalData {
    pub fn inputs(&self) -> suspect::Inputs<'_> {
        suspect::Inputs { diags: &self.diags, pos: &self.pos, init: &self.init, dist: &self.dist, gw: self.gw, gh: self.gh }
    }
}

pub struct Job {
    pub photo1: Arc<Photo>,
    pub photo2: Arc<Photo>,
    pub key: SolveKey,
    pub settings: Settings,
    /// The previous solve, if its key matches.
    pub reuse: Option<Arc<Solved>>,
}

/// Which map: the relaxation's, or pixelmap's with or without its fill.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MapKind {
    Relaxed = 0,
    Plain = 1,
    Off = 2,
}

pub enum Msg {
    /// The patch of every particle of one map: its score (`NaN`: none, lower is better)
    /// and mean colours in both photos.
    Patches(MapKind, Arc<Vec<Patch>>),
    Status(String),
    /// Overall progress, 0..1.
    Progress(f32),
    Solved(Arc<Solved>, SolveKey),
    /// After relaxation round `k` of `of` (counted over all phases): the positions and
    /// spring weights then (`NaN`: no spring, or cut).
    Round { k: usize, of: usize, phase: &'static str, r: Round, pos: Vec<[f32; 2]>, weights: Vec<[f32; 4]> },
    Signals(Arc<SignalData>),
    Done { secs: f64 },
    Cancelled,
}

pub fn run(job: Job, tx: Sender<Msg>, ctx: eframe::egui::Context, cancel: Arc<AtomicBool>) {
    let send = |m: Msg| {
        let _ = tx.send(m);
        ctx.request_repaint();
    };
    let cancelled = || cancel.load(Ordering::Relaxed);

    // pixelmap gets the first half of the progress bar when it has to run.
    let reused = job.reuse.is_some();
    let solved = match job.reuse {
        Some(s) => {
            send(Msg::Status(format!("Reusing pixelmap's result ({:.2} s when solved)", s.secs)));
            s
        }
        None => {
            send(Msg::Status(format!("pixelmap ({:?})…", job.key.quality)));
            let s = solve_with(&job.photo1, &job.photo2, job.key.quality, job.key.max_round_trip, |done, total| {
                send(Msg::Progress(0.5 * done as f32 / total as f32));
                !cancelled()
            });
            match s {
                Some(s) => {
                    let s = Arc::new(s);
                    send(Msg::Status(format!("pixelmap done in {:.2} s", s.secs)));
                    s
                }
                None => {
                    send(Msg::Cancelled);
                    return;
                }
            }
        }
    };
    send(Msg::Solved(solved.clone(), job.key.clone()));

    let t = Instant::now();
    let st = &job.settings;
    let f1 = Field1::new(solved.off.photo1(), st.blur);
    let mut f2 = Field2::new(solved.off.photo2(), st.blur);
    f2.exact = st.exact_gradient;
    let (gw, gh) = solved.off.grid_dimensions();
    let (init, dw) = initial(&solved.off, &solved.plain, st.p.filled_data);
    let cell = solved.off.grid_cell_size();
    let radius = st.p.radius;
    let pat = |pos: &[[f32; 2]]| Arc::new(patches(&f1, &f2, gw, gh, cell, radius, pos));
    for (kind, map) in [(MapKind::Off, &solved.off), (MapKind::Plain, &solved.plain)] {
        let pos: Vec<[f32; 2]> = (0..gw * gh)
            .map(|i| {
                let (x, y) = map.grid_coordinates(i % gw, i / gw);
                [x, y]
            })
            .collect();
        send(Msg::Patches(kind, pat(&pos)));
    }
    let answered: Vec<bool> = (0..gw * gh)
        .map(|i| {
            let (a, b) = solved.off.grid_coordinates(i % gw, i / gw);
            a.is_finite() && b.is_finite()
        })
        .collect();
    let dist = suspect::distance(&answered, gw, gh);
    let signals = |sys: &System, flags: Option<Vec<bool>>| {
        Msg::Signals(Arc::new(SignalData {
            diags: sys.diagnostics(4),
            init: init.clone(),
            pos: sys.pos.clone(),
            dist: dist.clone(),
            flags,
            gw,
            gh,
        }))
    };
    let total = st.p.outer
        + if st.flag.on { st.flag.cut_outer } else { 0 }
        + if st.stage2.on { st.stage2.outer } else { 0 };
    let base = if reused { 0.0 } else { 0.5 };
    let mut done = 0usize;
    // Runs `n` rounds of `sys` one at a time, reporting after each; false if cancelled.
    let mut phase = |sys: &mut System, n: usize, name: &'static str| -> bool {
        for _ in 0..n {
            if cancelled() {
                send(Msg::Cancelled);
                return false;
            }
            let r = sys.run(|_, _| {})[0];
            done += 1;
            send(Msg::Patches(MapKind::Relaxed, pat(&sys.pos)));
            send(Msg::Round { k: done, of: total, phase: name, r, pos: sys.pos.clone(), weights: sys.spring_weights() });
            send(Msg::Progress(base + (1.0 - base) * done as f32 / total.max(1) as f32));
        }
        true
    };
    // One round per `run`: equivalent to `outer` rounds in one call, but lets us report
    // and stop between them.
    let p = Params { outer: 1, ..st.p.clone() };
    let mut sys = System::new(&f1, &f2, gw, gh, cell, init.clone(), dw.clone(), p);
    send(Msg::Status(format!("relaxing {gw}×{gh} particles…")));
    send(Msg::Patches(MapKind::Relaxed, pat(&sys.pos)));
    send(Msg::Round {
        k: 0,
        of: total,
        phase: "start",
        r: Round { steps: 0, max_v: 0.0, e_data: 0.0, e_spring: 0.0, broken: 0.0, secs_steps: 0.0, secs_other: 0.0 },
        pos: sys.pos.clone(),
        weights: sys.spring_weights(),
    });
    if !phase(&mut sys, st.p.outer, "main") {
        return;
    }
    let mut flags = None;
    if st.flag.on {
        let diags = sys.diagnostics(4);
        let inp = suspect::Inputs { diags: &diags, pos: &sys.pos, init: &init, dist: &dist, gw, gh };
        let f = suspect::flags(&st.flag.rule, &inp);
        let n = f.iter().filter(|v| **v).count();
        send(Msg::Status(format!("flagged {n} particles ({:.1}%), cut loose; settling the rest…", 100.0 * n as f64 / f.len() as f64)));
        sys.cut(&f);
        send(signals(&sys, Some(f.clone())));
        if !phase(&mut sys, st.flag.cut_outer, "after cut") {
            return;
        }
        flags = Some(f);
    }
    if st.stage2.on {
        let p2 = Params { outer: 1, k: st.stage2.k, robust: st.stage2.robust, ..st.p.clone() };
        let mut s2 = System::new(&f1, &f2, gw, gh, cell, sys.pos.clone(), dw.clone(), p2);
        if let Some(f) = &flags {
            s2.cut(f);
        }
        send(Msg::Status(format!(
            "second stage: k {:.3}, robust {}…",
            st.stage2.k,
            st.stage2.robust.map_or("off".into(), |r| format!("{r:.2}"))
        )));
        if !phase(&mut s2, st.stage2.outer, "stage 2") {
            return;
        }
        sys = s2;
    }
    send(Msg::Status("computing the particle signals…".into()));
    send(signals(&sys, flags));
    send(Msg::Done { secs: t.elapsed().as_secs_f64() });
}
