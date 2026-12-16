//! The background job: pixelmap (unless its result can be reused), then the relaxation
//! one round at a time, reporting after each so the GUI can show it live.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use pixelmap::{Photo, Quality};
use spring_lab::field::{Field1, Field2};
use spring_lab::pipeline::{initial, solve_with, Solved};
use spring_lab::relax::{patches, Params, Patch, Round, System};

/// What decides pixelmap's result: when it is unchanged, the last solve is reused.
#[derive(Clone, PartialEq, Debug)]
pub struct SolveKey {
    pub photo1: String,
    pub photo2: String,
    pub quality: Quality,
    pub max_round_trip: f32,
}

#[derive(Clone)]
pub struct Settings {
    pub quality: Quality,
    pub max_round_trip: f32,
    pub blur: f32,
    pub exact_gradient: bool,
    pub p: Params,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { quality: Quality::High, max_round_trip: 2.0, blur: 0.5, exact_gradient: true, p: Params::default() }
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
    /// After relaxation round `k` of `of`: the positions and spring weights then.
    Round { k: usize, of: usize, r: Round, pos: Vec<[f32; 2]>, weights: Vec<[f32; 4]> },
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
    let rounds = st.p.outer;
    // One round per `run`: equivalent to `outer` rounds in one call, but lets us report
    // and stop between them.
    let p = Params { outer: 1, ..st.p.clone() };
    let mut sys = System::new(&f1, &f2, gw, gh, solved.off.grid_cell_size(), init, dw, p);
    send(Msg::Status(format!("relaxing {gw}×{gh} particles…")));
    send(Msg::Patches(MapKind::Relaxed, pat(&sys.pos)));
    send(Msg::Round {
        k: 0,
        of: rounds,
        r: Round { steps: 0, max_v: 0.0, e_data: 0.0, e_spring: 0.0, broken: 0.0, secs_steps: 0.0, secs_other: 0.0 },
        pos: sys.pos.clone(),
        weights: sys.spring_weights(),
    });
    let base = if reused { 0.0 } else { 0.5 };
    for k in 0..rounds {
        if cancelled() {
            send(Msg::Cancelled);
            return;
        }
        let r = sys.run(|_, _| {})[0];
        send(Msg::Patches(MapKind::Relaxed, pat(&sys.pos)));
        send(Msg::Round { k: k + 1, of: rounds, r, pos: sys.pos.clone(), weights: sys.spring_weights() });
        send(Msg::Progress(base + (1.0 - base) * (k + 1) as f32 / rounds as f32));
    }
    send(Msg::Done { secs: t.elapsed().as_secs_f64() });
}
