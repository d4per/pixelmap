//! A playground for the spring relaxation: load two photos, set every parameter, run,
//! and morph photo1 into photo2 with a slider.
//!
//! ```text
//! cargo run --release -p spring_gui -- [photo1.jpg photo2.jpg]
//! ```

mod morph;
mod scores;
mod worker;

use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use image::RgbaImage;
use pixelmap::{DensePhotoMap, Photo, ProcessingMode};
use spring_lab::pipeline::{with_positions, Solved};
use spring_lab::colour::{self, ColourFn, Fit, Model};
use spring_lab::relax::{Params, Patch, SpringKind};
use spring_lab::suspect::{self, Rule, Sig};

use morph::Morph;
use scores::{Norm, Stats};
use worker::{Job, MapKind, Msg, Settings, SignalData, SolveKey};

fn main() -> eframe::Result {
    let mut args: Vec<String> = Vec::new();
    let mut auto_run = false;
    let mut snapshot = None;
    let mut preset = false;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--run" => auto_run = true,
            "--snapshot" => snapshot = it.next(),
            "--preset" => preset = true,
            "-h" | "--help" => {
                println!("spring-gui [photo1 photo2] [--run] [--preset] [--snapshot out.png]\n  --run        start as soon as the photos are loaded\n  --preset     start from the stiff → cut → soft preset (with --snapshot also: save\n               out_signals.png, e_norm by rank with the flagged particles red, and\n               leave the flagged particles out of the frames)\n  --snapshot   no window: run with the default parameters and save the frames at\n               t = 0, 0.5 and 1 as out_t0.png, out_t05.png and out_t1.png, and the\n               relaxed particles' scores as out_scores_linear.png / out_scores_rank.png,\n               the colour function's misses as out_colour.png (per particle) and\n               out_colour_pixels.png (per pixel), and the colour-corrected\n               t = 1 frame as out_t1_corrected.png");
                return Ok(());
            }
            _ => args.push(a),
        }
    }
    if let Some(out) = snapshot {
        if let Err(e) = headless(&args, &out, preset) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 950.0])
            .with_title("Spring relaxation playground"),
        ..Default::default()
    };
    eframe::run_native(
        "spring_gui",
        options,
        Box::new(move |cc| {
            let mut app = App::default();
            if preset {
                app.apply_preset();
            }
            for (k, path) in args.iter().take(2).enumerate() {
                app.slots[k].path = path.clone();
                app.load(k, &cc.egui_ctx);
            }
            if auto_run {
                app.start(&cc.egui_ctx);
            }
            Ok(Box::new(app))
        }),
    )
}

#[derive(Default)]
struct Slot {
    path: String,
    img: Option<Arc<RgbaImage>>,
    thumb: Option<TextureHandle>,
    error: Option<String>,
}

impl MapKind {
    fn label(self) -> &'static str {
        match self {
            MapKind::Relaxed => "relaxed (springs)",
            MapKind::Plain => "pixelmap, plain fill",
            MapKind::Off => "pixelmap, no fill",
        }
    }
}

/// What the central panel shows.
#[derive(Clone, Copy, PartialEq, Debug)]
enum View {
    Morph,
    /// Every particle grey by its patch score.
    Scores,
    /// Every particle grey by how far the colour function misses its patch colour.
    Colour,
    /// Every particle grey by one of the relaxation's warning signals (higher = more
    /// suspicious), flagged ones optionally red.
    Signals,
}

/// What the signal view shows.
#[derive(Clone, Copy, PartialEq, Debug)]
enum SignalSel {
    Sig(Sig),
    /// The flagged particles only.
    Flagged,
}

impl SignalSel {
    fn label(self) -> String {
        match self {
            SignalSel::Sig(s) => s.name().to_string(),
            SignalSel::Flagged => "flagged".to_string(),
        }
    }
    fn index(self) -> u64 {
        match self {
            SignalSel::Sig(s) => Sig::ALL.iter().position(|x| *x == s).unwrap() as u64,
            SignalSel::Flagged => 99,
        }
    }
}

/// Signal values (higher = more suspicious; textures are negated so) for the view.
struct SignalVals {
    key: (SignalSel, u64),
    vals: Vec<f32>,
    stats: Option<Stats>,
}

/// The run's flagging rule as typed, and whether it parses.
fn parse_rule(text: &str) -> Result<Rule, String> {
    text.parse::<Rule>()
}

/// Colour of flagged particles in the signal view.
const FLAGGED: Color32 = Color32::from_rgb(230, 50, 40);

/// The colour function fitted to one map's patches or pixels, and each one's miss.
struct ColourState {
    /// (map, model, patch or morph version, per pixel) it was computed for.
    key: (MapKind, Model, u64, bool),
    fit: Option<Fit>,
    /// `|f(c1) - c2|` in 0..255 levels per particle (patch means), or per photo1 pixel;
    /// `NaN` without a patch / match.
    miss: Vec<f32>,
    stats: Option<Stats>,
}

struct App {
    slots: [Slot; 2],
    settings: Settings,
    robust_value: f32,
    edge_value: f32,
    robust2_value: f32,
    /// The flagging rule as typed, and its parse error.
    rule_text: String,
    rule_error: Option<String>,

    rx: Option<Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    running: bool,
    progress: f32,
    status: String,
    log: Vec<String>,

    solved: Option<(Arc<Solved>, SolveKey)>,
    relaxed: Option<(Vec<[f32; 2]>, Vec<[f32; 4]>)>,
    rounds: (usize, usize),

    kind: MapKind,
    t: f32,
    playing: bool,
    direction: f32,
    speed: f32,
    ping_pong: bool,
    blend: bool,
    fill_gaps: bool,
    point: usize,
    show_mesh: bool,
    mesh_step: usize,
    zoom: f32,
    fit: bool,

    morph: Option<Morph>,
    morph_dirty: bool,
    /// Bumped whenever `morph` is rebuilt.
    morph_version: u64,
    frame: Option<TextureHandle>,
    frame_key: Option<(f32, bool, bool, usize, Option<ColourFn>)>,

    show: View,
    /// Normalisation of the score view and of the colour view.
    norm: Norm,
    colour_norm: Norm,
    colour_model: Model,
    /// Morph photo1's colours through the colour function as t goes to 1.
    correct_colours: bool,
    /// The colour view per photo1 pixel (true) or per particle's patch means.
    colour_pixels: bool,
    /// Per map: the patches (score and mean colours) the scores came from.
    patches: [Option<Arc<Vec<Patch>>>; 3],
    colour: Option<ColourState>,
    /// Per map (indexed by `MapKind as usize`): scores, their statistics, and a counter
    /// bumped on every update.
    scores: [Option<(Vec<f32>, Option<Stats>)>; 3],
    score_version: [u64; 3],
    score_tex: Option<TextureHandle>,
    /// What the particle-view texture shows: t, view, map, norm, model, data version, per
    /// pixel, point size, fill gaps, selected signal, flagged in red, flagged hidden.
    score_key: Option<(f32, View, MapKind, Norm, Model, u64, bool, usize, bool, u64, bool, bool)>,
    /// The particle drawn at each pixel of the score frame.
    score_ids: Vec<u32>,

    /// The latest per-particle signals of the relaxed map, bumped version.
    signals: Option<Arc<SignalData>>,
    signal_version: u64,
    signal_sel: SignalSel,
    signal_norm: Norm,
    signal_vals: Option<SignalVals>,
    /// Draw flagged particles red in the particle views.
    highlight_flagged: bool,
    /// Leave flagged particles out of the relaxed map (morph, mesh, score view).
    hide_flagged: bool,
}

impl Default for App {
    fn default() -> Self {
        App {
            slots: Default::default(),
            settings: Settings::default(),
            robust_value: Params::default().robust.unwrap_or(2.0),
            edge_value: 0.1,
            robust2_value: 2.0,
            rule_text: worker::DEFAULT_RULE.to_string(),
            rule_error: None,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            running: false,
            progress: 0.0,
            status: "Load two photos and press Run.".into(),
            log: Vec::new(),
            solved: None,
            relaxed: None,
            rounds: (0, 0),
            kind: MapKind::Relaxed,
            t: 0.0,
            playing: false,
            direction: 1.0,
            speed: 0.5,
            ping_pong: true,
            blend: false,
            fill_gaps: true,
            point: 1,
            show_mesh: false,
            mesh_step: 2,
            zoom: 1.0,
            fit: true,
            morph: None,
            morph_dirty: false,
            morph_version: 0,
            frame: None,
            frame_key: None,
            show: View::Morph,
            norm: Norm::Linear,
            colour_norm: Norm::Cutoff,
            colour_model: Model::Affine,
            correct_colours: false,
            colour_pixels: true,
            patches: [None, None, None],
            colour: None,
            scores: [None, None, None],
            score_version: [0; 3],
            score_tex: None,
            score_key: None,
            score_ids: Vec::new(),
            signals: None,
            signal_version: 0,
            signal_sel: SignalSel::Sig(Sig::ENorm),
            signal_norm: Norm::Rank,
            signal_vals: None,
            highlight_flagged: true,
            hide_flagged: true,
        }
    }
}

/// Decodes `path`, turned upright by its EXIF orientation.
fn load_image(path: &str) -> Result<RgbaImage, String> {
    let reader = image::ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut dec = reader.into_decoder().map_err(|e| e.to_string())?;
    let orientation = image::ImageDecoder::orientation(&mut dec).map_err(|e| e.to_string())?;
    let mut img = image::DynamicImage::from_decoder(dec).map_err(|e| e.to_string())?;
    img.apply_orientation(orientation);
    Ok(img.to_rgba8())
}

fn photo_of(img: &RgbaImage) -> Result<Photo, String> {
    Photo::from_rgba(img.width() as usize, img.height() as usize, img.as_raw().clone()).map_err(|e| e.to_string())
}

/// The two photos pixelmap gets: photo2 is resized to photo1's size if they differ.
fn prepare(i1: &RgbaImage, i2: &RgbaImage, log: &mut Vec<String>) -> Result<(Arc<Photo>, Arc<Photo>), String> {
    let resized;
    let i2 = if i1.dimensions() != i2.dimensions() {
        log.push(format!(
            "photo2 is {}×{}, photo1 {}×{}: photo2 resized to match (pixelmap needs equal sizes)",
            i2.width(),
            i2.height(),
            i1.width(),
            i1.height()
        ));
        resized = image::imageops::resize(i2, i1.width(), i1.height(), image::imageops::FilterType::Triangle);
        &resized
    } else {
        i2
    };
    Ok((Arc::new(photo_of(i1)?), Arc::new(photo_of(i2)?)))
}

/// `--snapshot`: the GUI's worker and renderer without a window.
fn headless(args: &[String], out: &str, preset: bool) -> Result<(), String> {
    let [a, b] = args else { return Err("--snapshot needs two photos".into()) };
    let (i1, i2) = (load_image(a)?, load_image(b)?);
    let mut log = Vec::new();
    let (p1, p2) = prepare(&i1, &i2, &mut log)?;
    let mut settings = Settings::default();
    if preset {
        worker::apply_preset(&mut settings);
    }
    let key = SolveKey { photo1: a.clone(), photo2: b.clone(), quality: settings.quality, max_round_trip: settings.max_round_trip };
    let job = Job { photo1: p1, photo2: p2, key, settings, reuse: None };
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || worker::run(job, tx, egui::Context::default(), Arc::new(AtomicBool::new(false))));
    let (mut solved, mut pos, mut relaxed_scores, mut relaxed_patches) = (None, None, None, None);
    let mut signals: Option<Arc<SignalData>> = None;
    for m in rx {
        match m {
            Msg::Patches(kind, p) => {
                let v: Vec<f32> = p.iter().map(|p| p.e).collect();
                if let Some(st) = Stats::new(&v) {
                    println!(
                        "scores {kind:?}: {} scored, best {:.5}, median {:.5}, worst {:.5}",
                        st.scored, st.min, st.median, st.max
                    );
                }
                if kind == MapKind::Relaxed {
                    relaxed_scores = Some(v);
                    relaxed_patches = Some(p);
                }
            }
            Msg::Status(s) => println!("{s}"),
            Msg::Solved(s, _) => solved = Some(s),
            Msg::Round { k, of, r, pos: p, .. } => {
                if k > 0 {
                    println!("round {k}/{of}: {} steps, E_data {:.2}, broken {:.1}%", r.steps, r.e_data, 100.0 * r.broken);
                }
                pos = Some(p);
            }
            Msg::Done { secs } => println!("relaxation {secs:.2} s"),
            Msg::Signals(sd) => signals = Some(sd),
            Msg::Progress(_) | Msg::Cancelled => {}
        }
    }
    handle.join().map_err(|_| "worker panicked")?;
    let (solved, mut pos) = (solved.ok_or("no pixelmap result")?, pos.ok_or("no relaxation")?);
    let stem = out.strip_suffix(".png").unwrap_or(out);
    if let Some(sd) = &signals {
        let inp = sd.inputs();
        let v: Vec<f32> = (0..sd.diags.len()).map(|i| suspect::value(Sig::ENorm, &inp, i)).collect();
        let st = Stats::new(&v);
        let (gw, _) = solved.off.grid_dimensions();
        let (mut img, ids) = scores::render(&v, st.as_ref(), &pos, gw, solved.off.grid_cell_size(), solved.off.dimensions(), 0.0, Norm::Rank);
        if let Some(f) = &sd.flags {
            println!("flagged {} of {} particles", f.iter().filter(|x| **x).count(), f.len());
            for (px, &id) in img.pixels.iter_mut().zip(&ids) {
                if id != u32::MAX && f[id as usize] {
                    *px = FLAGGED;
                }
            }
            for (p, &fl) in pos.iter_mut().zip(f) {
                if fl {
                    *p = [f32::NAN; 2];
                }
            }
        }
        let [w, h] = img.size;
        let mut rgb = image::RgbImage::new(w as u32, h as u32);
        for (i, c) in img.pixels.iter().enumerate() {
            rgb.put_pixel((i % w) as u32, (i / w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
        }
        let path = format!("{stem}_signals.png");
        rgb.save(&path).map_err(|e| e.to_string())?;
        println!("saved {path}");
    }
    let morph = Morph::new(&with_positions(&solved.off, &pos));
    println!("working size {}×{}, answered {:.1}%", morph.w, morph.h, 100.0 * morph.coverage);
    if let Some(sc) = relaxed_scores {
        let st = Stats::new(&sc);
        let (gw, _) = solved.off.grid_dimensions();
        for (norm, tag) in [(Norm::Linear, "linear"), (Norm::Rank, "rank")] {
            let (img, _) = scores::render(&sc, st.as_ref(), &pos, gw, solved.off.grid_cell_size(), solved.off.dimensions(), 0.0, norm);
            let [w, h] = img.size;
            let mut rgb = image::RgbImage::new(w as u32, h as u32);
            for (i, c) in img.pixels.iter().enumerate() {
                rgb.put_pixel((i % w) as u32, (i / w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
            }
            let path = format!("{stem}_scores_{tag}.png");
            rgb.save(&path).map_err(|e| e.to_string())?;
            println!("saved {path}");
        }
    }
    let mut correction = None;
    if let Some(p) = relaxed_patches {
        let samples = colour::samples(&p);
        for model in Model::ALL {
            if let Some(f) = colour::fit(&samples, model, true) {
                println!(
                    "colour {:<6}: {}  ({:.1}% of {} patches inliers, σ {:.2}, cutoff {:.2} levels)",
                    model.name(),
                    f.f.describe(),
                    100.0 * f.inliers,
                    f.n,
                    255.0 * f.sigma,
                    255.0 * f.cutoff
                );
            }
        }
        if let Some(cs) = colour_state(&p, MapKind::Relaxed, Model::Affine, 0) {
            let (gw, _) = solved.off.grid_dimensions();
            let (img, _) = scores::render(&cs.miss, cs.stats.as_ref(), &pos, gw, solved.off.grid_cell_size(), solved.off.dimensions(), 0.0, Norm::Cutoff);
            let [w, h] = img.size;
            let mut rgb = image::RgbImage::new(w as u32, h as u32);
            for (i, c) in img.pixels.iter().enumerate() {
                rgb.put_pixel((i % w) as u32, (i / w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
            }
            let path = format!("{stem}_colour.png");
            rgb.save(&path).map_err(|e| e.to_string())?;
            println!("saved {path}");
            if let Some(f) = &cs.fit {
                // Which way the outliers miss: photo2 minus prediction, per channel.
                let mut d: [Vec<f32>; 3] = Default::default();
                for pt in p.iter().filter(|pt| pt.valid()) {
                    let q = f.f.apply(pt.m1);
                    let r = [pt.m2[0] - q[0], pt.m2[1] - q[1], pt.m2[2] - q[2]];
                    if (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() >= f.cutoff {
                        for c in 0..3 {
                            d[c].push(255.0 * r[c]);
                        }
                    }
                }
                let med = |v: &mut Vec<f32>| {
                    v.sort_by(|a, b| a.total_cmp(b));
                    v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
                };
                let n = d[0].len();
                let [r, g, b] = &mut d;
                println!("colour affine outliers: {n}, photo2 − prediction median ({:+.1}, {:+.1}, {:+.1}) levels", med(r), med(g), med(b));
            }
            correction = cs.fit.map(|f| f.f);
        }
    }
    {
        let t0 = std::time::Instant::now();
        let cs = pixel_colour_state(&morph, MapKind::Relaxed, Model::Affine, 0);
        let secs = t0.elapsed().as_secs_f64();
        if let (Some(f), Some(st)) = (&cs.fit, &cs.stats) {
            println!(
                "colour per pixel: {}  ({:.1}% of {} pixels inliers, σ {:.2}, cutoff {:.2} levels; miss median {:.2}; {:.2} s)",
                f.f.describe(),
                100.0 * f.inliers,
                f.n,
                255.0 * f.sigma,
                255.0 * f.cutoff,
                st.median,
                secs
            );
        }
        let img = morph.render_with(0.0, 1, true, scores::BACKGROUND, None, |i| match (cs.miss[i].is_finite(), &cs.stats) {
            (true, Some(st)) => Color32::from_gray((st.level(cs.miss[i], Norm::Cutoff) * 255.0).round() as u8),
            _ => scores::NO_SCORE,
        });
        let mut rgb = image::RgbImage::new(morph.w as u32, morph.h as u32);
        for (i, c) in img.pixels.iter().enumerate() {
            rgb.put_pixel((i % morph.w) as u32, (i / morph.w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
        }
        let path = format!("{stem}_colour_pixels.png");
        rgb.save(&path).map_err(|e| e.to_string())?;
        println!("saved {path}");
    }
    for (t, tag, correct) in [(0.0, "t0", None), (0.5, "t05", None), (1.0, "t1", None), (1.0, "t1_corrected", correction.as_ref())] {
        if tag == "t1_corrected" && correct.is_none() {
            continue;
        }
        let img = morph.render(t, false, 1, true, Color32::from_gray(20), correct);
        let mut rgb = image::RgbImage::new(morph.w as u32, morph.h as u32);
        for (i, c) in img.pixels.iter().enumerate() {
            rgb.put_pixel((i % morph.w) as u32, (i / morph.w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
        }
        let path = format!("{stem}_{tag}.png");
        rgb.save(&path).map_err(|e| e.to_string())?;
        println!("saved {path}");
    }
    Ok(())
}

/// The colour function of `model` fitted (robustly) to `patches`, and every particle's
/// miss; `None` without patches.
fn colour_state(patches: &[Patch], kind: MapKind, model: Model, version: u64) -> Option<ColourState> {
    let fit = colour::fit(&colour::samples(patches), model, true);
    let miss: Vec<f32> = match &fit {
        Some(f) => colour::residuals(patches, &f.f).iter().map(|r| 255.0 * r).collect(),
        None => vec![f32::NAN; patches.len()],
    };
    let mut stats = Stats::new(&miss);
    if let (Some(st), Some(f)) = (&mut stats, &fit) {
        // Black is a perfect prediction, not merely the best particle.
        st.min = 0.0;
        st.cutoff = 255.0 * f.cutoff;
    }
    Some(ColourState { key: (kind, model, version, false), fit, miss, stats })
}

/// At most this many pixels feed the per-pixel colour fit (evenly spread); the miss is
/// still computed for every pixel.
const MAX_PIXEL_SAMPLES: usize = 600_000;

/// The colour function of `model` fitted (robustly) to every answered, unclipped photo1
/// pixel and its match in photo2, and every pixel's miss.
fn pixel_colour_state(morph: &Morph, kind: MapKind, model: Model, version: u64) -> ColourState {
    let pairs = morph.pixel_pairs();
    let usable = pairs.iter().filter(|p| p.is_some_and(|p| !p.2)).count();
    let stride = usable.div_ceil(MAX_PIXEL_SAMPLES).max(1);
    let samples: Vec<colour::Sample> = pairs
        .iter()
        .filter_map(|p| p.filter(|p| !p.2))
        .step_by(stride)
        .map(|(m1, m2, _)| colour::Sample { m1, m2, w: 1.0 })
        .collect();
    let fit = colour::fit(&samples, model, true);
    let miss: Vec<f32> = match &fit {
        Some(f) => pairs
            .iter()
            .map(|p| match p {
                Some((c1, c2, _)) => {
                    let q = f.f.apply(*c1);
                    255.0 * ((q[0] - c2[0]).powi(2) + (q[1] - c2[1]).powi(2) + (q[2] - c2[2]).powi(2)).sqrt()
                }
                None => f32::NAN,
            })
            .collect(),
        None => vec![f32::NAN; pairs.len()],
    };
    let mut stats = Stats::new(&miss);
    if let (Some(st), Some(f)) = (&mut stats, &fit) {
        st.min = 0.0;
        st.cutoff = 255.0 * f.cutoff;
    }
    ColourState { key: (kind, model, version, true), fit, miss, stats }
}

/// A slider row of the parameter grid, with the same tooltip on label and slider.
fn row<T: egui::emath::Numeric>(ui: &mut egui::Ui, label: &str, v: &mut T, range: RangeInclusive<T>, log: bool, tip: &str) {
    ui.label(label).on_hover_text(tip);
    ui.add(egui::Slider::new(v, range).logarithmic(log)).on_hover_text(tip);
    ui.end_row();
}

impl App {
    fn load(&mut self, k: usize, ctx: &egui::Context) {
        let slot = &mut self.slots[k];
        slot.error = None;
        match load_image(slot.path.trim()) {
            Ok(img) => {
                let th = image::imageops::thumbnail(&img, 300, (300 * img.height() / img.width().max(1)).max(1));
                let ci = egui::ColorImage::from_rgba_unmultiplied([th.width() as usize, th.height() as usize], th.as_raw());
                slot.thumb = Some(ctx.load_texture(format!("thumb{k}"), ci, TextureOptions::LINEAR));
                slot.img = Some(Arc::new(img));
            }
            Err(e) => {
                slot.img = None;
                slot.thumb = None;
                slot.error = Some(e);
            }
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        let (Some(i1), Some(i2)) = (self.slots[0].img.clone(), self.slots[1].img.clone()) else {
            self.status = "Load both photos first.".into();
            return;
        };
        let (p1, p2) = match prepare(&i1, &i2, &mut self.log) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Cannot use the photos: {e}");
                return;
            }
        };
        let key = SolveKey {
            photo1: self.slots[0].path.trim().to_string(),
            photo2: self.slots[1].path.trim().to_string(),
            quality: self.settings.quality,
            max_round_trip: self.settings.max_round_trip,
        };
        let reuse = self.solved.as_ref().filter(|(_, k)| *k == key).map(|(s, _)| s.clone());
        if reuse.is_none() {
            self.solved = None;
            self.morph = None;
            self.frame = None;
            self.scores = [None, None, None];
            self.patches = [None, None, None];
        }
        self.scores[MapKind::Relaxed as usize] = None;
        self.patches[MapKind::Relaxed as usize] = None;
        self.relaxed = None;
        self.signals = None;
        self.signal_vals = None;
        self.rounds = (0, 0);
        self.morph_dirty = true;
        let job = Job { photo1: p1, photo2: p2, key, settings: self.settings.clone(), reuse };
        let (tx, rx) = mpsc::channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || worker::run(job, tx, ctx, cancel));
        self.rx = Some(rx);
        self.running = true;
        self.progress = 0.0;
        self.log.push(format!("── run: {}", describe(&self.settings)));
    }

    fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };
        let mut finished = false;
        while let Ok(m) = rx.try_recv() {
            match m {
                Msg::Status(s) => {
                    self.log.push(s.clone());
                    self.status = s;
                }
                Msg::Progress(p) => self.progress = p,
                Msg::Patches(kind, p) => {
                    let v: Vec<f32> = p.iter().map(|p| p.e).collect();
                    let st = Stats::new(&v);
                    self.scores[kind as usize] = Some((v, st));
                    self.patches[kind as usize] = Some(p);
                    self.score_version[kind as usize] += 1;
                }
                Msg::Solved(s, k) => {
                    self.solved = Some((s, k));
                    self.morph_dirty = true;
                }
                Msg::Round { k, of, phase, r, pos, weights } => {
                    self.rounds = (k, of);
                    if k > 0 {
                        self.log.push(format!(
                            "round {k}/{of} ({phase}): {} steps, E_data {:.2}, E_spring {:.3}, broken {:.1}%, {:.2} s",
                            r.steps,
                            r.e_data,
                            r.e_spring,
                            100.0 * r.broken,
                            r.secs_steps + r.secs_other
                        ));
                    }
                    self.relaxed = Some((pos, weights));
                    if self.kind == MapKind::Relaxed {
                        self.morph_dirty = true;
                    }
                }
                Msg::Signals(sd) => {
                    let flagged = sd.flags.is_some();
                    self.signals = Some(sd);
                    self.signal_version += 1;
                    if flagged && self.hide_flagged && self.kind == MapKind::Relaxed {
                        self.morph_dirty = true;
                    }
                }
                Msg::Done { secs } => {
                    self.status = format!("Done: relaxation took {secs:.2} s.");
                    self.log.push(self.status.clone());
                    self.progress = 1.0;
                    finished = true;
                }
                Msg::Cancelled => {
                    self.status = "Cancelled.".into();
                    self.log.push(self.status.clone());
                    finished = true;
                }
            }
        }
        if finished {
            self.running = false;
            self.rx = None;
        }
        if self.log.len() > 500 {
            self.log.drain(..self.log.len() - 500);
        }
    }

    /// The map the view shows, if it exists yet.
    fn current_map(&self) -> Option<DensePhotoMap> {
        let (s, _) = self.solved.as_ref()?;
        Some(match self.kind {
            MapKind::Off => s.off.clone(),
            MapKind::Plain => s.plain.clone(),
            MapKind::Relaxed => with_positions(&s.off, &self.relaxed_positions(self.hide_flagged)?),
        })
    }

    /// The flagged particles of the last run, if it flagged.
    fn flags(&self) -> Option<&[bool]> {
        self.signals.as_ref()?.flags.as_deref()
    }

    /// The relaxed positions, the flagged ones `NaN` if `masked`.
    fn relaxed_positions(&self, masked: bool) -> Option<Vec<[f32; 2]>> {
        let mut pos = self.relaxed.as_ref()?.0.clone();
        if masked {
            if let Some(f) = self.flags() {
                for (p, &fl) in pos.iter_mut().zip(f) {
                    if fl {
                        *p = [f32::NAN; 2];
                    }
                }
            }
        }
        Some(pos)
    }

    /// The stiff → cut → soft preset, in the settings and the controls showing them.
    fn apply_preset(&mut self) {
        worker::apply_preset(&mut self.settings);
        self.robust_value = self.settings.p.robust.unwrap_or(2.0);
        self.robust2_value = self.settings.stage2.robust.unwrap_or(2.0);
        self.rule_text = worker::DEFAULT_RULE.to_string();
        self.rule_error = None;
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.heading("Photos");
        for k in 0..2 {
            ui.label(if k == 0 { "Photo 1 (the points' colours)" } else { "Photo 2 (where they move to)" });
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.slots[k].path).desired_width(170.0).hint_text("path to .jpg / .png"));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let mut load = enter || ui.button("Load").clicked();
                if ui.button("Browse…").clicked() {
                    let mut dlg = rfd::FileDialog::new().add_filter("Images", &["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"]);
                    if let Some(dir) = std::path::Path::new(self.slots[1 - k].path.trim()).parent() {
                        if dir.is_dir() {
                            dlg = dlg.set_directory(dir);
                        }
                    }
                    if let Some(p) = dlg.pick_file() {
                        self.slots[k].path = p.display().to_string();
                        load = true;
                    }
                }
                if load {
                    self.load(k, &ctx);
                }
            });
            if let Some(e) = &self.slots[k].error {
                ui.colored_label(Color32::LIGHT_RED, e);
            }
            if let (Some(t), Some(img)) = (&self.slots[k].thumb, &self.slots[k].img) {
                ui.add(egui::Image::new(t).max_width(300.0));
                ui.small(format!("{}×{}", img.width(), img.height()));
            }
            ui.add_space(4.0);
        }
        if ui.button("⇄ Swap photos").clicked() {
            self.slots.swap(0, 1);
        }
        ui.separator();

        let st = &mut self.settings;
        egui::CollapsingHeader::new("pixelmap (the starting map)").default_open(true).show(ui, |ui| {
            egui::Grid::new("pm").num_columns(2).show(ui, |ui| {
                let tip = "pixelmap's preset. Its result is reused as long as photos, quality and round trip stay the same, so changing only the spring parameters re-runs just the relaxation.";
                ui.label("quality").on_hover_text(tip);
                egui::ComboBox::from_id_salt("quality").selected_text(st.quality.name()).show_ui(ui, |ui| {
                    for q in ProcessingMode::ALL {
                        ui.selectable_value(&mut st.quality, q, q.name());
                    }
                });
                ui.end_row();
                row(ui, "max round trip (px)", &mut st.max_round_trip, 0.25..=10.0, true,
                    "pixelmap drops cells whose forward-backward round trip misses by more than this (grid units). Dropped cells are where the plain fill and the springs take over.");
            });
        });

        egui::CollapsingHeader::new("Relaxation").default_open(true).show(ui, |ui| {
            egui::Grid::new("relax").num_columns(2).show(ui, |ui| {
                let p = &mut st.p;
                row(ui, "k (spring constant)", &mut p.k, 0.0..=10.0, true,
                    "Spring stiffness relative to the median texture stiffness of the map. Higher: smoother, more interpolation. 0 = no springs, each particle on its own.");
                let tip = "Geman-McClure scale (px): a spring stretched well beyond this from its rest offset loses its pull — it 'breaks', letting motion layers separate. Off: springs never break.";
                let mut on = p.robust.is_some();
                ui.checkbox(&mut on, "robust springs σ (px)").on_hover_text(tip);
                ui.add_enabled(on, egui::Slider::new(&mut self.robust_value, 0.25..=20.0).logarithmic(true)).on_hover_text(tip);
                p.robust = on.then_some(self.robust_value);
                ui.end_row();
                let tip = "Weakens springs whose ends differ in colour in photo1: weight exp(-|Δc|²/σ²), colours in 0..1. Off by default (was neutral in the benchmarks).";
                let mut on = p.edge.is_some();
                ui.checkbox(&mut on, "photo1 edge weight σ").on_hover_text(tip);
                ui.add_enabled(on, egui::Slider::new(&mut self.edge_value, 0.01..=1.0).logarithmic(true)).on_hover_text(tip);
                p.edge = on.then_some(self.edge_value);
                ui.end_row();
                let tip = "Vector springs pull towards a rest OFFSET (direction and length); length springs only towards a rest LENGTH (your original design; they can fold).";
                ui.label("spring type").on_hover_text(tip);
                egui::ComboBox::from_id_salt("springs")
                    .selected_text(match p.springs {
                        SpringKind::Vector => "vector (rest offsets)",
                        SpringKind::Length => "length (rest lengths)",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut p.springs, SpringKind::Vector, "vector (rest offsets)");
                        ui.selectable_value(&mut p.springs, SpringKind::Length, "length (rest lengths)");
                    });
                ui.end_row();
                let tip = "After each round, every rest offset becomes the average of the current offsets of the parallel springs around it. Off: rest offsets stay at the starting map.";
                ui.label("plastic rest offsets").on_hover_text(tip);
                ui.checkbox(&mut p.plastic, "").on_hover_text(tip);
                ui.end_row();
                row(ui, "rounds (outer)", &mut p.outer, 1..=200, true, "Settle / plastic-update rounds. Many short rounds worked better than few long ones.");
                row(ui, "steps per round (inner)", &mut p.inner, 1..=500, true, "Maximum integration steps before the plastic update.");
                row(ui, "damping", &mut p.damping, 0.01..=1.0, false, "Share of the velocity lost per step. 1 = no momentum (plain gradient descent).");
                row(ui, "patch radius (px)", &mut p.radius, 1..=15, false, "Radius of the disc each particle compares, in working pixels.");
                row(ui, "blur σ (px)", &mut st.blur, 0.0..=4.0, false, "Gaussian blur of both photos before the data term. Wider basin, less detail.");
                let tip = "Photo2's gradient as the exact derivative of the bilinear interpolation (faster, scored better) instead of interpolated central differences.";
                ui.label("exact gradient").on_hover_text(tip);
                ui.checkbox(&mut st.exact_gradient, "").on_hover_text(tip);
                ui.end_row();
                row(ui, "diagonal spring weight", &mut p.diag_weight, 0.0..=2.0, false, "Stiffness of the diagonal springs relative to the horizontal/vertical ones.");
                row(ui, "data weight on filled nodes", &mut p.filled_data, 0.0..=2.0, false, "Data force on nodes pixelmap left unanswered (they start from its fill). 0: only springs move them.");
                row(ui, "settle tolerance (px/step)", &mut p.tol, 0.001..=0.5, true, "A round ends early when at most 'settled share' of the particles move more than this per step.");
                row(ui, "settled share", &mut p.settled_share, 0.0..=0.1, false, "See settle tolerance.");
                row(ui, "Jacobian refit every N steps", &mut p.jacobian_every, 0..=50, false, "Refit each particle's affine matrix from its neighbours every N steps too; 0 = only between rounds.");
                row(ui, "mass scale", &mut p.mass_scale, 0.25..=10.0, true, "Mass is each particle's own stiffness times this. Above 1: slower but more cautious.");
                row(ui, "data term every N steps", &mut p.data_every, 1..=10, false, "Re-evaluate the patch score every N steps and use its linearisation in between (faster, scored worse).");
            });
            if ui.button("Reset relaxation parameters").clicked() {
                let q = (st.quality, st.max_round_trip);
                *st = Settings::default();
                (st.quality, st.max_round_trip) = q;
                self.robust_value = st.p.robust.unwrap_or(2.0);
                self.robust2_value = st.stage2.robust.unwrap_or(2.0);
                self.rule_text = worker::DEFAULT_RULE.to_string();
                self.rule_error = None;
            }
        });

        egui::CollapsingHeader::new("Flag suspicious particles").default_open(true).show(ui, |ui| {
            ui.checkbox(&mut st.flag.on, "after the main rounds: flag, cut loose, settle the rest")
                .on_hover_text("Flagged particles lose their data force and their springs to the others (so they stop tugging their neighbours), then the rest settles again. With 'hide flagged' (view) they are left out of the map: unanswered, like pixelmap's holes.");
            ui.add_enabled_ui(st.flag.on, |ui| {
                ui.horizontal(|ui| {
                    ui.label("rule");
                    let r = ui.add(egui::TextEdit::singleline(&mut self.rule_text).desired_width(190.0).font(egui::TextStyle::Monospace));
                    if r.changed() {
                        match parse_rule(&self.rule_text) {
                            Ok(rule) => {
                                st.flag.rule = rule;
                                self.rule_error = None;
                            }
                            Err(e) => self.rule_error = Some(e),
                        }
                    }
                    r.on_hover_text(format!(
                        "A particle is flagged when any comma-separated term holds; a term is conditions joined by &, like sig>0.3. Optional dilate=N grows the flagged set. Particles whose patch has left photo2 are always flagged.\n\nThe benchmark winner: {} (inside pixelmap's holes and a bad texture-normalised score).\n\nSignals: {}",
                        worker::DEFAULT_RULE,
                        Sig::ALL.iter().map(|s| s.name()).collect::<Vec<_>>().join(", ")
                    ));
                });
                if let Some(e) = &self.rule_error {
                    ui.colored_label(Color32::LIGHT_RED, e);
                }
                egui::Grid::new("flag").num_columns(2).show(ui, |ui| {
                    row(ui, "rounds after the cut", &mut st.flag.cut_outer, 0..=100, false, "Settle / plastic-update rounds of the others once the flagged particles are cut loose. 0: flag only.");
                });
            });
        });

        egui::CollapsingHeader::new("Second stage").default_open(true).show(ui, |ui| {
            ui.checkbox(&mut st.stage2.on, "then relax again, softer")
                .on_hover_text("A second relaxation started from the first one's result, its rest offsets reset to that shape. A stiff, hardly robust first stage fills holes and irons out jitter; a soft robust second stage lets sharp corners and motion edges come back.");
            ui.add_enabled_ui(st.stage2.on, |ui| {
                egui::Grid::new("stage2").num_columns(2).show(ui, |ui| {
                    row(ui, "k", &mut st.stage2.k, 0.0..=10.0, true, "Spring constant of the second stage. 0.1 scored best on kitti/sintel, 0.3 on hpatches/eth3d.");
                    let tip = "Robust spring scale of the second stage (px); small lets springs break at motion edges.";
                    let mut on = st.stage2.robust.is_some();
                    ui.checkbox(&mut on, "robust springs σ (px)").on_hover_text(tip);
                    ui.add_enabled(on, egui::Slider::new(&mut self.robust2_value, 0.25..=20.0).logarithmic(true)).on_hover_text(tip);
                    st.stage2.robust = on.then_some(self.robust2_value);
                    ui.end_row();
                    row(ui, "rounds", &mut st.stage2.outer, 1..=200, true, "Rounds of the second stage.");
                });
            });
        });
        if ui.button("Preset: stiff → cut → soft").on_hover_text(format!(
            "k 10, robust 20 for the main stage; flag '{}', cut, 8 rounds; second stage k 0.3, robust 2, 16 rounds. The best combination in the benchmarks (spring_lab remedy2.sh).",
            worker::DEFAULT_RULE
        )).clicked() {
            self.apply_preset();
        }
        ui.separator();
        ui.horizontal(|ui| {
            let ready = self.slots[0].img.is_some() && self.slots[1].img.is_some();
            let rule_ok = !(self.settings.flag.on && self.rule_error.is_some());
            if ui.add_enabled(!self.running && ready && rule_ok, egui::Button::new("▶ Run")).clicked() {
                self.start(&ctx);
            }
            if ui.add_enabled(self.running, egui::Button::new("■ Cancel")).clicked() {
                self.cancel.store(true, Ordering::Relaxed);
            }
        });
        if self.running {
            ui.add(egui::ProgressBar::new(self.progress).show_percentage());
        }
        ui.label(&self.status);
    }

    fn view(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("show:");
            ui.selectable_value(&mut self.show, View::Morph, "Morph");
            ui.selectable_value(&mut self.show, View::Scores, "Particle scores").on_hover_text(
                "Every particle as a square, grey by its patch score — how well its patch in photo1 matches photo2 where it sits (with its affine matrix fitted to its neighbours, the run's blur and patch radius). Black = best of this map, white = worst, blue = no score.",
            );
            ui.selectable_value(&mut self.show, View::Colour, "Colour prediction").on_hover_text(
                "Every particle as a square, grey by how far the colour function misses its patch: |f(mean colour in photo1) − mean colour in photo2 where it sits|. Black = predicted perfectly, white = totally wrong (by default: at or beyond the fit's outlier cutoff), blue = no patch.",
            );
            ui.selectable_value(&mut self.show, View::Signals, "Particle signals").on_hover_text(
                "The relaxed map's particles grey by a warning signal computed at the end of the run (higher = more suspicious, white), flagged particles red. Shows every particle, hidden or not.",
            );
            ui.separator();
            match self.show {
                View::Morph => {}
                View::Signals => {
                    egui::ComboBox::from_id_salt("signal").selected_text(self.signal_sel.label()).show_ui(ui, |ui| {
                        for s in Sig::ALL {
                            ui.selectable_value(&mut self.signal_sel, SignalSel::Sig(s), s.name()).on_hover_text(s.describe());
                        }
                        ui.selectable_value(&mut self.signal_sel, SignalSel::Flagged, "flagged").on_hover_text("White: flagged by the run's rule (when flagging was on).");
                    })
                    .response
                    .on_hover_text(match self.signal_sel {
                        SignalSel::Sig(s) => s.describe(),
                        SignalSel::Flagged => "The particles the run's rule flagged.",
                    });
                    egui::ComboBox::from_id_salt("snorm").selected_text(self.signal_norm.label()).show_ui(ui, |ui| {
                        for n in [Norm::Rank, Norm::Linear, Norm::Log] {
                            ui.selectable_value(&mut self.signal_norm, n, n.label());
                        }
                    });
                    ui.checkbox(&mut self.highlight_flagged, "flagged in red");
                }
                View::Scores => {
                    egui::ComboBox::from_id_salt("norm").selected_text(self.norm.label()).show_ui(ui, |ui| {
                        for n in [Norm::Linear, Norm::Rank, Norm::Log] {
                            ui.selectable_value(&mut self.norm, n, n.label());
                        }
                    })
                    .response
                    .on_hover_text("Linear: grey proportional to the score between the best and the worst particle. A few very bad particles leave the rest near black; rank and logarithmic spread the grey levels more evenly.");
                }
                View::Colour => {
                    egui::ComboBox::from_id_salt("cnorm").selected_text(self.colour_norm.label()).show_ui(ui, |ui| {
                        for n in [Norm::Cutoff, Norm::Linear, Norm::Rank, Norm::Log] {
                            ui.selectable_value(&mut self.colour_norm, n, n.label());
                        }
                    })
                    .response
                    .on_hover_text("Perfect → outlier cutoff: black = no miss, white = a miss the robust fit treats as an outlier (no weight). Linear: black = no miss, white = the worst miss. Rank / logarithmic: from the best to the worst particle.");
                }
            }
            if matches!(self.show, View::Morph | View::Colour) {
                ui.label("colour function");
                egui::ComboBox::from_id_salt("cmodel")
                    .selected_text(model_label(self.colour_model))
                    .show_ui(ui, |ui| {
                        for m in Model::ALL {
                            ui.selectable_value(&mut self.colour_model, m, model_label(m));
                        }
                    })
                    .response
                    .on_hover_text("Per channel, colours 0..1. Fitted robustly to the mean colours of the selected map's patches: from the mode of the samples, then Tukey-reweighted least squares, so junk matches get no weight. Clipped patches (any value ≤ 1% or ≥ 98%) are left out.");
            }
            if self.show == View::Colour {
                ui.selectable_value(&mut self.colour_pixels, true, "per pixel").on_hover_text(
                    "Every photo1 pixel grey by |f(its colour) − photo2's colour at its match| (bilinear), the function fitted to the pixels themselves. Moves with t like the morph; point size and fill gaps apply.",
                );
                ui.selectable_value(&mut self.colour_pixels, false, "per particle").on_hover_text(
                    "Every particle grey by how far the function misses its patch's mean colour, the function fitted to the patch means.",
                );
            }
            if self.show == View::Morph {
                ui.checkbox(&mut self.correct_colours, "colour-correct photo1")
                    .on_hover_text("Each point's colour moves from photo1's c to f(c) as t goes to 1, f the colour function fitted to this map.");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("map:");
            for k in [MapKind::Relaxed, MapKind::Plain, MapKind::Off] {
                if ui.selectable_value(&mut self.kind, k, k.label()).changed() {
                    self.morph_dirty = true;
                }
            }
            if ui
                .checkbox(&mut self.hide_flagged, "hide flagged")
                .on_hover_text("Leave the particles the run flagged out of the relaxed map: unanswered, like pixelmap's holes.")
                .changed()
                && self.kind == MapKind::Relaxed
            {
                self.morph_dirty = true;
            }
            ui.separator();
            ui.checkbox(&mut self.blend, "cross-fade colours to photo2")
                .on_hover_text("Off: every point keeps photo1's colour. On: its colour fades to photo2's at its match as t goes to 1.");
            ui.checkbox(&mut self.fill_gaps, "fill gaps")
                .on_hover_text("Each point covers the area up to its neighbours' positions (up to 6 px), so stretched regions show no background. Off: plain points — gaps then show where the map stretches.");
            ui.label("point size");
            ui.add(egui::Slider::new(&mut self.point, 1..=4));
            ui.separator();
            ui.checkbox(&mut self.show_mesh, "mesh").on_hover_text(
                "The particle grid moving with t. Relaxed map: green = spring intact, yellow = weakened, red = broken.",
            );
            ui.add_enabled(self.show_mesh, egui::Slider::new(&mut self.mesh_step, 1..=10).text("every n-th line"));
            ui.separator();
            if ui.add(egui::Slider::new(&mut self.zoom, 0.1..=8.0).logarithmic(true).text("zoom")).changed() {
                self.fit = false;
            }
            if ui.button("Fit").clicked() {
                self.fit = true;
            }
            if ui.add_enabled(self.solved.is_some(), egui::Button::new("Save frame…")).clicked() {
                let name = match self.show {
                    View::Morph => "morph.png",
                    View::Scores => "scores.png",
                    View::Colour => "colour.png",
                    View::Signals => "signals.png",
                };
                if let Some(path) = rfd::FileDialog::new().add_filter("PNG", &["png"]).set_file_name(name).save_file() {
                    match self.save_frame(&path.display().to_string(), self.t) {
                        Ok(()) => self.log.push(format!("saved {}", path.display())),
                        Err(e) => self.log.push(format!("could not save: {e}")),
                    }
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "⏸" } else { "▶" }).clicked() {
                self.playing = !self.playing;
            }
            ui.label("photo1");
            let w = (ui.available_width() - 330.0).max(150.0);
            ui.spacing_mut().slider_width = w;
            if ui.add(egui::Slider::new(&mut self.t, 0.0..=1.0).show_value(false)).changed() {
                self.playing = false;
            }
            ui.spacing_mut().slider_width = 100.0;
            ui.label(format!("photo2   t = {:.2}", self.t));
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=2.0).logarithmic(true).text("speed"));
            ui.checkbox(&mut self.ping_pong, "ping-pong");
        });
        if self.playing {
            let dt = ui.input(|i| i.stable_dt).min(0.1);
            self.t += self.direction * self.speed * dt;
            if self.t >= 1.0 {
                if self.ping_pong {
                    self.t = 1.0;
                    self.direction = -1.0;
                } else {
                    self.t = 0.0;
                }
            } else if self.t <= 0.0 {
                self.t = 0.0;
                self.direction = 1.0;
            }
            ui.ctx().request_repaint();
        }

        if self.show != View::Morph && self.solved.is_some() {
            self.particle_view(ui);
            return;
        }
        self.ensure_morph();
        let correction = if self.correct_colours {
            self.ensure_colour();
            self.colour.as_ref().and_then(|c| c.fit).map(|f| f.f)
        } else {
            None
        };
        let Some(morph) = &self.morph else {
            ui.add_space(20.0);
            if self.solved.is_some() {
                ui.label("No relaxed map yet — run, or pick a pixelmap map above.");
            } else {
                ui.label("Load two photos on the left and press Run. The morph appears here.");
                ui.horizontal(|ui| {
                    for s in &self.slots {
                        if let Some(t) = &s.thumb {
                            ui.add(egui::Image::new(t).max_width(450.0));
                        }
                    }
                });
            }
            return;
        };
        ui.horizontal(|ui| {
            ui.small(format!(
                "working size {}×{}, answered {:.1}% of photo1{}{}",
                morph.w,
                morph.h,
                100.0 * morph.coverage,
                if self.kind == MapKind::Relaxed { format!(", relaxation round {}/{}", self.rounds.0, self.rounds.1) } else { String::new() },
                match &correction {
                    Some(f) => format!(";  colour: {}", f.describe()),
                    None => String::new(),
                }
            ));
        });

        let key = (self.t, self.blend, self.fill_gaps, self.point, correction);
        if self.frame_key != Some(key) || self.frame.is_none() {
            let img = morph.render(self.t, self.blend, self.point, self.fill_gaps, Color32::from_gray(20), correction.as_ref());
            match &mut self.frame {
                Some(tex) => tex.set(img, TextureOptions::NEAREST),
                None => self.frame = Some(ui.ctx().load_texture("frame", img, TextureOptions::NEAREST)),
            }
            self.frame_key = Some(key);
        }
        let (w, h) = (morph.w as f32, morph.h as f32);
        if self.fit {
            let avail = ui.available_size();
            self.zoom = (avail.x / w).min(avail.y / h).clamp(0.05, 8.0);
        }
        let zoom = self.zoom;
        let tex = self.frame.as_ref().unwrap().id();
        let mesh = if self.show_mesh { self.mesh_lines() } else { Vec::new() };
        egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
            let (resp, painter) = ui.allocate_painter(Vec2::new(w * zoom, h * zoom), Sense::hover());
            let rect = resp.rect;
            painter.image(tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            for (a, b, c) in mesh {
                painter.line_segment(
                    [rect.min + Vec2::new(a[0], a[1]) * zoom, rect.min + Vec2::new(b[0], b[1]) * zoom],
                    Stroke::new(1.0, c),
                );
            }
            if let Some(p) = resp.hover_pos() {
                let q = (p - rect.min) / zoom;
                resp.on_hover_text_at_pointer(format!("({:.0}, {:.0}) working px", q.x, q.y));
            }
        });
    }

    /// Renders the current map at `t` (without the mesh) and writes it as PNG.
    fn save_frame(&mut self, path: &str, t: f32) -> Result<(), String> {
        if self.show != View::Morph {
            let (img, _) = self.particle_image(t).ok_or("nothing to show for this map yet")?;
            let [w, h] = img.size;
            let mut rgb = image::RgbImage::new(w as u32, h as u32);
            for (i, c) in img.pixels.iter().enumerate() {
                rgb.put_pixel((i % w) as u32, (i / w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
            }
            return rgb.save(path).map_err(|e| e.to_string());
        }
        self.ensure_morph();
        if self.morph.is_none() {
            return Err("nothing to show yet".into());
        }
        let correction = if self.correct_colours {
            self.ensure_colour();
            self.colour.as_ref().and_then(|c| c.fit).map(|f| f.f)
        } else {
            None
        };
        let m = self.morph.as_ref().unwrap();
        let img = m.render(t, self.blend, self.point, self.fill_gaps, Color32::from_gray(20), correction.as_ref());
        let mut rgb = image::RgbImage::new(m.w as u32, m.h as u32);
        for (i, c) in img.pixels.iter().enumerate() {
            rgb.put_pixel((i % m.w) as u32, (i / m.w) as u32, image::Rgb([c.r(), c.g(), c.b()]));
        }
        rgb.save(path).map_err(|e| e.to_string())
    }

    /// The particle positions of the selected map (`NaN` where it has none).
    fn positions(&self) -> Option<Vec<[f32; 2]>> {
        let (s, _) = self.solved.as_ref()?;
        let (gw, gh) = s.off.grid_dimensions();
        match self.kind {
            MapKind::Relaxed => self.relaxed_positions(self.hide_flagged && self.show != View::Signals),
            MapKind::Off | MapKind::Plain => {
                let m = if self.kind == MapKind::Off { &s.off } else { &s.plain };
                Some(
                    (0..gw * gh)
                        .map(|i| {
                            let (x, y) = m.grid_coordinates(i % gw, i / gw);
                            [x, y]
                        })
                        .collect(),
                )
            }
        }
    }

    /// Rebuilds the morph (the per-pixel map) if the selected map changed.
    fn ensure_morph(&mut self) {
        if !self.morph_dirty && self.morph.is_some() {
            return;
        }
        if let Some(map) = self.current_map() {
            self.morph = Some(Morph::new(&map));
            self.morph_version += 1;
            self.frame_key = None;
            self.morph_dirty = false;
        } else if self.solved.is_some() {
            self.morph = None;
            self.frame = None;
            self.morph_dirty = false;
        }
    }

    /// The version of the data the colour view is computed from.
    fn colour_version(&self) -> u64 {
        if self.colour_pixels {
            self.morph_version
        } else {
            self.score_version[self.kind as usize]
        }
    }

    /// Brings `self.colour` up to date with the selected map, model and per-pixel choice.
    fn ensure_colour(&mut self) {
        let kind = self.kind;
        if self.colour_pixels {
            self.ensure_morph();
        }
        let key = (kind, self.colour_model, self.colour_version(), self.colour_pixels);
        if self.colour.as_ref().is_some_and(|c| c.key == key) {
            return;
        }
        self.colour = if self.colour_pixels {
            self.morph.as_ref().map(|m| pixel_colour_state(m, kind, key.1, key.2))
        } else {
            self.patches[kind as usize].as_ref().and_then(|p| colour_state(p, kind, key.1, key.2))
        };
    }

    /// The values (lower is better), their statistics and the normalisation the selected
    /// particle view greys by.
    fn particle_values(&self) -> Option<(&[f32], Option<&Stats>, Norm)> {
        match self.show {
            View::Signals => {
                let s = self.signal_vals.as_ref()?;
                Some((&s.vals, s.stats.as_ref(), self.signal_norm))
            }
            View::Colour => {
                let c = self.colour.as_ref()?;
                Some((&c.miss, c.stats.as_ref(), self.colour_norm))
            }
            _ => {
                let (sc, st) = self.scores[self.kind as usize].as_ref()?;
                Some((sc, st.as_ref(), self.norm))
            }
        }
    }

    /// Brings `self.signal_vals` up to date with the selected signal and the latest signals.
    fn ensure_signals(&mut self) {
        let key = (self.signal_sel, self.signal_version);
        if self.signal_vals.as_ref().is_some_and(|v| v.key == key) {
            return;
        }
        let Some(sd) = &self.signals else {
            self.signal_vals = None;
            return;
        };
        let inp = sd.inputs();
        let n = sd.diags.len();
        let vals: Vec<f32> = match self.signal_sel {
            SignalSel::Flagged => match &sd.flags {
                Some(f) => f.iter().map(|&v| v as u8 as f32).collect(),
                None => vec![f32::NAN; n],
            },
            // Textures negated, so that higher is always more suspicious.
            SignalSel::Sig(s @ (Sig::Tex1 | Sig::LamMin)) => (0..n).map(|i| -suspect::value(s, &inp, i)).collect(),
            SignalSel::Sig(s) => (0..n).map(|i| suspect::value(s, &inp, i)).collect(),
        };
        let stats = Stats::new(&vals);
        self.signal_vals = Some(SignalVals { key, vals, stats });
    }

    /// The particle-view frame of the selected map at `t`, and the particle at each pixel.
    fn particle_image(&mut self, t: f32) -> Option<(egui::ColorImage, Vec<u32>)> {
        if self.show == View::Colour {
            self.ensure_colour();
        }
        if self.show == View::Signals {
            self.ensure_signals();
        }
        let (s, _) = self.solved.as_ref()?;
        let pos = self.positions()?;
        let (gw, _) = s.off.grid_dimensions();
        let (cell, dims) = (s.off.grid_cell_size(), s.off.dimensions());
        let (vals, st, norm) = self.particle_values()?;
        if self.show == View::Colour && self.colour_pixels {
            let m = self.morph.as_ref()?;
            let mut ids = Vec::new();
            let img = m.render_with(t, self.point, self.fill_gaps, scores::BACKGROUND, Some(&mut ids), |i| match (vals[i].is_finite(), st) {
                (true, Some(st)) => Color32::from_gray((st.level(vals[i], norm) * 255.0).round() as u8),
                _ => scores::NO_SCORE,
            });
            return Some((img, ids));
        }
        let (mut img, ids) = scores::render(vals, st, &pos, gw, cell, dims, t, norm);
        if self.show == View::Signals && self.highlight_flagged {
            if let Some(f) = self.flags() {
                for (px, &id) in img.pixels.iter_mut().zip(&ids) {
                    if id != u32::MAX && f[id as usize] {
                        *px = FLAGGED;
                    }
                }
            }
        }
        Some((img, ids))
    }

    /// The legend: a black-to-white bar between two labels, and the no-value swatch.
    fn legend(ui: &mut egui::Ui, black: &str, white: &str, none: &str) {
        ui.small(black);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(180.0, 12.0), Sense::hover());
        let n = 48;
        for k in 0..n {
            let x0 = rect.min.x + rect.width() * k as f32 / n as f32;
            let x1 = rect.min.x + rect.width() * (k + 1) as f32 / n as f32;
            let g = (255.0 * k as f32 / (n - 1) as f32) as u8;
            ui.painter().rect_filled(Rect::from_min_max(Pos2::new(x0, rect.min.y), Pos2::new(x1, rect.max.y)), 0.0, Color32::from_gray(g));
        }
        ui.small(white);
        let (sw, _) = ui.allocate_exact_size(Vec2::new(12.0, 12.0), Sense::hover());
        ui.painter().rect_filled(sw, 0.0, scores::NO_SCORE);
        ui.small(none);
    }

    /// The particle-score and colour-prediction views.
    fn particle_view(&mut self, ui: &mut egui::Ui) {
        let kind = self.kind;
        let view = self.show;
        let Some((solved, _)) = self.solved.clone() else { return };
        if view == View::Colour {
            self.ensure_colour();
        }
        if view == View::Signals {
            if kind != MapKind::Relaxed {
                ui.add_space(20.0);
                ui.label("The signals are the relaxation's own: pick the relaxed map above.");
                return;
            }
            self.ensure_signals();
        }
        let round = if kind == MapKind::Relaxed { format!("  (round {}/{})", self.rounds.0, self.rounds.1) } else { String::new() };
        let Some((vals, stats, norm)) = self.particle_values() else {
            ui.add_space(20.0);
            ui.label(if view == View::Signals {
                "No signals yet — they are computed when a run ends (and when it flags)."
            } else {
                "Nothing for this map yet — the particles' patches arrive with the run."
            });
            return;
        };
        // Header: statistics and the legend.
        match view {
            View::Colour => {
                let c = self.colour.as_ref().unwrap();
                match &c.fit {
                    Some(f) => {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(f.f.describe()).monospace().strong());
                            ui.small(format!(
                                "  fitted to {} unclipped {}: {:.1}% inliers, σ {:.2} levels per channel, outlier cutoff {:.1} levels{round}",
                                f.n,
                                if self.colour_pixels { "pixels" } else { "patches" },
                                100.0 * f.inliers,
                                255.0 * f.sigma,
                                255.0 * f.cutoff
                            ));
                        });
                    }
                    None => {
                        ui.small("no patches to fit a colour function to");
                    }
                }
                ui.horizontal(|ui| {
                    if let Some(st) = stats {
                        ui.small(format!(
                            "miss |f(c1) − c2| per {}: median {:.2}, worst {:.1} levels",
                            if self.colour_pixels { "pixel" } else { "particle" },
                            st.median,
                            st.max
                        ));
                        ui.separator();
                    }
                    let white = match norm {
                        Norm::Cutoff => format!("≥ {:.1} levels (outlier)", stats.map_or(0.0, |s| s.cutoff)),
                        Norm::Linear => format!("{:.1} levels (worst)", stats.map_or(0.0, |s| s.max)),
                        _ => "worst".to_string(),
                    };
                    let black = if matches!(norm, Norm::Cutoff | Norm::Linear) { "perfect" } else { "best" };
                    Self::legend(ui, black, &white, if self.colour_pixels { "match outside photo2" } else { "no patch" });
                });
            }
            View::Signals => {
                let flagged = self.flags().map(|f| f.iter().filter(|v| **v).count());
                ui.horizontal(|ui| {
                    if let SignalSel::Sig(s) = self.signal_sel {
                        ui.label(egui::RichText::new(s.name()).monospace().strong());
                        ui.small(s.describe());
                    }
                });
                ui.horizontal(|ui| {
                    if let Some(st) = stats {
                        let neg = matches!(self.signal_sel, SignalSel::Sig(Sig::Tex1 | Sig::LamMin));
                        let v = |x: f32| if neg { -x } else { x };
                        ui.small(format!(
                            "{} of {} particles — median {:.4}, {} {:.4}",
                            st.scored,
                            vals.len(),
                            v(st.median),
                            if neg { "lowest" } else { "highest" },
                            v(st.max)
                        ));
                    }
                    match flagged {
                        Some(n) => ui.small(format!(";  flagged {n} ({:.1}%)", 100.0 * n as f64 / vals.len().max(1) as f64)),
                        None => ui.small(";  no flagging in this run"),
                    };
                    ui.small(format!("  (at round {}/{})", self.rounds.0, self.rounds.1));
                    ui.separator();
                    Self::legend(ui, "least suspicious", "most suspicious", "no value (patch outside photo2)");
                    if self.highlight_flagged && flagged.is_some() {
                        let (sw, _) = ui.allocate_exact_size(Vec2::new(12.0, 12.0), Sense::hover());
                        ui.painter().rect_filled(sw, 0.0, FLAGGED);
                        ui.small("flagged");
                    }
                });
            }
            _ => {
                ui.horizontal(|ui| {
                    match stats {
                        Some(st) => {
                            ui.small(format!(
                                "{} of {} particles scored — best {:.5}, median {:.5}, worst {:.5}{round}",
                                st.scored,
                                vals.len(),
                                st.min,
                                st.median,
                                st.max,
                            ));
                        }
                        None => {
                            ui.small("no particle could be scored");
                        }
                    }
                    ui.separator();
                    Self::legend(ui, "best", "worst", "no score");
                });
            }
        }

        let pixels = view == View::Colour && self.colour_pixels;
        let version = if pixels {
            self.morph_version
        } else if view == View::Signals {
            self.signal_version
        } else {
            self.score_version[kind as usize]
        };
        let sel = if view == View::Signals { self.signal_sel.index() } else { u64::MAX };
        let key = (
            self.t,
            view,
            kind,
            norm,
            self.colour_model,
            version,
            pixels,
            self.point,
            self.fill_gaps,
            sel,
            self.highlight_flagged,
            self.hide_flagged,
        );
        if self.score_key != Some(key) || self.score_tex.is_none() {
            let Some((img, ids)) = self.particle_image(self.t) else { return };
            match &mut self.score_tex {
                Some(tex) => tex.set(img, TextureOptions::NEAREST),
                None => self.score_tex = Some(ui.ctx().load_texture("scores", img, TextureOptions::NEAREST)),
            }
            self.score_ids = ids;
            self.score_key = Some(key);
        }
        let (w, h) = solved.off.dimensions();
        let (gw, _) = solved.off.grid_dimensions();
        if self.fit {
            let avail = ui.available_size();
            self.zoom = (avail.x / w as f32).min(avail.y / h as f32).clamp(0.05, 8.0);
        }
        let zoom = self.zoom;
        let tex = self.score_tex.as_ref().unwrap().id();
        let mesh = if self.show_mesh { self.mesh_lines() } else { Vec::new() };
        let ids = &self.score_ids;
        let (vals, stats, _) = self.particle_values().unwrap();
        let colour = self.colour.as_ref().filter(|_| view == View::Colour);
        let patches = self.patches[kind as usize].as_deref();
        let morph = self.morph.as_ref().filter(|_| pixels);
        let flags = self.flags();
        let signal_sel = self.signal_sel;
        egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
            let (resp, painter) = ui.allocate_painter(Vec2::new(w as f32 * zoom, h as f32 * zoom), Sense::hover());
            let rect = resp.rect;
            painter.image(tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            for (a, b, c) in mesh {
                painter.line_segment(
                    [rect.min + Vec2::new(a[0], a[1]) * zoom, rect.min + Vec2::new(b[0], b[1]) * zoom],
                    Stroke::new(1.0, c),
                );
            }
            if let Some(p) = resp.hover_pos() {
                let q = (p - rect.min) / zoom;
                let (x, y) = (q.x as usize, q.y as usize);
                let id = if x < w && y < h { ids[y * w + x] } else { u32::MAX };
                let lv = |c: [f32; 3]| format!("({:.0}, {:.0}, {:.0})", 255.0 * c[0], 255.0 * c[1], 255.0 * c[2]);
                let text = if id == u32::MAX {
                    format!("({x}, {y}) working px: {}", if pixels { "no pixel lands here" } else { "no particle" })
                } else if view == View::Signals {
                    let i = id as usize;
                    let v = vals[i];
                    let fl = flags.is_some_and(|f| f[i]);
                    let neg = matches!(signal_sel, SignalSel::Sig(Sig::Tex1 | Sig::LamMin));
                    let shown = if neg { -v } else { v };
                    format!(
                        "particle ({}, {}): {} = {}{}{}",
                        i % gw,
                        i / gw,
                        signal_sel.label(),
                        if v.is_finite() { format!("{shown:.4}") } else { "none (patch outside photo2)".into() },
                        match stats {
                            Some(st) if v.is_finite() => format!("\n{:.1}% of particles are less suspicious", 100.0 * st.percentile(v)),
                            _ => String::new(),
                        },
                        if fl { "\nflagged" } else { "" }
                    )
                } else if let (Some(m), Some(st), Some(c)) = (morph, stats, colour) {
                    let i = id as usize;
                    let v = vals[i];
                    let at = format!("photo1 pixel ({}, {})", i % m.w, i / m.w);
                    match m.pixel_pair(i) {
                        Some((c1, c2, clipped)) if v.is_finite() => {
                            let pred = c.fit.map_or(c1, |f| f.f.apply(c1));
                            format!(
                                "{at}: misses by {v:.2} levels{}\nphoto1 {} → predicted {}\nphoto2 {} at its match{}\n{:.1}% of pixels are predicted better",
                                if v >= st.cutoff { " (outlier)" } else { "" },
                                lv(c1),
                                lv(pred),
                                lv(c2),
                                if clipped { "\nclipped: left out of the fit" } else { "" },
                                100.0 * st.percentile(v)
                            )
                        }
                        _ => format!("{at}: its match lies outside photo2"),
                    }
                } else {
                    let i = id as usize;
                    let v = vals[i];
                    let at = format!("particle ({}, {})", i % gw, i / gw);
                    match (stats, colour, patches) {
                        (Some(st), Some(c), Some(pat)) if v.is_finite() => {
                            let pt = &pat[i];
                            let pred = c.fit.map_or(pt.m1, |f| f.f.apply(pt.m1));
                            format!(
                                "{at}: misses by {v:.2} levels{}\nphoto1 {} → predicted {}\nphoto2 {}{}\n{:.1}% of particles are predicted better",
                                if v >= st.cutoff { " (outlier)" } else { "" },
                                lv(pt.m1),
                                lv(pred),
                                lv(pt.m2),
                                if pt.clipped { "\nclipped: left out of the fit" } else { "" },
                                100.0 * st.percentile(v)
                            )
                        }
                        (Some(st), None, _) if v.is_finite() => format!(
                            "{at}: score {v:.5}\n{:.1}% of particles match better",
                            100.0 * st.percentile(v)
                        ),
                        _ => format!("{at}: no patch (mostly outside photo2)"),
                    }
                };
                resp.on_hover_text_at_pointer(text);
            }
        });
    }

    /// The axis springs of every `mesh_step`-th grid row and column at the current `t`, in
    /// working pixels, with their colours.
    fn mesh_lines(&self) -> Vec<([f32; 2], [f32; 2], Color32)> {
        let Some((s, _)) = &self.solved else { return Vec::new() };
        let (gw, gh) = s.off.grid_dimensions();
        let c = s.off.grid_cell_size() as f32;
        let Some(pos) = self.positions() else { return Vec::new() };
        let weights = match self.kind {
            MapKind::Relaxed => self.relaxed.as_ref().map(|(_, w)| w),
            MapKind::Off | MapKind::Plain => None,
        };
        let t = self.t;
        let at = |i: usize| {
            let g = [(i % gw) as f32 * c, (i / gw) as f32 * c];
            let p = pos[i];
            [g[0] + t * (p[0] - g[0]), g[1] + t * (p[1] - g[1])]
        };
        let colour = |i: usize, d: usize| {
            let w = weights.map_or(1.0, |w| w[i][d]);
            if w.is_nan() {
                Color32::TRANSPARENT
            } else if w >= 0.5 {
                Color32::from_rgba_unmultiplied(60, 230, 60, 170)
            } else if w >= 0.25 {
                Color32::from_rgba_unmultiplied(240, 220, 40, 200)
            } else {
                Color32::from_rgba_unmultiplied(255, 40, 40, 220)
            }
        };
        let ok = |i: usize| pos[i][0].is_finite() && pos[i][1].is_finite();
        let step = self.mesh_step.max(1);
        let mut out = Vec::new();
        for gy in (0..gh).step_by(step) {
            for gx in 0..gw.saturating_sub(1) {
                let (a, b) = (gy * gw + gx, gy * gw + gx + 1);
                if ok(a) && ok(b) && colour(a, 0) != Color32::TRANSPARENT {
                    out.push((at(a), at(b), colour(a, 0)));
                }
            }
        }
        for gx in (0..gw).step_by(step) {
            for gy in 0..gh.saturating_sub(1) {
                let (a, b) = (gy * gw + gx, (gy + 1) * gw + gx);
                if ok(a) && ok(b) && colour(a, 1) != Color32::TRANSPARENT {
                    out.push((at(a), at(b), colour(a, 1)));
                }
            }
        }
        out
    }
}

fn model_label(m: Model) -> &'static str {
    match m {
        Model::Offset => "offset: c2 = c1 + b",
        Model::Gain => "gain: c2 = a·c1",
        Model::Affine => "affine: c2 = a·c1 + b",
    }
}

fn describe(s: &Settings) -> String {
    let p = &s.p;
    let o = |v: Option<f32>| v.map_or("off".to_string(), |x| format!("{x:.2}"));
    format!(
        "{} rt {:.2} | k {:.3}, robust {}, edge {}, {:?}, plastic {}, {}×{} steps, damping {:.2}, r {}, blur {:.2}, exact {}",
        s.quality.name(),
        s.max_round_trip,
        p.k,
        o(p.robust),
        o(p.edge),
        p.springs,
        p.plastic,
        p.outer,
        p.inner,
        p.damping,
        p.radius,
        s.blur,
        s.exact_gradient
    ) + &if s.flag.on { format!(" | flag {:?}, +{} rounds", s.flag.rule, s.flag.cut_outer) } else { String::new() }
        + &if s.stage2.on {
            format!(" | stage 2: k {:.3}, robust {}, {} rounds", s.stage2.k, o(s.stage2.robust), s.stage2.outer)
        } else {
            String::new()
        }
}

impl eframe::App for App {
    /// Runs before every frame and also while the window is hidden, so the worker's
    /// messages are taken even when nothing is drawn.
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::left("controls").default_size(360.0).resizable(true).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
        });
        egui::Panel::bottom("log").default_size(120.0).resizable(true).show(ui, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for l in &self.log {
                    ui.monospace(l);
                }
            });
        });
        egui::CentralPanel::default().show(ui, |ui| self.view(ui));
    }
}
