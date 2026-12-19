//! Refines pixelmap's finished map as a damped particle system with springs (see
//! [`relax`]) and measures it against plain pixelmap on the benchmark datasets.
//!
//! ```text
//! cargo run --release -p spring_lab -- --datasets hpatches,eth3d --limit 20
//! cargo run --release -p spring_lab -- --datasets kitti15 --limit 5 --images target/spring_lab/img
//! cargo run --release -p spring_lab -- --pair a.png b.png --images /tmp/out
//! ```
//!
//! Three maps are scored per pair: pixelmap with fill off (`off`), with its plain hole
//! fill (`plain`, today's default), and the relaxation started from them (`relaxed`).
//! pixelmap's maps are cached under `--cache`, so a parameter sweep solves only once.
//! Every run appends its per-dataset rows to `<cache>/results.csv`.
//!
//! `--colour` also fits the colour function photo1 → photo2 to each map's patches and
//! scores it at the true correspondences (see `colour_eval`).

mod colour_eval;
mod datasets;
mod debug;
mod diag;
mod eval;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use datasets::Res;
use pixelmap::{DensePhotoMap, Photo, Quality};
use spring_lab::pipeline::{initial, solve, with_positions, Solved};
use spring_lab::relax::{self, Params, SpringKind, System};
use spring_lab::field;
use spring_lab::suspect;

struct Args {
    datasets: Vec<String>,
    limit: Option<usize>,
    pair: Option<(PathBuf, PathBuf)>,
    images: Option<PathBuf>,
    images_limit: usize,
    cache: PathBuf,
    quality: Quality,
    blur: f32,
    central: bool,
    label: String,
    p: Params,
    quiet: bool,
    colour: bool,
    diagnose: bool,
    fb: bool,
    dump: Option<PathBuf>,
    cut: Option<suspect::Rule>,
    cut_outer: usize,
    mask: bool,
    stage2: Option<Params>,
}

fn parse_opt(v: &str) -> Res<Option<f32>> {
    Ok(if v == "off" { None } else { Some(v.parse()?) })
}

fn parse_args() -> Res<Args> {
    let mut a = Args {
        datasets: vec!["hpatches".into(), "eth3d".into(), "kitti15".into(), "sintel_clean".into()],
        limit: None,
        pair: None,
        images: None,
        images_limit: 2,
        cache: PathBuf::from("target/spring_lab"),
        quality: Quality::High,
        blur: 0.5,
        central: false,
        label: String::new(),
        p: Params::default(),
        quiet: false,
        colour: false,
        diagnose: false,
        fb: false,
        dump: None,
        cut: None,
        cut_outer: 8,
        mask: false,
        stage2: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--datasets" => a.datasets = val()?.split(',').map(String::from).collect(),
            "--limit" => a.limit = Some(val()?.parse()?),
            "--pair" => {
                let x = val()?;
                let y = it.next().ok_or("--pair needs two paths")?;
                a.pair = Some((x.into(), y.into()));
            }
            "--images" => a.images = Some(val()?.into()),
            "--images-limit" => a.images_limit = val()?.parse()?,
            "--cache" => a.cache = val()?.into(),
            "--quality" => a.quality = val()?.parse().map_err(|e| format!("{e:?}"))?,
            "--blur" => a.blur = val()?.parse()?,
            "--central" => a.central = true,
            "--label" => a.label = val()?,
            "--radius" => a.p.radius = val()?.parse()?,
            "--k" => a.p.k = val()?.parse()?,
            "--damping" => a.p.damping = val()?.parse()?,
            "--inner" => a.p.inner = val()?.parse()?,
            "--outer" => a.p.outer = val()?.parse()?,
            "--tol" => a.p.tol = val()?.parse()?,
            "--settled" => a.p.settled_share = val()?.parse()?,
            "--robust" => a.p.robust = parse_opt(&val()?)?,
            "--edge" => a.p.edge = parse_opt(&val()?)?,
            "--springs" => {
                a.p.springs = match val()?.as_str() {
                    "vector" => SpringKind::Vector,
                    "length" => SpringKind::Length,
                    s => return Err(format!("--springs vector|length, not {s}").into()),
                }
            }
            "--no-plastic" => a.p.plastic = false,
            "--jacobian-every" => a.p.jacobian_every = val()?.parse()?,
            "--diag" => a.p.diag_weight = val()?.parse()?,
            "--filled-data" => a.p.filled_data = val()?.parse()?,
            "--mass-scale" => a.p.mass_scale = val()?.parse()?,
            "--data-every" => a.p.data_every = val()?.parse()?,
            "--quiet" => a.quiet = true,
            "--colour" => a.colour = true,
            "--diagnose" => a.diagnose = true,
            "--fb" => a.fb = true,
            "--dump" => a.dump = Some(val()?.into()),
            "--cut" => a.cut = Some(val()?.parse()?),
            "--cut-outer" => a.cut_outer = val()?.parse()?,
            "--mask" => a.mask = true,
            "--stage2" => {
                // k,robust,outer: a second relaxation from the first one's result.
                let v = val()?;
                let f: Vec<&str> = v.split(',').collect();
                if f.len() != 3 {
                    return Err("--stage2 k,robust,outer".into());
                }
                a.stage2 = Some(Params { k: f[0].parse()?, robust: parse_opt(f[1])?, outer: f[2].parse()?, ..a.p.clone() });
            }
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    Ok(a)
}

/// [`solve`], through a cache file holding the working width, both maps and the time.
fn solve_cached(img1: &Arc<Photo>, img2: &Arc<Photo>, quality: Quality, path: &Path) -> Res<Solved> {
    if let Ok(bytes) = fs::read(path) {
        let u = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
        let (ww, n_off, n_plain) = (u(0), u(1), u(2));
        let secs = f64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let w1 = Arc::new(img1.scaled_to_width(ww));
        let w2 = Arc::new(img2.scaled_to_width(ww));
        let off = DensePhotoMap::deserialize(&bytes[32..32 + n_off], w1.clone(), w2.clone())?;
        let plain = DensePhotoMap::deserialize(&bytes[32 + n_off..32 + n_off + n_plain], w1, w2)?;
        return Ok(Solved { off, plain, secs });
    }
    let s = solve(img1, img2, quality);
    let (a, b) = (s.off.serialize(), s.plain.serialize());
    let mut out = Vec::new();
    for v in [s.off.dimensions().0, a.len(), b.len()] {
        out.extend_from_slice(&(v as u64).to_le_bytes());
    }
    out.extend_from_slice(&s.secs.to_le_bytes());
    out.extend_from_slice(&a);
    out.extend_from_slice(&b);
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(path, out)?;
    Ok(s)
}

struct Refined {
    map: DensePhotoMap,
    secs: f64,
    rounds: Vec<relax::Round>,
}

/// Runs the relaxation from `s`, writing debug images under `images/name_*` if asked.
fn refine(s: &Solved, args: &Args, images: Option<(&Path, &str)>) -> Res<Refined> {
    let t = Instant::now();
    let f1 = field::Field1::new(s.off.photo1(), args.blur);
    let mut f2 = field::Field2::new(s.off.photo2(), args.blur);
    f2.exact = !args.central;
    let (gw, gh) = s.off.grid_dimensions();
    let (init, dw) = initial(&s.off, &s.plain, args.p.filled_data);
    let mut sys = System::new(&f1, &f2, gw, gh, s.off.grid_cell_size(), init.clone(), dw.clone(), args.p.clone());
    if let Some((dir, name)) = images {
        fs::create_dir_all(dir)?;
        debug::mesh(&sys, s.off.photo2(), &dir.join(format!("{name}_mesh0.png")))?;
    }
    let quiet = args.quiet;
    let rounds = sys.run(|k, r| {
        if !quiet {
            eprintln!(
                "    round {k}: {:4} steps, max_v {:.4}, E_data {:.2}, E_spring {:.2}, broken {:.1}%, {:.2}+{:.2} s",
                r.steps,
                r.max_v,
                r.e_data,
                r.e_spring,
                100.0 * r.broken,
                r.secs_steps,
                r.secs_other
            );
        }
    });
    if std::env::var_os("SPRING_DIAG").is_some() {
        eprintln!("    moving > 0.1: {}, > 1: {} of {}", sys.count_faster(0.1), sys.count_faster(1.0), sys.pos.len());
        for (i, v, valid, lam, dw, m, p) in sys.fastest(8) {
            eprintln!(
                "      node ({}, {}) v {v:.3} valid {valid} lam {lam:.4} dw {dw} mass {m:.4} at ({:.1}, {:.1}); k_abs {:.4}",
                i % gw, i / gw, p[0], p[1], sys.k_abs
            );
        }
    }
    let mut pos = sys.pos.clone();
    let mut flag: Option<Vec<bool>> = None;
    if let Some(rule) = &args.cut {
        let answered: Vec<bool> = (0..gw * gh)
            .map(|i| {
                let (a, b) = s.off.grid_coordinates(i % gw, i / gw);
                a.is_finite() && b.is_finite()
            })
            .collect();
        let dist = suspect::distance(&answered, gw, gh);
        let diags = sys.diagnostics(4);
        let f = suspect::flags(rule, &suspect::Inputs { diags: &diags, pos: &sys.pos, init: &init, dist: &dist, gw, gh });
        if !quiet {
            eprintln!("    flagged {:.1}%", 100.0 * f.iter().filter(|v| **v).count() as f64 / f.len() as f64);
        }
        if args.cut_outer > 0 {
            sys.cut(&f);
            sys.p.outer = args.cut_outer;
            sys.run(|_, _| {});
            pos = sys.pos.clone();
        }
        flag = Some(f);
    }
    if let Some(p2) = &args.stage2 {
        let mut s2 = System::new(&f1, &f2, gw, gh, s.off.grid_cell_size(), pos.clone(), dw.clone(), p2.clone());
        if let Some(f) = &flag {
            s2.cut(f);
        }
        s2.run(|_, _| {});
        pos = s2.pos.clone();
    }
    if args.mask {
        if let Some(f) = &flag {
            for i in 0..pos.len() {
                if f[i] {
                    pos[i] = [f32::NAN; 2];
                }
            }
        }
    }
    let secs = t.elapsed().as_secs_f64();
    let map = with_positions(&s.off, &pos);
    if let Some((dir, name)) = images {
        debug::mesh(&sys, s.off.photo2(), &dir.join(format!("{name}_mesh.png")))?;
        debug::stiffness(&sys, &dir.join(format!("{name}_stiffness.png")))?;
        for (tag, m) in [("off", &s.off), ("plain", &s.plain), ("relaxed", &map)] {
            debug::warp(m, &dir.join(format!("{name}_warp_{tag}.png")), &dir.join(format!("{name}_diff_{tag}.png")))?;
        }
    }
    Ok(Refined { map, secs, rounds })
}

const METHODS: [&str; 3] = ["off", "plain", "relaxed"];

fn print_header() {
    println!(
        "{:<13} {:<8} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} {:>6} | {:>6} {:>6} | {:>6} | {:>7}",
        "dataset", "method", "EPE", "PCK1", "PCK3", "Fl", "EPE", "PCK1", "PCK3", "Fl", "cov", "PCK1", "PCK3", "Fl", "PCK1", "PCK3", "cov", "secs"
    );
    println!(
        "{:<13} {:<8} | {:^27} | {:^27} | {:^27} | {:^13} | {:^6} |",
        "", "", "pixelmap's answers", "plain fill's region", "all with gt", "flattest 20%", "occl."
    );
}

fn print_row(ds: &str, m: &str, r: &eval::Report, secs: f64) {
    println!(
        "{:<13} {:<8} | {:>6.3} {:>6.2} {:>6.2} {:>6.2} | {:>6.2} {:>6.2} {:>6.2} {:>6.2} | {:>6.2} {:>6.2} {:>6.2} {:>6.2} | {:>6.2} {:>6.2} | {:>6.2} | {:>7.2}",
        ds,
        m,
        r.base.epe(),
        r.base.pck1(),
        r.base.pck3(),
        r.base.fl(),
        r.fill.epe(),
        r.fill.pck1(),
        r.fill.pck3(),
        r.fill.fl(),
        r.all.coverage(),
        r.all.pck1(),
        r.all.pck3(),
        r.all.fl(),
        r.flat.pck1(),
        r.flat.pck3(),
        r.occ.coverage(),
        secs
    );
}

fn params_string(a: &Args) -> String {
    let p = &a.p;
    let o = |v: Option<f32>| v.map_or("off".to_string(), |x| x.to_string());
    format!(
        "q={:?} blur={} central={} r={} k={} damp={} inner={} outer={} tol={} settled={} robust={} edge={} springs={:?} plastic={} jev={} diag={} filled={} mass={} data_every={}",
        a.quality,
        a.blur,
        a.central,
        p.radius,
        p.k,
        p.damping,
        p.inner,
        p.outer,
        p.tol,
        p.settled_share,
        o(p.robust),
        o(p.edge),
        p.springs,
        p.plastic,
        p.jacobian_every,
        p.diag_weight,
        p.filled_data,
        p.mass_scale,
        p.data_every
    ) + &format!(
        " cut={:?} cut_outer={} mask={} stage2={:?}",
        a.cut,
        a.cut_outer,
        a.mask,
        a.stage2.as_ref().map(|q| (q.k, q.robust, q.outer))
    )
}

fn append_csv(a: &Args, ds: &str, pairs: usize, reps: &[eval::Report; 3], secs: [f64; 3]) -> Res<()> {
    let path = a.cache.join("results.csv");
    let new = !path.exists();
    fs::create_dir_all(&a.cache)?;
    let mut f = fs::OpenOptions::new().create(true).append(true).open(&path)?;
    if new {
        writeln!(
            f,
            "label,dataset,method,pairs,base_epe,base_pck1,base_pck3,base_fl,fill_epe,fill_pck1,fill_pck3,fill_fl,all_cov,all_epe,all_pck1,all_pck3,all_fl,flat_pck1,flat_pck3,flat_epe,occ_pck3,secs,params"
        )?;
    }
    for (k, r) in reps.iter().enumerate() {
        writeln!(
            f,
            "{},{},{},{},{:.4},{:.3},{:.3},{:.3},{:.4},{:.3},{:.3},{:.3},{:.3},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.3},{:.3},\"{}\"",
            a.label,
            ds,
            METHODS[k],
            pairs,
            r.base.epe(),
            r.base.pck1(),
            r.base.pck3(),
            r.base.fl(),
            r.fill.epe(),
            r.fill.pck1(),
            r.fill.pck3(),
            r.fill.fl(),
            r.all.coverage(),
            r.all.epe(),
            r.all.pck1(),
            r.all.pck3(),
            r.all.fl(),
            r.flat.pck1(),
            r.flat.pck3(),
            r.flat.epe(),
            r.occ.pck3(),
            secs[k],
            params_string(a)
        )?;
    }
    Ok(())
}

fn read_photo(path: &Path) -> Res<Photo> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgba8();
    let (w, h) = img.dimensions();
    Ok(Photo::from_rgba(w as usize, h as usize, img.into_raw())?)
}

fn main() -> Res<()> {
    let a = parse_args()?;
    eprintln!("{}", params_string(&a));
    if a.diagnose {
        return diag::run(&a);
    }
    if let Some((p1, p2)) = &a.pair {
        let (i1, i2) = (Arc::new(read_photo(p1)?), Arc::new(read_photo(p2)?));
        let s = solve(&i1, &i2, a.quality);
        eprintln!("pixelmap: {:.2} s", s.secs);
        let dir = a.images.clone().unwrap_or_else(|| a.cache.join("pair"));
        let r = refine(&s, &a, Some((&dir, "pair")))?;
        eprintln!("relaxation: {:.2} s, images in {}", r.secs, dir.display());
        return Ok(());
    }
    print_header();
    for ds in &a.datasets {
        let mut specs = datasets::list(ds)?;
        if let Some(l) = a.limit {
            // Spread the subset over the whole set rather than taking its first scenes.
            let step = (specs.len() / l.max(1)).max(1);
            specs = specs.into_iter().step_by(step).take(l).collect();
        }
        let mut reps = [eval::Report::default(); 3];
        let mut secs = [0.0f64; 3];
        let mut n = 0;
        let mut colour = colour_eval::Acc::default();
        for (k, spec) in specs.iter().enumerate() {
            let pair = datasets::load(spec)?;
            let (i1, i2) = (Arc::new(pair.img1.clone()), Arc::new(pair.img2.clone()));
            let cache = a.cache.join(format!("{:?}", a.quality).to_lowercase()).join(ds).join(format!("{}.bin", pair.name));
            let s = solve_cached(&i1, &i2, a.quality, &cache)?;
            if !a.quiet {
                eprintln!("  {ds} {} ({}x{}, working {}):", pair.name, pair.width, pair.height, s.off.dimensions().0);
            }
            let img = a.images.as_deref().filter(|_| k < a.images_limit).map(|d| (d, pair.name.as_str()));
            let img_dir;
            let img = match img {
                Some((d, name)) => {
                    img_dir = d.join(ds);
                    Some((img_dir.as_path(), name))
                }
                None => None,
            };
            let r = refine(&s, &a, img)?;
            let flat = eval::flat_mask(&pair, 0.2);
            let e_off = eval::errors(&pair, &s.off);
            let e_plain = eval::errors(&pair, &s.plain);
            let e_rel = eval::errors(&pair, &r.map);
            for (m, e) in [&e_off, &e_plain, &e_rel].into_iter().enumerate() {
                let rep = eval::report(&pair, e, &e_off, &e_plain, &flat);
                reps[m].merge(&rep);
            }
            secs[0] += s.secs;
            secs[1] += s.secs;
            secs[2] += r.secs;
            n += 1;
            let _ = &r.rounds;
            if a.colour {
                colour_eval::run_pair(&mut colour, &pair, &s.off, &r.map, a.blur, a.p.radius, a.quiet);
            }
        }
        let per = |x: f64| x / n.max(1) as f64;
        for m in 0..3 {
            print_row(ds, METHODS[m], &reps[m], per(secs[m]));
        }
        append_csv(&a, ds, n, &reps, secs.map(per))?;
        if a.colour {
            colour_eval::print(ds, &colour);
        }
    }
    Ok(())
}

