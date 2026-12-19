//! Load two photos, run pixelmap on them, and look at how the colour of every matched
//! patch differs between the two.
//!
//! Every cell of pixelmap's final grid is a disc in photo 1 and its affine image in photo
//! 2. The solver scores a cell by the *variance* of the colour difference over the disc,
//! so the mean difference, a per-patch `(dR, dG, dB)`, is what it deliberately ignores.
//! This shows that mean, recorded with `Builder::record_patch_colours`.
//!
//! ```text
//! cargo run --release -p color_gui -- [photo1 photo2] [--run] [--quality q]
//! cargo run --release -p color_gui -- photo1 photo2 --snapshot out   # no window
//! ```

mod render;
mod worker;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use eframe::egui::{
    self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use image::RgbaImage;
use pixelmap::{Correspondence, DensePhotoMap, PatchColour, PatchColours, Photo, Quality};

use render::{Stats, View};
use worker::{Msg, Settings};

const HELP: &str =
    "color-gui [photo1 photo2] [--run] [--quality low|medium|high|ultra] [--snapshot prefix]
  --run        start as soon as the photos are loaded
  --quality    pixelmap preset (default high)
  --view       what to show first: delta, brightness, tint, dr, dg, db, magnitude,
               residual or swatches
  --snapshot   no window: run, print the statistics, and save every view over photo 1
               as prefix_<view>.png and the tint scope as prefix_scope.png
  --screenshot with --run: save the window as this PNG once the result is shown, and quit";

fn main() -> eframe::Result {
    let mut paths: Vec<String> = Vec::new();
    let mut auto_run = false;
    let mut snapshot = None;
    let mut screenshot = None;
    let mut view = View::Delta;
    let mut settings = Settings::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--run" => auto_run = true,
            "--snapshot" => snapshot = it.next(),
            "--screenshot" => screenshot = it.next(),
            "--view" => {
                let v = it.next().unwrap_or_default();
                match View::ALL.into_iter().find(|m| m.tag() == v) {
                    Some(m) => view = m,
                    None => {
                        eprintln!("unknown view {v:?}\n{HELP}");
                        std::process::exit(2);
                    }
                }
            }
            "--quality" => {
                let q = it.next().unwrap_or_default();
                match Quality::ALL.into_iter().find(|m| m.name() == q) {
                    Some(m) => settings.quality = m,
                    None => {
                        eprintln!("unknown quality {q:?}\n{HELP}");
                        std::process::exit(2);
                    }
                }
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => paths.push(a),
        }
    }
    if let Some(prefix) = snapshot {
        if let Err(e) = headless(&paths, &prefix, settings) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 980.0])
            .with_title("pixelmap patch colours"),
        ..Default::default()
    };
    eframe::run_native(
        "color_gui",
        options,
        Box::new(move |cc| {
            let mut app = App::new(settings);
            app.screenshot = screenshot.map(|p| (p, 0));
            app.view = view;
            for (k, path) in paths.iter().take(2).enumerate() {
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

/// What lies under the patches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Background {
    /// The photo the patches belong to (photo 1 forward, photo 2 backward).
    Own,
    None,
}

/// A finished run.
struct Solved {
    c: Correspondence,
    secs: f64,
    /// Forward and backward.
    stats: [Option<Stats>; 2],
}

impl Solved {
    fn map(&self, back: bool) -> &DensePhotoMap {
        if back {
            self.c.backward()
        } else {
            self.c.forward()
        }
    }

    fn colours(&self, back: bool) -> Option<&PatchColours> {
        if back {
            self.c.patch_colours_back()
        } else {
            self.c.patch_colours()
        }
    }
}

struct App {
    slots: [Slot; 2],
    settings: Settings,
    radius_override: bool,
    radius: usize,

    rx: Option<Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    running: bool,
    progress: f32,
    status: String,

    solved: Option<Solved>,
    back: bool,
    view: View,
    /// Levels that map to full strength.
    scale: f32,
    opacity: f32,
    background: Background,
    dim: f32,
    smooth: bool,
    show_disc: bool,
    zoom: f32,
    fit: bool,
    pinned: Option<(usize, usize)>,
    hovered: Option<(usize, usize)>,

    /// `--screenshot`: where to save the window, and frames drawn since the result came.
    screenshot: Option<(String, u32)>,

    bg_tex: Option<(TextureHandle, (bool, Background))>,
    field_tex: Option<(TextureHandle, (bool, View, u32, bool))>,
    scope_tex: Option<(TextureHandle, (bool, u32))>,
}

impl App {
    fn new(settings: Settings) -> Self {
        App {
            slots: Default::default(),
            settings,
            radius_override: false,
            radius: 5,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            running: false,
            progress: 0.0,
            status: "Load two photos and press Run.".into(),
            solved: None,
            back: false,
            view: View::Delta,
            scale: 20.0,
            opacity: 1.0,
            background: Background::Own,
            dim: 0.35,
            smooth: false,
            show_disc: true,
            zoom: 1.0,
            fit: true,
            pinned: None,
            hovered: None,
            screenshot: None,
            bg_tex: None,
            field_tex: None,
            scope_tex: None,
        }
    }

    fn load(&mut self, k: usize, ctx: &egui::Context) {
        let slot = &mut self.slots[k];
        slot.error = None;
        match load_image(slot.path.trim()) {
            Ok(img) => {
                let thumb =
                    image::imageops::thumbnail(&img, 300, 300 * img.height() / img.width().max(1));
                let ci = egui::ColorImage::from_rgba_unmultiplied(
                    [thumb.width() as usize, thumb.height() as usize],
                    thumb.as_raw(),
                );
                slot.thumb =
                    Some(ctx.load_texture(format!("thumb{k}"), ci, TextureOptions::LINEAR));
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
        let (Some(i1), Some(i2)) = (&self.slots[0].img, &self.slots[1].img) else {
            self.status = "Load both photos first.".into();
            return;
        };
        let (p1, p2, note) = match prepare(i1, i2) {
            Ok(x) => x,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let mut settings = self.settings.clone();
        settings.radius = self.radius_override.then_some(self.radius);
        let (tx, rx) = mpsc::channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let (cancel, ctx2) = (self.cancel.clone(), ctx.clone());
        std::thread::spawn(move || worker::run(p1, p2, settings, tx, ctx2, cancel));
        self.rx = Some(rx);
        self.running = true;
        self.progress = 0.0;
        self.status = format!(
            "Running pixelmap ({})…{}",
            self.settings.quality.name(),
            note.unwrap_or_default()
        );
    }

    fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };
        while let Ok(m) = rx.try_recv() {
            match m {
                Msg::Progress(p) => self.progress = p,
                Msg::Done(c, secs) => {
                    let stats = [
                        c.patch_colours().and_then(Stats::new),
                        c.patch_colours_back().and_then(Stats::new),
                    ];
                    let (w, h) = c.forward().dimensions();
                    self.status = format!(
                        "Done in {secs:.2} s: working size {w}×{h}, {:.1}% mapped, {} patches with colours.",
                        100.0 * c.coverage(),
                        stats[0].as_ref().map_or(0, |s| s.n)
                    );
                    self.solved = Some(Solved { c: *c, secs, stats });
                    self.running = false;
                    self.pinned = None;
                    self.bg_tex = None;
                    self.field_tex = None;
                    self.scope_tex = None;
                }
                Msg::Failed(e) => {
                    self.status = format!("pixelmap failed: {e}");
                    self.running = false;
                }
                Msg::Cancelled => {
                    self.status = "Cancelled.".into();
                    self.running = false;
                }
            }
        }
        if !self.running {
            self.rx = None;
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.heading("Photos");
        for k in 0..2 {
            ui.label(if k == 0 { "Photo 1" } else { "Photo 2" });
            ui.horizontal(|ui| {
                let r = ui.add(
                    egui::TextEdit::singleline(&mut self.slots[k].path)
                        .desired_width(170.0)
                        .hint_text("path to .jpg / .png"),
                );
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let mut load = enter || ui.button("Load").clicked();
                if ui.button("Browse…").clicked() {
                    let mut dlg = rfd::FileDialog::new()
                        .add_filter("Images", &["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"]);
                    if let Some(dir) = std::path::Path::new(self.slots[1 - k].path.trim()).parent()
                    {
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
                ui.add(egui::Image::new(t).max_width(260.0));
                ui.small(format!("{}×{}", img.width(), img.height()));
            }
            ui.add_space(4.0);
        }
        if ui.button("Swap photos").clicked() {
            self.slots.swap(0, 1);
        }
        ui.separator();

        ui.heading("pixelmap");
        egui::Grid::new("pm").num_columns(2).show(ui, |ui| {
            ui.label("quality");
            egui::ComboBox::from_id_salt("quality")
                .selected_text(self.settings.quality.name())
                .show_ui(ui, |ui| {
                    for q in Quality::ALL {
                        ui.selectable_value(&mut self.settings.quality, q, q.name());
                    }
                });
            ui.end_row();
            ui.checkbox(&mut self.radius_override, "disc radius")
                .on_hover_text("Override every step's disc radius. The patches are these discs.");
            ui.add_enabled(
                self.radius_override,
                egui::Slider::new(&mut self.radius, 1..=20),
            );
            ui.end_row();
        });
        ui.horizontal(|ui| {
            let ready = self.slots[0].img.is_some() && self.slots[1].img.is_some();
            if ui
                .add_enabled(!self.running && ready, egui::Button::new("▶ Run"))
                .clicked()
            {
                self.start(&ctx);
            }
            if ui
                .add_enabled(self.running, egui::Button::new("■ Cancel"))
                .clicked()
            {
                self.cancel.store(true, Ordering::Relaxed);
            }
        });
        if self.running {
            ui.add(egui::ProgressBar::new(self.progress).show_percentage());
        }
        ui.label(&self.status);
        ui.separator();

        ui.heading("Display");
        egui::Grid::new("disp").num_columns(2).show(ui, |ui| {
            ui.label("direction");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.back, false, "photo 1 to 2");
                ui.selectable_value(&mut self.back, true, "photo 2 to 1");
            });
            ui.end_row();
            ui.label("show");
            egui::ComboBox::from_id_salt("view")
                .selected_text(self.view.label())
                .width(200.0)
                .show_ui(ui, |ui| {
                    for v in View::ALL {
                        ui.selectable_value(&mut self.view, v, v.label());
                    }
                });
            ui.end_row();
            ui.label("full scale (levels)")
                .on_hover_text("The difference, in 0–255 levels, that gets full colour. Smaller shows subtler changes.");
            ui.add_enabled(
                self.view.scaled(),
                egui::Slider::new(&mut self.scale, 1.0..=128.0).logarithmic(true),
            );
            ui.end_row();
            ui.label("patch opacity");
            ui.add(egui::Slider::new(&mut self.opacity, 0.0..=1.0));
            ui.end_row();
            ui.label("background");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.background, Background::Own, "photo");
                ui.selectable_value(&mut self.background, Background::None, "none");
            });
            ui.end_row();
            ui.label("photo brightness");
            ui.add_enabled(self.background == Background::Own, egui::Slider::new(&mut self.dim, 0.0..=1.0));
            ui.end_row();
            ui.label("smooth patches");
            ui.checkbox(&mut self.smooth, "")
                .on_hover_text("Interpolate between neighbouring cells instead of drawing each as a block.");
            ui.end_row();
            ui.label("outline patch disc");
            ui.checkbox(&mut self.show_disc, "")
                .on_hover_text("Draw the disc of the hovered and the pinned patch: what was compared.");
            ui.end_row();
            ui.label("zoom");
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.fit, "fit");
                if ui
                    .add(egui::Slider::new(&mut self.zoom, 0.1..=16.0).logarithmic(true))
                    .changed()
                {
                    self.fit = false;
                }
            });
            ui.end_row();
        });
        ui.small("Hover a patch for its numbers; click to pin it.");
    }

    fn ensure_textures(&mut self, ctx: &egui::Context) {
        let Some(s) = &self.solved else { return };
        let back = self.back;
        let bg_key = (back, self.background);
        if self.bg_tex.as_ref().map(|t| t.1) != Some(bg_key) {
            let p = s.map(back).photo1();
            let img = match self.background {
                Background::Own => {
                    egui::ColorImage::from_rgba_unmultiplied([p.width(), p.height()], p.as_rgba())
                }
                Background::None => egui::ColorImage::filled([1, 1], Color32::from_gray(40)),
            };
            self.bg_tex = Some((ctx.load_texture("bg", img, TextureOptions::LINEAR), bg_key));
        }
        let Some(colours) = s.colours(back) else {
            return;
        };
        let key = (back, self.view, self.scale.to_bits(), self.smooth);
        if self.field_tex.as_ref().map(|t| t.1) != Some(key) {
            let opts = if self.smooth && self.view != View::Swatches {
                TextureOptions::LINEAR
            } else {
                TextureOptions::NEAREST
            };
            let img = render::field(colours, self.view, self.scale);
            self.field_tex = Some((ctx.load_texture("field", img, opts), key));
        }
        let key = (back, self.scale.to_bits());
        if self.scope_tex.as_ref().map(|t| t.1) != Some(key) {
            let img = render::scope(colours, self.scale, 256);
            self.scope_tex = Some((ctx.load_texture("scope", img, TextureOptions::NEAREST), key));
        }
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &self.solved else {
            ui.centered_and_justified(|ui| ui.label("No result yet."));
            return;
        };
        let back = self.back;
        let map = s.map(back);
        let Some(colours) = s.colours(back) else {
            ui.label("This run has no patch colours (they are recorded by the CPU solver only).");
            return;
        };
        let (w, h) = map.dimensions();
        let (gw, gh) = colours.grid_dimensions();
        let cs = colours.grid_cell_size() as f32;
        let radius = colours.neighborhood_radius() as f32;
        if self.fit {
            let avail = ui.available_size();
            self.zoom = (avail.x / w as f32)
                .min(avail.y / h as f32)
                .clamp(0.05, 16.0);
        }
        let zoom = self.zoom;
        let bg = self.bg_tex.as_ref().map(|t| t.0.id());
        let field = self.field_tex.as_ref().map(|t| t.0.id());
        let (opacity, dim, background) = (self.opacity, self.dim, self.background);
        let mut hovered = None;
        let mut clicked = None;
        let pinned = self.pinned;
        let show_disc = self.show_disc;
        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let (resp, painter) = ui
                    .allocate_painter(Vec2::new(w as f32 * zoom, h as f32 * zoom), Sense::click());
                let rect = resp.rect;
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                if let Some(bg) = bg {
                    let tint = match background {
                        Background::Own => Color32::from_gray((dim * 255.0) as u8),
                        Background::None => Color32::WHITE,
                    };
                    painter.image(bg, rect, uv, tint);
                }
                let at = |x: f32, y: f32| rect.min + Vec2::new(x, y) * zoom;
                if let Some(field) = field {
                    // Cell (gx, gy) is centred on working pixel (gx, gy) * cs: its texel
                    // covers half a cell either side. Pixel centres are at +0.5.
                    let min = at(0.5 - cs / 2.0, 0.5 - cs / 2.0);
                    let max = at((gw as f32 - 0.5) * cs + 0.5, (gh as f32 - 0.5) * cs + 0.5);
                    painter.with_clip_rect(rect).image(
                        field,
                        Rect::from_min_max(min, max),
                        uv,
                        Color32::from_white_alpha((opacity * 255.0) as u8),
                    );
                }
                let cell_at = |p: Pos2| {
                    let q = (p - rect.min) / zoom;
                    let (gx, gy) = ((q.x - 0.5) / cs, (q.y - 0.5) / cs);
                    let (gx, gy) = (gx.round(), gy.round());
                    (gx >= 0.0 && gy >= 0.0 && (gx as usize) < gw && (gy as usize) < gh)
                        .then_some((gx as usize, gy as usize))
                };
                let mark = |(gx, gy): (usize, usize), colour: Color32| {
                    let c = at(gx as f32 * cs + 0.5, gy as f32 * cs + 0.5);
                    let half = cs / 2.0 * zoom;
                    painter.rect_stroke(
                        Rect::from_center_size(c, Vec2::splat(2.0 * half)),
                        0.0,
                        Stroke::new(1.5, colour),
                        egui::StrokeKind::Middle,
                    );
                    if show_disc {
                        painter.circle_stroke(c, (radius + 0.5) * zoom, Stroke::new(1.0, colour));
                    }
                };
                if let Some(p) = pinned {
                    mark(p, Color32::from_rgb(0, 255, 255));
                }
                if let Some(p) = resp.hover_pos() {
                    if let Some(cell) = cell_at(p) {
                        hovered = Some(cell);
                        mark(cell, Color32::WHITE);
                        let text = describe(map, colours.get(cell.0, cell.1), cell, cs, back);
                        resp.clone().on_hover_text_at_pointer(text);
                    }
                }
                if resp.clicked() {
                    clicked = Some(resp.interact_pointer_pos().and_then(cell_at));
                }
            });
        self.hovered = hovered;
        if let Some(c) = clicked {
            self.pinned = if c == self.pinned { None } else { c };
        }
    }

    fn side(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &self.solved else {
            ui.label("Statistics, the tint scope and the histograms appear here after a run.");
            return;
        };
        let back = self.back;
        let Some(colours) = s.colours(back) else {
            return;
        };
        let (one, two) = if back { ("2", "1") } else { ("1", "2") };
        ui.heading("Legend");
        legend(ui, self.view, self.scale, one, two);
        ui.separator();

        ui.heading("All patches");
        if let Some(st) = &s.stats[back as usize] {
            let sg = |v: f32| format!("{v:+.1}");
            ui.label(format!(
                "{} of {} cells have a patch ({:.1}%); run {:.2} s",
                st.n,
                st.cells,
                100.0 * st.n as f32 / st.cells as f32,
                s.secs
            ));
            egui::Grid::new("stats").num_columns(4).striped(true).show(ui, |ui| {
                ui.label("");
                for (c, col) in ["ΔR", "ΔG", "ΔB"].iter().zip(CHANNEL) {
                    ui.colored_label(col, *c);
                }
                ui.end_row();
                ui.label("median");
                for &m in &st.median {
                    ui.monospace(sg(m));
                }
                ui.end_row();
                ui.label("10–90%");
                for c in 0..3 {
                    ui.monospace(format!("{:+.0}…{:+.0}", st.p10[c], st.p90[c]));
                }
                ui.end_row();
                ui.label("fit a + b·c1").on_hover_text(format!(
                    "Least squares Δ = a + b·(photo {one} colour), per channel. b near 0: an offset; b away from 0: a gain (the change grows with the colour)."
                ));
                for (a, b) in st.fit {
                    ui.monospace(format!("{a:+.1} {b:+.3}"));
                }
                ui.end_row();
            });
            ui.label(format!(
                "median ΔL {}, tint ({}, {}, {}), |Δ| {:.1}, residual σ {:.1}",
                sg(st.median_l),
                sg(st.median_tint[0]),
                sg(st.median_tint[1]),
                sg(st.median_tint[2]),
                st.median_mag,
                st.median_residual
            ));
        }
        ui.add_space(6.0);

        ui.label(egui::RichText::new("Tint scope").strong())
            .on_hover_text("Every patch's tint (Δ with the brightness change removed). Direction = which hue photo 2 moved towards, distance from the centre = how far; the ring is the full scale. Brightness = how many patches.");
        let focus = self
            .pinned
            .or(self.hovered)
            .and_then(|(x, y)| colours.get(x, y));
        let median = s.stats[back as usize].as_ref().map(|st| st.median_tint);
        if let Some((tex, _)) = &self.scope_tex {
            scope_widget(ui, tex.id(), self.scale, median, focus.map(|p| p.delta));
        }
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Histograms").strong())
            .on_hover_text("Grey bars: brightness ΔL. Lines: ΔR, ΔG, ΔB. Over ± full scale; the end bins collect everything beyond.");
        histogram_widget(ui, colours, self.scale, focus);
        ui.separator();

        ui.heading(if self.pinned.is_some() {
            "Pinned patch"
        } else {
            "Hovered patch"
        });
        match self.pinned.or(self.hovered) {
            Some(cell) => {
                let p = colours.get(cell.0, cell.1);
                if let Some(p) = p {
                    ui.horizontal(|ui| {
                        swatch(ui, rgb(p.mean1), &format!("photo {one}"));
                        swatch(ui, rgb(p.mean2()), &format!("photo {two}"));
                        swatch(ui, render::on_grey(p.delta, self.scale), "Δ on grey");
                    });
                }
                ui.label(describe(
                    s.map(back),
                    p,
                    cell,
                    colours.grid_cell_size() as f32,
                    back,
                ));
            }
            None => {
                ui.label("—");
            }
        }
    }
}

const CHANNEL: [Color32; 3] = [
    Color32::from_rgb(255, 90, 90),
    Color32::from_rgb(90, 220, 90),
    Color32::from_rgb(110, 150, 255),
];

fn rgb(c: [f32; 3]) -> Color32 {
    let l = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(l(c[0]), l(c[1]), l(c[2]))
}

fn swatch(ui: &mut egui::Ui, c: Color32, label: &str) {
    ui.vertical(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::new(64.0, 40.0), Sense::hover());
        ui.painter().rect_filled(r, 3.0, c);
        ui.small(label);
    });
}

/// The numbers of one patch.
fn describe(
    map: &DensePhotoMap,
    p: Option<PatchColour>,
    (gx, gy): (usize, usize),
    cs: f32,
    back: bool,
) -> String {
    let (one, two) = if back { ("2", "1") } else { ("1", "2") };
    let (x, y) = (gx as f32 * cs, gy as f32 * cs);
    let (x2, y2) = map.grid_coordinates(gx, gy);
    let mut s = format!("cell ({gx}, {gy}): photo {one} ({x:.0}, {y:.0})");
    if x2.is_nan() {
        s += " — not mapped";
    } else {
        s += &format!(" maps to photo {two} ({x2:.1}, {y2:.1})");
    }
    s += "  [working px]\n";
    let Some(p) = p else {
        s += "no patch colours here";
        return s;
    };
    let d = p.delta;
    let t = render::tint(d);
    let lv = |c: [f32; 3]| format!("({:.0}, {:.0}, {:.0})", c[0], c[1], c[2]);
    s += &format!(
        "dR={:+.1}  dG={:+.1}  dB={:+.1}   (photo {two} − photo {one})\nΔL {:+.1}   tint ({:+.1}, {:+.1}, {:+.1})   |Δ| {:.1}\nmean colour: photo {one} {}, photo {two} {}\nresidual σ {:.1} levels over {} pixels",
        d[0],
        d[1],
        d[2],
        render::brightness(d),
        t[0],
        t[1],
        t[2],
        render::norm(d),
        lv(p.mean1),
        lv(p.mean2()),
        p.residual(),
        p.samples
    );
    s
}

fn legend(ui: &mut egui::Ui, view: View, scale: f32, one: &str, two: &str) {
    let chips = |ui: &mut egui::Ui, items: &[([f32; 3], &str)]| {
        ui.horizontal_wrapped(|ui| {
            for (d, label) in items {
                let (r, _) = ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
                ui.painter().rect_filled(r, 2.0, render::on_grey(*d, scale));
                ui.label(*label);
                ui.add_space(4.0);
            }
        });
    };
    let bar = |ui: &mut egui::Ui, f: &dyn Fn(f32) -> Color32, lo: &str, mid: &str, hi: &str| {
        let (r, _) = ui.allocate_exact_size(Vec2::new(240.0, 14.0), Sense::hover());
        let n = 120;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let x0 = r.min.x + r.width() * i as f32 / n as f32;
            let x1 = r.min.x + r.width() * (i + 1) as f32 / n as f32;
            ui.painter().rect_filled(
                Rect::from_min_max(Pos2::new(x0, r.min.y), Pos2::new(x1 + 0.5, r.max.y)),
                0.0,
                f(t),
            );
        }
        ui.horizontal(|ui| {
            ui.set_width(240.0);
            ui.small(lo);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.small(hi);
                ui.add_space(70.0);
                ui.small(mid);
            });
        });
    };
    let s = scale;
    match view {
        View::Delta => {
            ui.label(format!(
                "Mid grey = same colour. Each channel 128 ± 127·Δ/{s:.0}."
            ));
            chips(
                ui,
                &[
                    ([s, 0.0, 0.0], "+R"),
                    ([0.0, s, 0.0], "+G"),
                    ([0.0, 0.0, s], "+B"),
                    ([s, s, s], "brighter"),
                    ([-s, -s, -s], "darker"),
                ],
            );
            chips(
                ui,
                &[
                    ([-s, 0.0, 0.0], "−R"),
                    ([0.0, -s, 0.0], "−G"),
                    ([0.0, 0.0, -s], "−B"),
                ],
            );
        }
        View::Tint => {
            ui.label(format!(
                "Brightness removed. Grey = no hue shift; full colour at {s:.0} levels."
            ));
            let k = 2.0 * s / 3.0;
            chips(
                ui,
                &[
                    ([2.0 * k, -k, -k], "red"),
                    ([k, k, -2.0 * k], "yellow"),
                    ([-k, 2.0 * k, -k], "green"),
                ],
            );
            chips(
                ui,
                &[
                    ([-2.0 * k, k, k], "cyan"),
                    ([-k, -k, 2.0 * k], "blue"),
                    ([k, -2.0 * k, k], "magenta"),
                ],
            );
        }
        View::Brightness | View::Channel(_) => {
            let what = match view {
                View::Channel(c) => ["R", "G", "B"][c].to_string(),
                _ => "brightness".into(),
            };
            ui.label(format!("{what}: photo {two} − photo {one}"));
            bar(
                ui,
                &|t| render::diverging(2.0 * t - 1.0),
                &format!("−{s:.0} darker"),
                "0",
                &format!("+{s:.0} brighter"),
            );
        }
        View::Magnitude => {
            ui.label("|Δ| = length of (dR, dG, dB)");
            bar(ui, &render::sequential, "0", "", &format!("{s:.0}+"));
        }
        View::Residual => {
            ui.label("What the mean Δ leaves unexplained: sqrt(score / 3), per channel. High = texture mismatch, a poor match, or noise.");
            bar(ui, &render::sequential, "0", "", &format!("{s:.0}+"));
        }
        View::Swatches => {
            ui.label(format!("Each cell: photo {one}'s mean colour in the top-left triangle, photo {two}'s in the bottom-right one. Zoom in."));
        }
    }
    ui.small("No colour (photo shows through): no patch — unmapped, rejected by the round trip, or filled from a coarser step.");
}

fn scope_widget(
    ui: &mut egui::Ui,
    tex: egui::TextureId,
    scale: f32,
    median: Option<[f32; 3]>,
    focus: Option<[f32; 3]>,
) {
    let size = ui.available_width().clamp(160.0, 300.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let p = ui.painter_at(rect);
    p.image(
        tex,
        rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    let c = rect.center();
    let half = size / 2.0;
    let to_screen = |d: [f32; 3]| {
        let (u, v) = render::tint_uv(d);
        c + Vec2::new(u, -v) / scale * half
    };
    let faint = Stroke::new(1.0, Color32::from_white_alpha(50));
    p.circle_stroke(c, half, faint);
    p.circle_stroke(c, half / 2.0, faint);
    p.line_segment(
        [Pos2::new(rect.min.x, c.y), Pos2::new(rect.max.x, c.y)],
        faint,
    );
    p.line_segment(
        [Pos2::new(c.x, rect.min.y), Pos2::new(c.x, rect.max.y)],
        faint,
    );
    for (deg, label, col) in [
        (30.0f32, "R", Color32::from_rgb(255, 80, 80)),
        (90.0, "Y", Color32::from_rgb(240, 230, 60)),
        (150.0, "G", Color32::from_rgb(80, 230, 80)),
        (210.0, "C", Color32::from_rgb(60, 230, 230)),
        (270.0, "B", Color32::from_rgb(110, 140, 255)),
        (330.0, "M", Color32::from_rgb(240, 80, 240)),
    ] {
        let a = deg.to_radians();
        let dir = Vec2::new(a.cos(), -a.sin());
        p.line_segment(
            [c + dir * half * 0.9, c + dir * half],
            Stroke::new(2.0, col),
        );
        p.text(
            c + dir * (half - 14.0),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.0),
            col,
        );
    }
    p.text(
        rect.left_bottom() + Vec2::new(4.0, -4.0),
        Align2::LEFT_BOTTOM,
        format!("ring = {scale:.0} levels"),
        FontId::proportional(11.0),
        Color32::from_gray(160),
    );
    if let Some(m) = median {
        let q = to_screen(m);
        p.line_segment(
            [q - Vec2::new(6.0, 0.0), q + Vec2::new(6.0, 0.0)],
            Stroke::new(2.0, Color32::WHITE),
        );
        p.line_segment(
            [q - Vec2::new(0.0, 6.0), q + Vec2::new(0.0, 6.0)],
            Stroke::new(2.0, Color32::WHITE),
        );
    }
    if let Some(d) = focus {
        p.circle_stroke(
            to_screen(d),
            5.0,
            Stroke::new(2.0, Color32::from_rgb(0, 255, 255)),
        );
    }
    if let Some(h) = resp.hover_pos() {
        let q = (h - c) / half * scale;
        let t = render::uv_tint(q.x, -q.y);
        resp.on_hover_text_at_pointer(format!(
            "tint ({:+.1}, {:+.1}, {:+.1})\n+ = median, ring = hovered or pinned patch",
            t[0], t[1], t[2]
        ));
    }
}

fn histogram_widget(
    ui: &mut egui::Ui,
    colours: &PatchColours,
    scale: f32,
    focus: Option<PatchColour>,
) {
    const BINS: usize = 61;
    let w = ui.available_width().clamp(160.0, 300.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 110.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 0.0, Color32::from_gray(24));
    let l = render::histogram(colours, scale, BINS, |p| render::brightness(p.delta));
    let ch: Vec<Vec<u32>> = (0..3)
        .map(|c| render::histogram(colours, scale, BINS, |p| p.delta[c]))
        .collect();
    let max = l
        .iter()
        .chain(ch.iter().flatten())
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    let bw = rect.width() / BINS as f32;
    let y = |n: u32| rect.max.y - 14.0 - (rect.height() - 18.0) * n as f32 / max;
    for (i, &n) in l.iter().enumerate() {
        let x0 = rect.min.x + i as f32 * bw;
        p.rect_filled(
            Rect::from_min_max(Pos2::new(x0, y(n)), Pos2::new(x0 + bw, rect.max.y - 14.0)),
            0.0,
            Color32::from_gray(110),
        );
    }
    for (c, h) in ch.iter().enumerate() {
        let pts: Vec<Pos2> = h
            .iter()
            .enumerate()
            .map(|(i, &n)| Pos2::new(rect.min.x + (i as f32 + 0.5) * bw, y(n)))
            .collect();
        p.add(egui::Shape::line(pts, Stroke::new(1.5, CHANNEL[c])));
    }
    let x_of = |v: f32| rect.min.x + ((v + scale) / (2.0 * scale)).clamp(0.0, 1.0) * rect.width();
    p.line_segment(
        [
            Pos2::new(x_of(0.0), rect.min.y),
            Pos2::new(x_of(0.0), rect.max.y - 14.0),
        ],
        Stroke::new(1.0, Color32::from_white_alpha(90)),
    );
    if let Some(f) = focus {
        for c in 0..3 {
            let x = x_of(f.delta[c]);
            p.line_segment(
                [Pos2::new(x, rect.min.y), Pos2::new(x, rect.min.y + 10.0)],
                Stroke::new(2.0, CHANNEL[c]),
            );
        }
    }
    let font = FontId::proportional(11.0);
    let grey = Color32::from_gray(170);
    p.text(
        Pos2::new(rect.min.x + 2.0, rect.max.y - 1.0),
        Align2::LEFT_BOTTOM,
        format!("−{scale:.0}"),
        font.clone(),
        grey,
    );
    p.text(
        Pos2::new(x_of(0.0), rect.max.y - 1.0),
        Align2::CENTER_BOTTOM,
        "0",
        font.clone(),
        grey,
    );
    p.text(
        Pos2::new(rect.max.x - 2.0, rect.max.y - 1.0),
        Align2::RIGHT_BOTTOM,
        format!("+{scale:.0}"),
        font,
        grey,
    );
    if let Some(h) = resp.hover_pos() {
        let i = (((h.x - rect.min.x) / bw) as usize).min(BINS - 1);
        let lo = -scale + 2.0 * scale * i as f32 / BINS as f32;
        let hi = lo + 2.0 * scale / BINS as f32;
        resp.on_hover_text_at_pointer(format!(
            "{lo:+.1}…{hi:+.1} levels\nΔL {}  ΔR {}  ΔG {}  ΔB {} patches",
            l[i], ch[0][i], ch[1][i], ch[2][i]
        ));
    }
}

impl App {
    /// `--screenshot`: asks for one a few frames after the result arrived, saves it when
    /// it comes, and closes the window.
    fn take_screenshot(&mut self, ctx: &egui::Context) {
        let Some((path, frames)) = &mut self.screenshot else {
            return;
        };
        *frames += 1;
        if *frames == 5 {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        ctx.request_repaint();
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            let [w, h] = img.size;
            let mut out = RgbaImage::new(w as u32, h as u32);
            for (i, c) in img.pixels.iter().enumerate() {
                out.put_pixel((i % w) as u32, (i / w) as u32, image::Rgba(c.to_array()));
            }
            match out.save(path.as_str()) {
                Ok(()) => println!("saved {path}"),
                Err(e) => eprintln!("{path}: {e}"),
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl eframe::App for App {
    /// Runs before every frame and also while the window is hidden, so the worker's
    /// messages are taken even when nothing is drawn.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        if self.solved.is_some() {
            self.take_screenshot(ctx);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.ensure_textures(&ctx);
        egui::Panel::left("controls")
            .default_size(340.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("side")
            .default_size(330.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.side(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| self.central(ui));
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
    Photo::from_rgba(
        img.width() as usize,
        img.height() as usize,
        img.as_raw().clone(),
    )
    .map_err(|e| e.to_string())
}

/// The two photos pixelmap gets: photo 2 is resized to photo 1's size if they differ,
/// with a note saying so.
/// The two photos pixelmap gets, and a note when photo 2 had to be resized.
type Prepared = (Arc<Photo>, Arc<Photo>, Option<String>);

fn prepare(i1: &RgbaImage, i2: &RgbaImage) -> Result<Prepared, String> {
    let mut note = None;
    let resized;
    let i2 = if i1.dimensions() != i2.dimensions() {
        note = Some(format!(
            " (photo 2 resized from {}×{} to {}×{}: pixelmap needs equal sizes)",
            i2.width(),
            i2.height(),
            i1.width(),
            i1.height()
        ));
        resized = image::imageops::resize(
            i2,
            i1.width(),
            i1.height(),
            image::imageops::FilterType::Triangle,
        );
        &resized
    } else {
        i2
    };
    Ok((Arc::new(photo_of(i1)?), Arc::new(photo_of(i2)?), note))
}

/// `--snapshot`: run without a window and save every view over the dimmed photo 1.
fn headless(paths: &[String], prefix: &str, settings: Settings) -> Result<(), String> {
    let [a, b] = paths else {
        return Err(format!("--snapshot needs two photos\n{HELP}"));
    };
    let (i1, i2) = (load_image(a)?, load_image(b)?);
    let (p1, p2, note) = prepare(&i1, &i2)?;
    if let Some(n) = note {
        println!("{}", n.trim());
    }
    let (tx, rx) = mpsc::channel();
    let quality = settings.quality;
    worker::run(
        p1,
        p2,
        settings,
        tx,
        egui::Context::default(),
        Arc::new(AtomicBool::new(false)),
    );
    let (c, secs) = rx
        .into_iter()
        .find_map(|m| match m {
            Msg::Done(c, s) => Some(Ok((c, s))),
            Msg::Failed(e) => Some(Err(e)),
            _ => None,
        })
        .ok_or("no result")??;
    let map = c.forward();
    let colours = c.patch_colours().ok_or("no patch colours")?;
    let (w, h) = map.dimensions();
    println!(
        "{} in {secs:.2} s: working {w}×{h}, grid {:?} cell {} radius {}, {:.1}% mapped",
        quality.name(),
        colours.grid_dimensions(),
        colours.grid_cell_size(),
        colours.neighborhood_radius(),
        100.0 * c.coverage()
    );
    if let Some(st) = Stats::new(colours) {
        println!("{} of {} cells have a patch", st.n, st.cells);
        for (c, name) in ["R", "G", "B"].iter().enumerate() {
            println!(
                "  d{name}: median {:+.2}, 10–90% {:+.1}…{:+.1}, fit {:+.2} {:+.4}·c1",
                st.median[c], st.p10[c], st.p90[c], st.fit[c].0, st.fit[c].1
            );
        }
        println!(
            "  median dL {:+.2}, tint ({:+.2}, {:+.2}, {:+.2}), |d| {:.2}, residual σ {:.2}",
            st.median_l,
            st.median_tint[0],
            st.median_tint[1],
            st.median_tint[2],
            st.median_mag,
            st.median_residual
        );
    }
    let photo = map.photo1();
    let rgba = photo.as_rgba();
    let (gw, gh) = colours.grid_dimensions();
    let cs = colours.grid_cell_size();
    let scale = 20.0;
    for view in View::ALL {
        let field = render::field(colours, view, scale);
        let s = view.texels_per_cell(gw);
        let mut out = RgbaImage::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let i = 4 * (y * w + x);
                let dimmed = |k: usize| (rgba[i + k] as f32 * 0.35) as u8;
                let mut px = [dimmed(0), dimmed(1), dimmed(2), 255];
                // The cell whose block this pixel is in, and where in the block.
                let (fx, fy) = (
                    (x as f32 + cs as f32 / 2.0) / cs as f32,
                    (y as f32 + cs as f32 / 2.0) / cs as f32,
                );
                let (gx, gy) = (fx as usize, fy as usize);
                if gx < gw && gy < gh {
                    let (tx, ty) = (
                        gx * s + (fx.fract() * s as f32) as usize,
                        gy * s + (fy.fract() * s as f32) as usize,
                    );
                    let c = field.pixels[ty * field.size[0] + tx];
                    if c.a() > 0 {
                        px = [c.r(), c.g(), c.b(), 255];
                    }
                }
                out.put_pixel(x as u32, y as u32, image::Rgba(px));
            }
        }
        let path = format!("{prefix}_{}.png", view.tag());
        out.save(&path).map_err(|e| e.to_string())?;
        println!("saved {path}");
    }
    let scope = render::scope(colours, scale, 256);
    let mut out = RgbaImage::new(256, 256);
    for (i, c) in scope.pixels.iter().enumerate() {
        out.put_pixel(
            (i % 256) as u32,
            (i / 256) as u32,
            image::Rgba([c.r(), c.g(), c.b(), 255]),
        );
    }
    let path = format!("{prefix}_scope.png");
    out.save(&path).map_err(|e| e.to_string())?;
    println!("saved {path} (ring = {scale} levels)");
    Ok(())
}
