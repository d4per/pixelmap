//! Runs pixelmap on a thread of its own, reporting progress over a channel.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui;
use pixelmap::{Correspondence, Photo, Quality};

/// What a run is asked to do.
#[derive(Clone, Debug)]
pub struct Settings {
    pub quality: Quality,
    /// Overrides every step's disc radius when set.
    pub radius: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            quality: Quality::High,
            radius: None,
        }
    }
}

pub enum Msg {
    Progress(f32),
    Done(Box<Correspondence>, f64),
    Failed(String),
    Cancelled,
}

pub fn run(
    photo1: Arc<Photo>,
    photo2: Arc<Photo>,
    settings: Settings,
    tx: Sender<Msg>,
    ctx: egui::Context,
    cancel: Arc<AtomicBool>,
) {
    let start = Instant::now();
    let mut builder = Correspondence::builder()
        .quality(settings.quality)
        .record_patch_colours(true);
    if let Some(r) = settings.radius {
        builder = builder.neighborhood_radius(r);
    }
    let result = builder.run_with_control(photo1, photo2, |p| {
        let _ = tx.send(Msg::Progress(p.fraction()));
        ctx.request_repaint();
        if cancel.load(Ordering::Relaxed) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    let _ = tx.send(match result {
        Ok(Some(c)) => Msg::Done(Box::new(c), start.elapsed().as_secs_f64()),
        Ok(None) => Msg::Cancelled,
        Err(e) => Msg::Failed(e.to_string()),
    });
    ctx.request_repaint();
}
