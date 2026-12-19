//! The crate's entry point: run the pipeline over a pair of photos and hold the result.

use std::ops::ControlFlow;
use std::sync::Arc;

use crate::dense_photo_map::DensePhotoMap;
use crate::error::Error;
use crate::patch_colours::PatchColours;
use crate::photo::Photo;
use crate::pixelmap_processor::{FillMode, PixelMapProcessor, DEFAULT_SEED};
use crate::processing_mode::{IterationParams, Quality, MAX_NEIGHBORHOOD_RADIUS};

/// How far along a run is, reported to [`Builder::run_with_progress`] and
/// [`Builder::run_with_control`].
///
/// The library never prints: a caller who wants to show progress asks for it, and one
/// who does not is not made to pay for output they did not ask for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Progress {
    /// Schedule steps finished so far, counting the initial matching pass.
    pub step: usize,
    /// Total number of steps this run will perform.
    pub total: usize,
}

impl Progress {
    /// How far along the run is, from `0.0` to `1.0`.
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            1.0
        } else {
            self.step as f32 / self.total as f32
        }
    }
}

/// A finished mapping between two photos, in both directions.
///
/// Build one with [`Correspondence::builder`], or with [`crate::correspond`] to accept
/// every default.
#[derive(Clone, Debug)]
pub struct Correspondence {
    forward: DensePhotoMap,
    backward: DensePhotoMap,
    comparisons: usize,
    source_size: (usize, usize),
    patch_colours: Option<(PatchColours, PatchColours)>,
}

impl Correspondence {
    /// Starts configuring a run.
    pub fn builder() -> Builder {
        Builder::new()
    }

    /// Where the pixel at `(x, y)` of the first photo ended up in the second, or `None`
    /// if the algorithm could not map that point.
    ///
    /// Both the argument and the result are in the coordinates of the photos you passed
    /// in. The solver works at a reduced resolution internally (see
    /// [`Self::working_scale`]); this converts in and out of it for you, which is almost
    /// always what a caller wants. [`Self::forward`] exposes the underlying grid for
    /// those who need the working-resolution numbers.
    pub fn lookup(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let scale = self.working_scale();
        let (mx, my) = self.forward.lookup(x * scale, y * scale)?;
        Some((mx / scale, my / scale))
    }

    /// The reverse of [`Self::lookup`]: where a pixel of the second photo came from in
    /// the first.
    pub fn lookup_back(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let scale = self.working_scale();
        let (mx, my) = self.backward.lookup(x * scale, y * scale)?;
        Some((mx / scale, my / scale))
    }

    /// The dimensions of the photos this mapping was computed from.
    pub fn source_dimensions(&self) -> (usize, usize) {
        self.source_size
    }

    /// The factor between source pixels and the working resolution the solver finished
    /// at: multiply a source coordinate by this to index [`Self::forward`] directly.
    ///
    /// The pipeline scales the photos down to keep the search tractable, so the raw grids
    /// are not in input coordinates. Below `1.0` when the inputs were larger than the
    /// schedule's final working width.
    pub fn working_scale(&self) -> f32 {
        self.forward.dimensions().0 as f32 / self.source_size.0 as f32
    }

    /// The mapping from the first photo into the second, in working-resolution
    /// coordinates.
    pub fn forward(&self) -> &DensePhotoMap {
        &self.forward
    }

    /// The mapping from the second photo back into the first, in working-resolution
    /// coordinates.
    pub fn backward(&self) -> &DensePhotoMap {
        &self.backward
    }

    /// Splits the pair apart, in `(forward, backward)` order.
    pub fn into_parts(self) -> (DensePhotoMap, DensePhotoMap) {
        (self.forward, self.backward)
    }

    /// The fraction of the first photo that ended up with a usable mapping, from `0.0`
    /// to `1.0`.
    ///
    /// Well below 1.0 is normal and not a failure: occlusions, featureless regions and
    /// anything the forward/backward consistency check rejected are all excluded. A very
    /// low value means the two photos had little in common — or that they are related by
    /// something the affine grid cannot express.
    pub fn coverage(&self) -> f32 {
        self.forward.calculate_used_area()
    }

    /// How many region comparisons the solver performed. A rough measure of the work done.
    pub fn comparisons(&self) -> usize {
        self.comparisons
    }

    /// The colours of every patch of the [`Self::forward`] grid: per cell, the mean
    /// colour of its disc in photo 1 and how much that differs in photo 2 through the
    /// cell's final affine transform. In working pixels, as [`Self::forward`] is. Only
    /// cells the final step mapped and the round trip kept have one.
    ///
    /// `None` unless [`Builder::record_patch_colours`] asked for them, or when the last
    /// step ran on the GPU.
    ///
    /// **Experimental**; see [`crate::patch_colours`].
    pub fn patch_colours(&self) -> Option<&PatchColours> {
        self.patch_colours.as_ref().map(|(f, _)| f)
    }

    /// As [`Self::patch_colours`], for the [`Self::backward`] grid: photo 2's patches,
    /// with `delta` as photo 1 minus photo 2.
    pub fn patch_colours_back(&self) -> Option<&PatchColours> {
        self.patch_colours.as_ref().map(|(_, b)| b)
    }
}

/// Configures a correspondence-mapping run.
///
/// ```no_run
/// use pixelmap::{Correspondence, Photo, Quality};
///
/// # fn photos() -> (Photo, Photo) { unimplemented!() }
/// # let (a, b) = photos();
/// let mapping = Correspondence::builder()
///     .quality(Quality::High)
///     .seed(42)
///     .run(a, b)?;
/// # Ok::<(), pixelmap::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Builder {
    quality: Quality,
    schedule: Option<Vec<IterationParams>>,
    seed: u64,
    final_max_dist: f32,
    fill_mode: Option<FillMode>,
    neighborhood_radius: Option<usize>,
    init_neighborhood_radius: Option<usize>,
    #[cfg(feature = "cuda")]
    gpu: Option<crate::Gpu>,
    photo_cache: Option<crate::PhotoCache>,
    record_patch_colours: bool,
}

impl Default for Builder {
    fn default() -> Self {
        Builder::new()
    }
}

impl Builder {
    /// A builder with every default: [`Quality::Low`] and [`DEFAULT_SEED`].
    pub fn new() -> Self {
        Builder {
            quality: Quality::Low,
            schedule: None,
            seed: DEFAULT_SEED,
            final_max_dist: 2.0,
            fill_mode: None,
            neighborhood_radius: None,
            init_neighborhood_radius: None,
            #[cfg(feature = "cuda")]
            gpu: None,
            photo_cache: None,
            record_patch_colours: false,
        }
    }

    /// Keeps the colour difference across every patch of the final grid, for
    /// [`Correspondence::patch_colours`]. Off by default; it costs one extra disc per
    /// cell of each step, nothing inside the solver, and changes nothing about the
    /// mapping. The CPU solver only.
    ///
    /// **Experimental**; see [`crate::patch_colours`].
    pub fn record_patch_colours(mut self, on: bool) -> Self {
        self.record_patch_colours = on;
        self
    }

    /// How the cells the final map left empty are treated. Defaults to the quality
    /// preset's [`Quality::fill_mode`].
    ///
    /// [`FillMode::Off`] keeps only mappings that passed the round-trip check at the
    /// final working width: fewer of them, but each more precise. Pick it when a wrong
    /// answer costs more than no answer, as when triangulating points.
    pub fn fill_mode(mut self, mode: FillMode) -> Self {
        self.fill_mode = Some(mode);
        self
    }

    /// How much work to put in. Defaults to [`Quality::Low`].
    pub fn quality(mut self, quality: Quality) -> Self {
        self.quality = quality;
        self
    }

    /// Replaces the quality preset's iteration schedule with an explicit one.
    ///
    /// For callers tuning the algorithm itself; [`Self::quality`] covers ordinary use.
    /// The working width the run starts from, and the fill mode, still come from
    /// [`Self::quality`]. The steps run as given, without the preset's capping at the
    /// photos' width ([`Quality::steps_for`]).
    pub fn schedule(mut self, steps: impl Into<Vec<IterationParams>>) -> Self {
        self.schedule = Some(steps.into());
        self
    }

    /// The radius, in working pixels, of the disc the solver compares the two photos
    /// over: in every step of the schedule, and in the initial solve unless
    /// [`Self::init_neighborhood_radius`] sets that one apart. Defaults to 5, the radius
    /// of every preset step.
    ///
    /// It replaces the radius of an explicit [`Self::schedule`]'s steps too. To vary the
    /// radius from step to step, leave this unset and give each [`IterationParams`] its
    /// own.
    ///
    /// A larger disc matches less textured regions more reliably and gets more pixels
    /// within a pixel of the truth, but it blurs the mapping across motion and depth
    /// edges, and the time grows with its area. On the benchmarks a radius of 9
    /// roughly doubled the time.
    ///
    /// # Panics
    /// If `radius` is 0 or above [`MAX_NEIGHBORHOOD_RADIUS`].
    pub fn neighborhood_radius(mut self, radius: usize) -> Self {
        self.neighborhood_radius = Some(checked_radius(radius));
        self
    }

    /// The disc radius of the initial solve alone: the one that grows the mapping
    /// out from the feature matches, before the schedule's steps refine it. Defaults to
    /// [`Self::neighborhood_radius`], and to 5 if that is unset too.
    ///
    /// A start from sparse matches benefits from the larger disc's robustness more than
    /// the later steps do. On the benchmarks a radius of 9 here mapped more of the
    /// strongly warped HPatches pairs correctly and cost 20–30% more time, with no
    /// measurable effect on the other sets.
    ///
    /// # Panics
    /// If `radius` is 0 or above [`MAX_NEIGHBORHOOD_RADIUS`].
    pub fn init_neighborhood_radius(mut self, radius: usize) -> Self {
        self.init_neighborhood_radius = Some(checked_radius(radius));
        self
    }

    /// Pins the seed for the solver's queue shuffling. Defaults to [`DEFAULT_SEED`].
    ///
    /// Two runs that agree on inputs, schedule and seed produce the same mapping.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Runs the feature matching and the solver on `gpu` instead of the CPU.
    ///
    /// The GPU solver is deterministic for a given seed, like the CPU's, but it settles
    /// ties between equally scoring candidates differently, so the two engines give
    /// different (equally good) mappings of the same input.
    ///
    /// Available with the `cuda` feature.
    #[cfg(feature = "cuda")]
    pub fn gpu(mut self, gpu: crate::Gpu) -> Self {
        self.gpu = Some(gpu);
        self
    }

    /// Takes the working-resolution copies of the photos from `cache`, and leaves the ones
    /// it makes there, so that runs sharing photos scale each only once. The mapping is
    /// the same with or without it. See [`PhotoCache`](crate::PhotoCache).
    pub fn photo_cache(mut self, cache: &crate::PhotoCache) -> Self {
        self.photo_cache = Some(cache.clone());
        self
    }

    /// How far a round trip through both mappings may land from where it started, in
    /// grid cells at the final working resolution, before a cell is discarded. Defaults
    /// to `2.0`.
    ///
    /// A grid cell is 5 working pixels, so the tolerance relative to the photo shrinks
    /// as the working width grows: `2.0` at a final width of 1600 px is half the
    /// tolerance it is at 800 px.
    ///
    /// Lower keeps only the mappings both directions agree on closely, at the cost of
    /// coverage; higher keeps more, including some that are wrong.
    pub fn max_round_trip_error(mut self, max_dist: f32) -> Self {
        self.final_max_dist = max_dist;
        self
    }

    /// Runs the pipeline.
    ///
    /// Pass the photos by value when you no longer need them: the run scales them to
    /// its working widths up front and then drops the full-resolution originals, which
    /// only frees them if no other `Arc` to them is still alive.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] if the photos differ in size, [`Error::EmptyPhoto`] or
    /// [`Error::PhotoTooSmall`] if either is unusable.
    pub fn run(
        &self,
        photo1: impl Into<Arc<Photo>>,
        photo2: impl Into<Arc<Photo>>,
    ) -> Result<Correspondence, Error> {
        self.run_with_progress(photo1, photo2, |_| {})
    }

    /// Runs the pipeline, calling `on_progress` after the initial matching pass and after
    /// every schedule step.
    ///
    /// # Errors
    /// As [`Self::run`].
    pub fn run_with_progress(
        &self,
        photo1: impl Into<Arc<Photo>>,
        photo2: impl Into<Arc<Photo>>,
        mut on_progress: impl FnMut(Progress),
    ) -> Result<Correspondence, Error> {
        let mapping = self.run_with_control(photo1, photo2, |progress| {
            on_progress(progress);
            ControlFlow::Continue(())
        })?;
        Ok(mapping.expect("a callback that never breaks cannot stop the run"))
    }

    /// Runs the pipeline, letting `on_progress` stop it partway.
    ///
    /// The callback is invoked after the initial matching pass and after every schedule
    /// step, exactly as in [`Self::run_with_progress`]. Returning
    /// `ControlFlow::Break(())` abandons the run and yields `Ok(None)`.
    ///
    /// A stopped run is not an error: nothing about the input was wrong, and the caller
    /// asked for it. That is why this returns an `Option` rather than adding a variant to
    /// [`Error`], every one of which describes a problem with the input.
    ///
    /// A run is abandoned only between steps, so the longest a `Break` waits is one
    /// schedule step — the final steps of [`Quality::Ultra`] work at up to 3200 px and are the
    /// slowest. Cancelling costs the work done so far; there is no partial mapping.
    ///
    /// # Errors
    /// As [`Self::run`].
    pub fn run_with_control(
        &self,
        photo1: impl Into<Arc<Photo>>,
        photo2: impl Into<Arc<Photo>>,
        mut on_progress: impl FnMut(Progress) -> ControlFlow<()>,
    ) -> Result<Option<Correspondence>, Error> {
        let photo1 = photo1.into();
        let photo2 = photo2.into();
        let source_size = (photo1.width(), photo1.height());

        photo1.validate()?;
        photo2.validate()?;
        if (photo1.width(), photo1.height()) != (photo2.width(), photo2.height()) {
            return Err(Error::SizeMismatch {
                first: (photo1.width(), photo1.height()),
                second: (photo2.width(), photo2.height()),
            });
        }

        #[cfg(feature = "bench")]
        let overridden = self.with_env_overrides();
        #[cfg(feature = "bench")]
        let this = &overridden;
        #[cfg(not(feature = "bench"))]
        let this = self;

        let mut steps = this
            .schedule
            .clone()
            .unwrap_or_else(|| this.quality.steps_for(source_size.0));
        if let Some(radius) = this.neighborhood_radius {
            steps
                .iter_mut()
                .for_each(|s| s.neighborhood_radius = radius);
        }
        // The initial matching pass counts as a step, so the reported total matches the
        // number of callbacks.
        let total = steps.len() + 1;

        let mut processor =
            PixelMapProcessor::with_seed(photo1, photo2, this.quality.photo_width(), this.seed);
        processor.set_fill_mode(this.fill_mode.unwrap_or(this.quality.fill_mode()));
        if let Some(radius) = this.init_neighborhood_radius.or(this.neighborhood_radius) {
            processor.set_init_neighborhood_radius(radius);
        }
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &this.gpu {
            processor.set_gpu(gpu.clone());
        }
        if let Some(cache) = &this.photo_cache {
            processor.set_photo_cache(cache.clone());
        }
        processor.set_record_patch_colours(this.record_patch_colours);
        processor.prepare(&steps);
        processor.init();
        #[cfg(feature = "cuda")]
        if let Some(e) = processor.take_gpu_error() {
            return Err(e);
        }
        if on_progress(Progress { step: 1, total }).is_break() {
            return Ok(None);
        }

        for (index, params) in steps.iter().enumerate() {
            params.apply(&mut processor);
            #[cfg(feature = "cuda")]
            if let Some(e) = processor.take_gpu_error() {
                return Err(e);
            }
            if on_progress(Progress {
                step: index + 2,
                total,
            })
            .is_break()
            {
                return Ok(None);
            }
        }

        let comparisons = processor.total_comparisons();
        let (forward, backward) = processor.finish(this.final_max_dist);
        Ok(Some(Correspondence {
            forward,
            backward,
            comparisons,
            source_size,
            patch_colours: processor.patch_colours().cloned(),
        }))
    }
}

#[cfg(feature = "bench")]
impl Builder {
    /// This builder with the experiment overrides from the environment applied, so a
    /// caller that cannot reach these options (the Python binding) can still drive
    /// them. Unset variables change nothing.
    ///
    /// - `PIXELMAP_SCHEDULE`: comma-separated `width:clean_max_dist[:radius]` steps.
    /// - `PIXELMAP_RADIUS`: [`Self::neighborhood_radius`], except that with
    ///   `PIXELMAP_SCHEDULE` it only fills in the steps that name no radius.
    /// - `PIXELMAP_INIT_RADIUS`: [`Self::init_neighborhood_radius`].
    /// - `PIXELMAP_FILL`: `off`, `plain` or `checked`.
    /// - `PIXELMAP_GPU`: `1` runs on the first CUDA device, opened once per process, `0`
    ///   on the CPU. With the `cuda` feature only.
    fn with_env_overrides(&self) -> Builder {
        let mut b = self.clone();
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let radius = |name: &str| {
            var(name).map(|v| {
                let r = v.trim().parse();
                checked_radius(r.unwrap_or_else(|_| panic!("{name} is a radius")))
            })
        };
        let env_radius = radius("PIXELMAP_RADIUS");
        if let Some(r) = radius("PIXELMAP_INIT_RADIUS").or(env_radius) {
            b = b.init_neighborhood_radius(r);
        }
        if let Some(v) = var("PIXELMAP_SCHEDULE") {
            let steps = v
                .split(',')
                .map(|step| {
                    let mut f = step.trim().split(':');
                    let (w, d) = (f.next(), f.next());
                    let r = f.next();
                    assert!(
                        d.is_some() && f.next().is_none(),
                        "PIXELMAP_SCHEDULE step is width:dist[:radius], not {step}"
                    );
                    IterationParams {
                        photo_width: w.unwrap().parse().expect("PIXELMAP_SCHEDULE width"),
                        grid_cell_size: 5,
                        neighborhood_radius: r
                            .map(|r| r.parse().expect("PIXELMAP_SCHEDULE radius"))
                            .or(env_radius)
                            .unwrap_or(5),
                        smooth_iterations: 2,
                        clean_max_dist: d.unwrap().parse().expect("PIXELMAP_SCHEDULE dist"),
                    }
                })
                .collect::<Vec<_>>();
            b.schedule = Some(steps);
        } else if let Some(r) = env_radius {
            b = b.neighborhood_radius(r);
        }
        if let Some(v) = var("PIXELMAP_FILL") {
            b.fill_mode = Some(match v.trim() {
                "off" => FillMode::Off,
                "plain" => FillMode::Plain,
                "checked" => FillMode::Checked,
                other => panic!("PIXELMAP_FILL must be off, plain or checked, not {other}"),
            });
        }
        #[cfg(feature = "cuda")]
        if let Some(v) = var("PIXELMAP_GPU") {
            b.gpu = match v.trim() {
                "0" => None,
                "1" => Some(env_gpu()),
                other => panic!("PIXELMAP_GPU must be 0 or 1, not {other}"),
            };
        }
        b
    }
}

/// The device `PIXELMAP_GPU=1` runs on, opened by the first run that asks for it: a
/// context costs most of a second, far more than a small run.
#[cfg(all(feature = "bench", feature = "cuda"))]
fn env_gpu() -> crate::Gpu {
    static GPU: std::sync::OnceLock<crate::Gpu> = std::sync::OnceLock::new();
    GPU.get_or_init(|| crate::Gpu::new().unwrap_or_else(|e| panic!("PIXELMAP_GPU=1, but {e}")))
        .clone()
}

/// `radius`, if it is a usable disc radius.
fn checked_radius(radius: usize) -> usize {
    assert!(
        (1..=MAX_NEIGHBORHOOD_RADIUS).contains(&radius),
        "neighborhood radius must be in 1..={MAX_NEIGHBORHOOD_RADIUS}, not {radius}"
    );
    radius
}

/// Maps two photos onto each other with every default.
///
/// Shorthand for `Correspondence::builder().run(photo1, photo2)`.
///
/// # Errors
/// As [`Builder::run`].
pub fn correspond(
    photo1: impl Into<Arc<Photo>>,
    photo2: impl Into<Arc<Photo>>,
) -> Result<Correspondence, Error> {
    Correspondence::builder().run(photo1, photo2)
}
