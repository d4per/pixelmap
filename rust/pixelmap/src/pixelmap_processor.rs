//! The pipeline driver behind [`crate::Correspondence`].

use crate::affine_transform::AffineTransform;
use crate::circular_feature_descriptor_matcher::{
    CircularFeatureDescriptorMatcher, FeatureMatch, DEFAULT_MATCH_STRIDE,
};
use crate::correspondence_mapping_algorithm::CorrespondenceMappingAlgorithm;
use crate::dense_photo_map::DensePhotoMap;
use crate::patch_colours::PatchColours;
use crate::photo::Photo;
use crate::processing_mode::{IterationParams, MAX_NEIGHBORHOOD_RADIUS};
use crate::seeds;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// The seed [`PixelMapProcessor::new`] uses when the caller does not pick one.
///
/// A fixed value rather than OS entropy: a library that returns a different answer each
/// time it is called is hard to test against and hard to build on, so reproducibility is
/// the default and [`PixelMapProcessor::with_seed`] is the way to vary it.
pub const DEFAULT_SEED: u64 = 0x5049_5845_4C4D_4150; // "PIXELMAP"

/// Manages a pipeline for finding and refining a mapping between two images (`photo1` and `photo2`).
///
/// The process typically involves:
/// 1. **Circular feature extraction and matching** on scaled versions of the photos.
/// 2. Initializing a `CorrespondenceMappingAlgorithm` with matched points.
/// 3. Iterative refinement steps that remove outliers, smooth the mappings, and further optimize.
/// 4. Producing final [DensePhotoMap]s describing forward (`photo1` → `photo2`) and backward (`photo2` → `photo1`) transformations.
pub struct PixelMapProcessor {
    /// The two full-resolution images to be matched, until [`Self::prepare`] has
    /// scaled everything the run will need from them and let them go.
    sources: Option<(Arc<Photo>, Arc<Photo>)>,

    /// Width of the full-resolution images, which outlives them.
    source_width: usize,

    /// The raw forward (`photo1` → `photo2`) and backward maps the last solve ended
    /// with, before any outlier removal. `None` until [`Self::init`] has run.
    ///
    /// Only the maps are kept, not the solvers that produced them. A solver holds per-cell
    /// state and queue buffers worth about 60 MB at 3200 px, and keeping the previous
    /// step's pair alive while the next one ran made two pairs coexist: that was the peak
    /// of a `Quality::Ultra` run.
    maps: Option<(DensePhotoMap, DensePhotoMap)>,

    /// A running total of all comparisons made by both correspondence managers.
    total_comparisons: usize,

    /// The initial width used for scaling the photos, if needed, during setup.
    initial_photo_width: usize,

    /// Base seed for the two solvers' queue shuffling. See [`PixelMapProcessor::with_seed`].
    seed: u64,

    /// Counts the solvers built by *this* processor, so each gets a distinct RNG stream
    /// without reaching for process-global state. Purely local, so the mapping depends
    /// only on the inputs and `seed` — not on what the rest of the process has done.
    algorithms_built: u64,

    /// Scaled copies of `photo1`/`photo2`, keyed by `(photo index, target width)`.
    ///
    /// Every `iterate()` builds two managers and each used to rescale both originals
    /// from full resolution, even though the schedule only ever asks for three distinct
    /// widths and the two managers of one iteration need the very same pair of images
    /// with their roles swapped. At `high` that was 52 resamples of a 4096x2304 source.
    scaled: HashMap<(usize, usize), Arc<Photo>>,

    /// The working widths still to come, in order, the init solve's first: set by
    /// [`Self::prepare`] from the schedule, and `None` for a caller that runs without
    /// one. Each step drops the entries of `scaled` that no later step will ask for.
    widths_ahead: Option<VecDeque<usize>>,

    /// The disc radius of the init solve, the one seeded from the feature matches; see
    /// [`Self::set_init_neighborhood_radius`].
    init_radius: usize,

    /// How [`Self::finish`] fills the cells the final map left empty; see
    /// [`FillMode`].
    fill_mode: FillMode,

    /// The raw forward and backward maps of the last step at each earlier working width,
    /// most recent last. Only collected when `fill_mode` is not [`FillMode::Off`].
    history: Vec<(DensePhotoMap, DensePhotoMap)>,

    /// Whether [`Self::iterate`] has run, so that the init solve's map, which is far
    /// rougher than anything after it, is not kept in `history`.
    iterated: bool,

    /// Where the scaled copies of the sources come from and go, if they are shared with
    /// other runs; see [`crate::PhotoCache`].
    photo_cache: Option<crate::PhotoCache>,

    /// Whether each solve keeps the colours of its patches; see
    /// [`Self::set_record_patch_colours`].
    record_patch_colours: bool,

    /// The forward and backward patch colours of the last solve, when recorded.
    patch_colours: Option<(PatchColours, PatchColours)>,

    /// The device the solves run on, if not the CPU.
    #[cfg(feature = "cuda")]
    gpu: Option<crate::Gpu>,

    /// The first error the device reported. The step it happened in ends with empty maps,
    /// and [`crate::Builder`] stops the run with it.
    #[cfg(feature = "cuda")]
    gpu_error: Option<crate::Error>,

    /// The device's copies of `maps`, when the last solve ran there: the next step makes
    /// its seeds from them without the maps leaving the device.
    #[cfg(feature = "cuda")]
    device_maps: Option<(crate::cuda::DeviceMap, crate::cuda::DeviceMap)>,

    /// The working widths after the init solve's, being scaled on a thread of their own
    /// while the device runs the solves; see [`Self::prepare`]. [`Self::scaled`] takes
    /// them as it needs them.
    #[cfg(feature = "cuda")]
    scaling: Option<Scaling>,
}

/// The scaled copies of the sources a thread of their own is making, in the order the
/// steps ask for them; see [`PixelMapProcessor::prepare`].
#[cfg(feature = "cuda")]
struct Scaling {
    photos: std::sync::mpsc::Receiver<ScaledPhoto>,
    thread: std::thread::JoinHandle<()>,
}

/// A scaled copy of a source, keyed as in [`PixelMapProcessor`]'s `scaled`.
#[cfg(feature = "cuda")]
type ScaledPhoto = ((usize, usize), Arc<Photo>);

/// `sources` scaled to each `(index into sources, width)` of `keys`, in order, each
/// handed to `take` as soon as it is made, and each source let go as soon as its last
/// width is made. Stops early if `take` returns false.
#[cfg(feature = "cuda")]
fn scale_widths(
    keys: &[(usize, usize)],
    sources: [Arc<Photo>; 2],
    cache: Option<&crate::PhotoCache>,
    mut take: impl FnMut(ScaledPhoto) -> bool,
) {
    let mut sources = sources.map(Some);
    for (i, &(which, width)) in keys.iter().enumerate() {
        let source = sources[which]
            .as_ref()
            .expect("let go only after its last width");
        if !take(((which, width), scale_with(cache, source, width))) {
            return;
        }
        if keys[i + 1..].iter().all(|&(w, _)| w != which) {
            sources[which] = None;
        }
    }
}

/// `source` scaled to `width`, from `cache` if there is one, and kept there.
fn scale_with(cache: Option<&crate::PhotoCache>, source: &Arc<Photo>, width: usize) -> Arc<Photo> {
    match cache {
        Some(cache) => cache.scaled(source, width),
        None => Arc::new(source.scaled_to_width(width)),
    }
}

/// What one solve starts from: the arguments of
/// [`CorrespondenceMappingAlgorithm::with_scaled`] and the seeds it is given. Both engines
/// start from the same job.
pub(crate) struct SolveJob {
    pub(crate) photo1: Arc<Photo>,
    pub(crate) photo2: Arc<Photo>,
    pub(crate) cell_size: usize,
    pub(crate) radius: usize,
    pub(crate) seed: u64,
    pub(crate) seeds: Seeds,
}

/// The seeds a solve starts from: in host memory, or, between two solves on a device,
/// in device memory, where the last solve's maps made them.
pub(crate) enum Seeds {
    Host(Vec<AffineTransform>),
    #[cfg(feature = "cuda")]
    Device(crate::cuda::DeviceSeeds),
}

impl From<Vec<AffineTransform>> for Seeds {
    fn from(seeds: Vec<AffineTransform>) -> Self {
        Seeds::Host(seeds)
    }
}

impl Seeds {
    /// The seeds in host memory, brought over from the device if they are there.
    pub(crate) fn into_host(self) -> Vec<AffineTransform> {
        match self {
            Seeds::Host(seeds) => seeds,
            #[cfg(feature = "cuda")]
            Seeds::Device(seeds) => seeds.download().unwrap_or_default(),
        }
    }
}

impl SolveJob {
    /// The CPU solver for this job, seeded.
    pub(crate) fn into_cpu(self) -> CorrespondenceMappingAlgorithm {
        let mut solver = CorrespondenceMappingAlgorithm::with_scaled(
            self.photo1,
            self.photo2,
            self.cell_size,
            self.radius,
            self.seed,
        );
        solver.push_seeds(self.seeds.into_host());
        solver
    }

    /// The map of this job's grid with no cell mapped.
    #[cfg(feature = "cuda")]
    fn empty_map(&self) -> DensePhotoMap {
        DensePhotoMap::with_cell_size(
            self.photo1.clone(),
            self.photo2.clone(),
            self.photo1.width.saturating_sub(1) / self.cell_size + 1,
            self.photo1.height.saturating_sub(1) / self.cell_size + 1,
            self.cell_size,
        )
    }
}

/// How [`PixelMapProcessor::finish`] treats the cells the final map left empty.
///
/// Every schedule step starts a fresh solver from the previous step's cleaned map, so a
/// region that loses the round-trip check at a fine working width is gone even if a
/// coarser step had mapped it consistently. Filling takes such cells from the last map
/// of each earlier width instead, finest first.
///
/// The filled cells were mapped consistently at a coarser width but not confirmed at the
/// final one, so they are less precise than the rest: filling trades end-point accuracy
/// for coverage. [`crate::Quality::Low`] leaves it off; the higher presets use
/// [`FillMode::Plain`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FillMode {
    /// Leave empty cells empty.
    #[default]
    Off,
    /// Take an empty cell from the most recent earlier map that answers there.
    Plain,
    /// As `Plain`, then run the round trip again on the filled cells against the filled
    /// maps of the other direction, with the threshold the earlier map was cleaned with.
    Checked,
}

impl PixelMapProcessor {
    /// Constructs a new `PixelMapProcessor` with the given `photo1`, `photo2`, and an `initial_photo_width`.
    ///
    /// The width is used to scale images down (if needed) before feature extraction. Until
    /// [`Self::init`] runs, the processor holds empty maps.
    ///
    /// # Parameters
    /// - `photo1`: The first [Photo].
    /// - `photo2`: The second [Photo].
    /// - `photo_width`: The width to which images may be scaled, ensuring
    ///   consistent dimensions during feature matching.
    ///
    /// # Returns
    /// A new `PixelMapProcessor` ready to be initialized.
    pub fn new(photo1: Arc<Photo>, photo2: Arc<Photo>, photo_width: usize) -> Self {
        Self::with_seed(photo1, photo2, photo_width, DEFAULT_SEED)
    }

    /// Same as [`Self::new`], but pins the seed that drives the solvers' queue shuffling.
    ///
    /// The order in which the queue is drained decides which local optimum the relaxation
    /// settles into, so the seed is what makes a run reproducible: the same photos, the
    /// same schedule and the same seed give the same mapping. [`Self::new`] uses
    /// [`DEFAULT_SEED`], so reproducibility is the default rather than something the
    /// caller has to opt into.
    pub fn with_seed(
        photo1: Arc<Photo>,
        photo2: Arc<Photo>,
        photo_width: usize,
        seed: u64,
    ) -> Self {
        PixelMapProcessor {
            source_width: photo1.width,
            sources: Some((photo1, photo2)),
            maps: None,
            total_comparisons: 0,
            initial_photo_width: photo_width,
            seed,
            algorithms_built: 0,
            scaled: HashMap::new(),
            widths_ahead: None,
            init_radius: 5,
            fill_mode: FillMode::Off,
            history: Vec::new(),
            iterated: false,
            photo_cache: None,
            record_patch_colours: false,
            patch_colours: None,
            #[cfg(feature = "cuda")]
            gpu: None,
            #[cfg(feature = "cuda")]
            gpu_error: None,
            #[cfg(feature = "cuda")]
            device_maps: None,
            #[cfg(feature = "cuda")]
            scaling: None,
        }
    }

    /// Runs the feature matching and the solves on `gpu` from now on.
    #[cfg(feature = "cuda")]
    pub(crate) fn set_gpu(&mut self, gpu: crate::Gpu) {
        self.gpu = Some(gpu);
    }

    /// Takes the scaled copies of the sources from `cache`, making the missing ones
    /// there. Call it before [`Self::prepare`].
    pub(crate) fn set_photo_cache(&mut self, cache: crate::PhotoCache) {
        self.photo_cache = Some(cache);
    }

    /// `source` scaled to `width`, from the photo cache if there is one.
    fn scale(&self, source: &Arc<Photo>, width: usize) -> Arc<Photo> {
        scale_with(self.photo_cache.as_ref(), source, width)
    }

    /// The error the device failed with, if it did; see [`Self::gpu_error`].
    #[cfg(feature = "cuda")]
    pub(crate) fn take_gpu_error(&mut self) -> Option<crate::Error> {
        self.gpu_error.take()
    }

    /// Makes every solve keep the colours of its patches, for [`Self::patch_colours`].
    /// Off by default. Costs one extra disc per cell after each solve. Only the CPU
    /// solver records them; a solve on the GPU leaves none.
    ///
    /// **Experimental**; see [`crate::patch_colours`].
    pub fn set_record_patch_colours(&mut self, on: bool) {
        self.record_patch_colours = on;
    }

    /// The forward (`photo1` cells) and backward (`photo2` cells) patch colours of the
    /// last solve, if [`Self::set_record_patch_colours`] asked for them. After
    /// [`Self::finish`], only the cells that passed its round-trip check keep theirs.
    ///
    /// **Experimental**; see [`crate::patch_colours`].
    pub fn patch_colours(&self) -> Option<&(PatchColours, PatchColours)> {
        self.patch_colours.as_ref()
    }

    /// Sets how [`Self::finish`] fills empty cells. Defaults to [`FillMode::Off`]; the
    /// presets' choice is [`crate::Quality::fill_mode`].
    ///
    /// Call it before the first [`Self::iterate`]: the maps it fills from are collected
    /// as the iterations run.
    pub fn set_fill_mode(&mut self, mode: FillMode) {
        self.fill_mode = mode;
    }

    /// Sets the disc radius of the solve [`Self::init`] runs from the feature matches.
    /// Defaults to 5. Each [`Self::iterate`] takes its own radius.
    ///
    /// Call it before [`Self::init`]. See
    /// [`Builder::init_neighborhood_radius`](crate::Builder::init_neighborhood_radius).
    ///
    /// # Panics
    /// If `radius` is 0 or above [`MAX_NEIGHBORHOOD_RADIUS`].
    pub fn set_init_neighborhood_radius(&mut self, radius: usize) {
        assert!(
            (1..=MAX_NEIGHBORHOOD_RADIUS).contains(&radius),
            "neighborhood radius must be in 1..={MAX_NEIGHBORHOOD_RADIUS}, not {radius}"
        );
        self.init_radius = radius;
    }

    /// The width of the full-resolution photos, which [`crate::Quality::steps_for`]
    /// takes to fit a schedule to them.
    pub fn source_width(&self) -> usize {
        self.source_width
    }

    /// Hands out the next solver seed for this processor.
    ///
    /// Mixing a local counter in keeps the forward and backward passes on separate
    /// streams (they would otherwise shuffle identically) while staying a pure function
    /// of `seed` and the number of solvers built so far.
    fn next_seed(&mut self) -> u64 {
        let n = self.algorithms_built;
        self.algorithms_built += 1;
        self.seed ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// Returns `photo1` (`which == 0`) or `photo2` (`which == 1`) scaled to `width`,
    /// computing it at most once per `(photo, width)` pair.
    ///
    /// # Panics
    /// If the width was not scaled before [`Self::prepare`] released the sources. Only
    /// [`crate::Builder`] calls `prepare`, with the whole schedule it is about to run.
    fn scaled(&mut self, which: usize, width: usize) -> Arc<Photo> {
        if let Some(p) = self.scaled.get(&(which, width)) {
            return p.clone();
        }
        #[cfg(feature = "cuda")]
        if let Some(scaling) = &self.scaling {
            // Wait for this copy, keeping the ones made before it.
            while let Ok((key, photo)) = scaling.photos.recv() {
                self.scaled.insert(key, photo.clone());
                if key == (which, width) {
                    return photo;
                }
            }
            // The thread has made all it was asked for, or panicked.
            let scaling = self.scaling.take().expect("checked above");
            if let Err(panic) = scaling.thread.join() {
                std::panic::resume_unwind(panic);
            }
            return self.scaled(which, width);
        }
        let (photo1, photo2) = self
            .sources
            .as_ref()
            .expect("every working width is scaled before the sources are released");
        let src = if which == 0 { photo1 } else { photo2 };
        let p = self.scale(src, width);
        self.scaled.insert((which, width), p.clone());
        p
    }

    /// The width [`Self::init`] works at.
    fn init_width(&self) -> usize {
        usize::min(self.initial_photo_width, self.source_width)
    }

    /// Scales the photos to every width [`Self::init`] and `steps` will ask for, then
    /// drops the full-resolution originals.
    ///
    /// Those are by far the largest buffers of a run — 75 MB for a 4096x2304 pair — and
    /// nothing reads them once each working width has been made, so holding them for the
    /// whole run only raised the peak. They are freed only if this processor held the
    /// last reference to them.
    ///
    /// On a device, only photo 1's copy at the init solve's width is made here. The rest
    /// are made on a thread of their own, photo 2's init copy first, while the device
    /// works through the feature matching and the init solve and the host would only wait
    /// for it; the sources live until that thread is done.
    pub(crate) fn prepare(&mut self, steps: &[IterationParams]) {
        let widths: VecDeque<usize> = std::iter::once(self.init_width())
            .chain(steps.iter().map(|s| s.photo_width))
            .collect();
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() {
            if let Some(sources) = self.sources.take() {
                self.prepare_beside_the_device(sources, &widths);
            }
            self.widths_ahead = Some(widths);
            return;
        }
        // One photo at a time, each let go as soon as its own widths are made, so the
        // second source is the only one alive while the second photo's widths are scaled.
        if let Some((photo1, photo2)) = self.sources.take() {
            for (which, source) in [(0, photo1), (1, photo2)] {
                for &width in &widths {
                    if !self.scaled.contains_key(&(which, width)) {
                        let scaled = self.scale(&source, width);
                        self.scaled.insert((which, width), scaled);
                    }
                }
            }
        }
        self.widths_ahead = Some(widths);
    }

    /// [`Self::prepare`] on a device: photo 1 at the init width now, the rest on a thread
    /// of their own, or here if no thread can be had.
    #[cfg(feature = "cuda")]
    fn prepare_beside_the_device(
        &mut self,
        (photo1, photo2): (Arc<Photo>, Arc<Photo>),
        widths: &VecDeque<usize>,
    ) {
        let init = self.init_width();
        if !self.scaled.contains_key(&(0, init)) {
            let scaled = self.scale(&photo1, init);
            self.scaled.insert((0, init), scaled);
        }
        // In the order they are asked for, both photos of a width at once: photo 2 at
        // the init width first, which the matcher asks for once photo 1's tree is
        // building.
        let mut later: Vec<(usize, usize)> = Vec::new();
        for &width in widths {
            for which in [0, 1] {
                let key = (which, width);
                if !self.scaled.contains_key(&key) && !later.contains(&key) {
                    later.push(key);
                }
            }
        }
        if later.is_empty() {
            return;
        }
        let (sender, photos) = std::sync::mpsc::channel();
        let (sources, keys) = ([photo1.clone(), photo2.clone()], later.clone());
        let cache = self.photo_cache.clone();
        let thread = std::thread::Builder::new().name("pixelmap-scale".into());
        // A send fails only once the processor is gone, and then nothing needs the rest.
        let scale = move || {
            scale_widths(&keys, sources, cache.as_ref(), |p| sender.send(p).is_ok());
        };
        match thread.spawn(scale) {
            Ok(thread) => self.scaling = Some(Scaling { photos, thread }),
            Err(_) => {
                let scaled = &mut self.scaled;
                let cache = self.photo_cache.as_ref();
                scale_widths(&later, [photo1, photo2], cache, |(key, photo)| {
                    scaled.insert(key, photo);
                    true
                });
            }
        }
    }

    /// Called once a step's solvers hold their photos: forgets the scaled photos that no
    /// later step will ask for. The solvers keep what they hold alive until they finish.
    fn step_started(&mut self) {
        let Some(ahead) = self.widths_ahead.as_mut() else {
            return;
        };
        ahead.pop_front();
        self.scaled.retain(|&(_, width), _| ahead.contains(&width));
    }

    /// Performs the initial matching step:
    /// 1. Scales both `photo1` and `photo2` to `initial_photo_width` (if needed).
    /// 2. Extracts circular feature descriptors and matches them with
    ///    `CircularFeatureDescriptorMatcher`.
    /// 3. Initializes new `CorrespondenceMappingAlgorithm` instances with the matched points.
    /// 4. Runs both correspondence managers until completion.
    ///
    /// Upon completion, `total_comparisons` is updated with the sum of both managers' comparisons.
    pub fn init(&mut self) {
        // Extract circular feature descriptors from the photos scaled down if needed,
        // match them across the two images, and seed both directions from the matches:
        // photo1 → photo2, and the reverse.
        let width = self.init_width();
        const INIT_CELL_SIZE: usize = 5;
        let (forward, backward) = self.init_seeds(width, INIT_CELL_SIZE);

        // The solves work on the photos the matches were found in.
        let w = self.scaled(0, width).width;
        let (s1, s2) = (self.scaled(0, w), self.scaled(1, w));
        let (seed1, seed2) = (self.next_seed(), self.next_seed());
        let r = self.init_radius;
        let forward = SolveJob {
            photo1: s1.clone(),
            photo2: s2.clone(),
            cell_size: INIT_CELL_SIZE,
            radius: r,
            seed: seed1,
            seeds: forward,
        };
        let backward = SolveJob {
            photo1: s2,
            photo2: s1,
            cell_size: INIT_CELL_SIZE,
            radius: r,
            seed: seed2,
            seeds: backward,
        };

        self.step_started();
        self.total_comparisons = 0;
        self.solve(forward, backward);
    }

    /// The seeds of the init solves, forward from photo 1 to photo 2 at `width` and
    /// backward, on grids of `cell_size`: one per feature match, each match seeding both
    /// directions. On the device if there is one, where the matches are found and the
    /// seeds made without either coming over; there a seed's rotation may differ from the
    /// host's by an ulp, and photo 2 may still be being scaled while the device starts on
    /// photo 1 (see [`Self::prepare`]). A device failure leaves no seeds, and is kept for
    /// [`crate::Builder`].
    fn init_seeds(&mut self, width: usize, cell_size: usize) -> (Seeds, Seeds) {
        const CIRCLE_RADIUS: usize = 10;
        let photo1 = self.scaled(0, width);
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.gpu.clone() {
            let stride = DEFAULT_MATCH_STRIDE;
            let photo2 = || self.scaled(1, width);
            return match crate::cuda::match_seeds(
                &gpu,
                &photo1,
                photo2,
                CIRCLE_RADIUS,
                stride,
                cell_size,
            ) {
                Ok(Some((forward, backward))) => (Seeds::Device(forward), Seeds::Device(backward)),
                Ok(None) => (Vec::new().into(), Vec::new().into()),
                Err(e) => {
                    self.gpu_error.get_or_insert(e);
                    (Vec::new().into(), Vec::new().into())
                }
            };
        }
        let photo2 = self.scaled(1, width);
        let pairs: Vec<FeatureMatch> = CircularFeatureDescriptorMatcher::match_photos(
            &photo1,
            &photo2,
            CIRCLE_RADIUS,
            DEFAULT_MATCH_STRIDE,
        );
        let (forward, backward) = crate::rows::map_unzip(&pairs, |m| {
            let (x1, y1, x2, y2) = (m.x1 as f32, m.y1 as f32, m.x2 as f32, m.y2 as f32);
            let vv = -m.angle_delta;
            (
                seeds::from_match(x1, y1, x2, y2, vv, cell_size),
                seeds::from_match(x2, y2, x1, y1, -vv, cell_size),
            )
        });
        (forward.into(), backward.into())
    }

    /// Returns the total number of comparisons made so far by the two correspondence managers.
    pub fn total_comparisons(&self) -> usize {
        self.total_comparisons
    }

    /// Performs an **iteration** of the mapping refinement process:
    ///
    /// 1. Takes the maps the previous solve ended with.
    /// 2. Removes outliers in each map by checking consistency with the other map.
    /// 3. Smooths (averages) each map over several iterations to reduce noise.
    /// 4. Builds a new pair of solvers from the smoothed maps.
    /// 5. Runs both to completion and keeps their maps.
    /// 6. Accumulates the total comparison count.
    ///
    /// # Parameters
    /// - `photo_width`: Used to control internal scaling for the re-init step.
    /// - `grid_cell_size`: A parameter for how large each grid cell is in the new managers.
    /// - `neighborhood_radius`: Another parameter controlling how far each manager looks for matches.
    /// - `smooth_iterations`: How many times to smooth (average) the grid maps.
    /// - `clean_max_dist`: Maximum distance threshold used in outlier removal.
    pub fn iterate(
        &mut self,
        photo_width: usize,
        grid_cell_size: usize,
        neighborhood_radius: usize,
        smooth_iterations: usize,
        clean_max_dist: f32,
    ) {
        let (pm1, pm2) = self
            .maps
            .as_ref()
            .expect("init() must run before iterate()");

        // Keep the last map of each earlier width for `finish` to fill holes from.
        if self.fill_mode != FillMode::Off && self.iterated && pm1.dimensions().0 != photo_width {
            self.history.push((pm1.clone(), pm2.clone()));
        }
        self.iterated = true;

        let (s1, s2) = (self.scaled(0, photo_width), self.scaled(1, photo_width));
        let (seed1, seed2) = (self.next_seed(), self.next_seed());
        let (seeds1, seeds2) = self.next_seeds(
            clean_max_dist,
            smooth_iterations,
            grid_cell_size,
            [s1.width, s2.width],
        );
        let forward = SolveJob {
            seeds: seeds1,
            photo1: s1.clone(),
            photo2: s2.clone(),
            cell_size: grid_cell_size,
            radius: neighborhood_radius,
            seed: seed1,
        };
        let backward = SolveJob {
            seeds: seeds2,
            photo1: s2,
            photo2: s1,
            cell_size: grid_cell_size,
            radius: neighborhood_radius,
            seed: seed2,
        };

        self.step_started();
        self.solve(forward, backward);
    }

    /// The seeds of the next step's forward and backward solves, at the working widths
    /// `widths`, from the last step's maps: those with the outliers removed by the
    /// forward-backward consistency check, smoothed, and rescaled. On the device when the
    /// last solve ran there, with the same result.
    fn next_seeds(
        &mut self,
        clean_max_dist: f32,
        smooth_iterations: usize,
        grid_cell_size: usize,
        widths: [usize; 2],
    ) -> (Seeds, Seeds) {
        #[cfg(feature = "cuda")]
        if let (Some(gpu), Some((forward, backward))) = (&self.gpu, self.device_maps.take()) {
            let step = crate::cuda::NextStep {
                clean_max_dist,
                smooth_iterations,
                cell_size: grid_cell_size,
                widths,
            };
            match crate::cuda::next_seeds(gpu, &forward, &backward, &step) {
                Ok((f, b)) => return (Seeds::Device(f), Seeds::Device(b)),
                // The host has the maps too; the next solve will report the device's
                // trouble if it persists.
                Err(e) => {
                    self.gpu_error.get_or_insert(e);
                }
            }
        }
        let (mut pm1, mut pm2) = self.last_maps();
        pm1.remove_outliers(&pm2, clean_max_dist);
        pm2.remove_outliers(&pm1, clean_max_dist);
        let (pm1_smooth, pm2_smooth) = join(
            || pm1.smooth_grid_points_n_times(smooth_iterations),
            || pm2.smooth_grid_points_n_times(smooth_iterations),
        );
        (
            seeds::from_photomapping(&pm1_smooth, widths[0], grid_cell_size).into(),
            seeds::from_photomapping(&pm2_smooth, widths[1], grid_cell_size).into(),
        )
    }

    /// Copies of [`Self::maps`].
    ///
    /// # Panics
    /// If [`Self::init`] has not run yet.
    fn last_maps(&self) -> (DensePhotoMap, DensePhotoMap) {
        self.maps
            .clone()
            .expect("PixelMapProcessor::init must run before the maps are used")
    }

    /// Runs both solves to completion, on the device if there is one, counts their
    /// comparisons, and keeps their maps. The solvers themselves are dropped here; see
    /// [`Self::maps`].
    fn solve(&mut self, forward: SolveJob, backward: SolveJob) {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu {
            self.patch_colours = None;
            let empty = (forward.empty_map(), backward.empty_map());
            match crate::cuda::solve_pair(gpu, forward, backward) {
                Ok((f, b)) => {
                    self.total_comparisons += f.comparisons + b.comparisons;
                    self.device_maps = Some((
                        crate::cuda::DeviceMap::of(&f.map, f.grid),
                        crate::cuda::DeviceMap::of(&b.map, b.grid),
                    ));
                    self.maps = Some((f.map, b.map));
                }
                Err(e) => {
                    self.gpu_error.get_or_insert(e);
                    self.device_maps = None;
                    self.maps = Some(empty);
                }
            }
            return;
        }
        let (mut forward, mut backward) = (forward.into_cpu(), backward.into_cpu());
        run_both(&mut forward, &mut backward);
        self.total_comparisons += forward.total_comparisons() + backward.total_comparisons();
        self.patch_colours = self
            .record_patch_colours
            .then(|| (forward.patch_colours(), backward.patch_colours()));
        self.maps = Some((forward.get_photo_mapping(), backward.get_photo_mapping()));
    }

    /// Retrieves the final forward and backward mappings, removing any remaining outliers
    /// with a given distance threshold.
    ///
    /// It leaves the processor as it was: it can be called after every [`Self::iterate`]
    /// to look at the mapping so far, and a later call still fills holes from every
    /// earlier working width.
    ///
    /// # Parameters
    /// - `clean_max_dist`: The maximum distance for outlier checking.
    ///   Points whose forward-backward mapping is too large are discarded.
    ///
    /// # Returns
    /// A tuple of two [DensePhotoMap]s:
    /// - First: from `photo1` to `photo2`.
    /// - Second: from `photo2` to `photo1`.
    pub fn finish(&mut self, clean_max_dist: f32) -> (DensePhotoMap, DensePhotoMap) {
        let (mut pm1, mut pm2) = self.last_maps();

        // Remove outliers in both directions.
        pm1.remove_outliers(&pm2, clean_max_dist);
        pm2.remove_outliers(&pm1, clean_max_dist);

        // Before the fill, so that a filled cell, which the last solve did not map, has
        // no colours; the round trip is the one the cells' maps took.
        if let Some((c1, c2)) = &mut self.patch_colours {
            c1.retain(|x, y| !pm1.grid_coordinates(x, y).0.is_nan());
            c2.retain(|x, y| !pm2.grid_coordinates(x, y).0.is_nan());
        }

        if self.fill_mode != FillMode::Off && !self.history.is_empty() {
            fill_from_history(
                &mut pm1,
                &mut pm2,
                &self.history,
                clean_max_dist,
                self.fill_mode == FillMode::Checked,
            );
        }

        (pm1, pm2)
    }

    /// Computes how much of the forward mapping is valid (non-outlier),
    /// by performing a small outlier check with threshold `2.0`.
    ///
    /// # Returns
    /// The fraction of valid cells in the forward map, a value between 0.0 and 1.0.
    pub fn matched_area(&self) -> f32 {
        // Cleaning copies leaves the stored maps alone.
        let (mut pm1, mut pm2) = self.last_maps();

        pm1.remove_outliers(&pm2, 2.0);
        pm2.remove_outliers(&pm1, 2.0);

        pm1.calculate_used_area()
    }
}

/// Fills the empty cells of the final maps `fwd`/`bwd` from `history`, the raw maps of
/// earlier working widths (oldest first); see [`FillMode`].
///
/// Each earlier pair is cleaned with `max_dist` in *its own* grid first, the check it
/// would have had to pass had the schedule ended there. An empty cell then takes its
/// value from the most recent pair that answers at its position. With `checked`, the
/// filled cells must also survive a round trip through the filled map of the other
/// direction, with `max_dist` scaled to the grid of the map the fill came from.
fn fill_from_history(
    fwd: &mut DensePhotoMap,
    bwd: &mut DensePhotoMap,
    history: &[(DensePhotoMap, DensePhotoMap)],
    max_dist: f32,
    checked: bool,
) {
    let width = fwd.dimensions().0 as f32;
    let earlier: Vec<(DensePhotoMap, DensePhotoMap, f32)> = history
        .iter()
        .rev()
        .map(|(a, b)| {
            let (mut a, mut b) = (a.clone(), b.clone());
            a.remove_outliers(&b, max_dist);
            b.remove_outliers(&a, max_dist);
            let scale = a.dimensions().0 as f32 / width;
            (a, b, scale)
        })
        .collect();

    // For each cell, the index into `earlier` its value was filled from.
    //
    // An empty cell's fill depends on its own position alone, never on another cell's
    // fill, so the rows are worked out side by side from the unfilled map, and the fills
    // written after.
    let fill = |map: &mut DensePhotoMap,
                pick: fn(&(DensePhotoMap, DensePhotoMap, f32)) -> &DensePhotoMap| {
        let (gw, gh) = map.grid_dimensions();
        let cs = map.grid_cell_size() as f32;
        let unfilled = &*map;
        let rows = crate::rows::map_rows(gh, |y| {
            let mut row = Vec::new();
            for x in 0..gw {
                if !unfilled.grid_coordinates(x, y).0.is_nan() {
                    continue;
                }
                let (px, py) = (x as f32 * cs, y as f32 * cs);
                for (i, entry) in earlier.iter().enumerate() {
                    let scale = entry.2;
                    if let Some((qx, qy)) = pick(entry).lookup(px * scale, py * scale) {
                        row.push((x, i, qx / scale, qy / scale));
                        break;
                    }
                }
            }
            row
        });
        let mut source = vec![None; gw * gh];
        for (y, row) in rows.into_iter().enumerate() {
            for (x, i, qx, qy) in row {
                map.set_grid_coordinates(x, y, qx, qy);
                source[x + y * gw] = Some(i);
            }
        }
        source
    };
    let fwd_source = fill(fwd, |e| &e.0);
    let bwd_source = fill(bwd, |e| &e.1);

    if checked {
        recheck(fwd, bwd, &fwd_source, &earlier, max_dist);
        recheck(bwd, fwd, &bwd_source, &earlier, max_dist);
    }
}

/// The round trip of [`DensePhotoMap::remove_outliers`], on the filled cells of `map`
/// only, each with `max_dist` scaled from the grid it was filled from to this one.
fn recheck(
    map: &mut DensePhotoMap,
    other: &DensePhotoMap,
    source: &[Option<usize>],
    earlier: &[(DensePhotoMap, DensePhotoMap, f32)],
    max_dist: f32,
) {
    let (gw, gh) = map.grid_dimensions();
    let cs = map.grid_cell_size() as f32;
    for y in 0..gh {
        for x in 0..gw {
            let Some(i) = source[x + y * gw] else {
                continue;
            };
            let limit = max_dist / earlier[i].2;
            let (mx, my) = map.grid_coordinates(x, y);
            let (bx, by) = other.map_photo_pixel(mx, my);
            let (dx, dy) = (x as f32 - bx / cs, y as f32 - by / cs);
            if dx.is_nan() || dy.is_nan() || dx * dx + dy * dy > limit * limit {
                map.set_grid_coordinates(x, y, f32::NAN, f32::NAN);
            }
        }
    }
}

/// Runs the forward and the backward solver to completion, side by side when the
/// `parallel` feature is on.
///
/// The two share nothing mutable — each owns its grid, its queue and its RNG stream, and
/// the photos they read are immutable — so running them at once changes only when the
/// work happens, not what it computes. The mapping is bit-identical to the serial order.
fn run_both(a: &mut CorrespondenceMappingAlgorithm, b: &mut CorrespondenceMappingAlgorithm) {
    join(|| a.run_until_done(), || b.run_until_done());
}

/// `rayon::join` under the `parallel` feature, and the two closures one after the other
/// without it — the configuration a `wasm32-unknown-unknown` build uses.
#[cfg(feature = "parallel")]
fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    rayon::join(a, b)
}

#[cfg(not(feature = "parallel"))]
fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    (a(), b())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(width: usize, height: usize) -> Arc<Photo> {
        Arc::new(Photo {
            img_data: vec![0; width * height * 4],
            width,
            height,
        })
    }

    /// A map over a `width`-wide photo that sends `(x, y)` to `(x + shift, y)`.
    fn shifted_map(width: usize, height: usize, shift: f32) -> DensePhotoMap {
        let (gw, gh) = (width / 5, height / 5);
        let mut map =
            DensePhotoMap::with_cell_size(blank(width, height), blank(width, height), gw, gh, 5);
        for y in 0..gh {
            for x in 0..gw {
                map.set_grid_coordinates(x, y, (x * 5) as f32 + shift, (y * 5) as f32);
            }
        }
        map
    }

    #[test]
    fn filling_only_touches_empty_cells_and_scales_the_earlier_map() {
        let mut fwd = shifted_map(100, 60, 0.0);
        let mut bwd = shifted_map(100, 60, 0.0);
        fwd.set_grid_coordinates(3, 3, 99.0, 99.0); // a value filling must not overwrite
        fwd.set_grid_coordinates(10, 6, f32::NAN, f32::NAN);
        let history = vec![(shifted_map(50, 30, 0.0), shifted_map(50, 30, 0.0))];

        fill_from_history(&mut fwd, &mut bwd, &history, 2.0, false);

        assert_eq!(fwd.grid_coordinates(3, 3), (99.0, 99.0));
        assert_eq!(fwd.grid_coordinates(10, 6), (50.0, 30.0));
    }

    #[test]
    fn a_checked_fill_must_survive_the_other_directions_final_map() {
        let hole = |map: &mut DensePhotoMap| map.set_grid_coordinates(10, 6, f32::NAN, f32::NAN);
        // The earlier pair agrees with itself on a 15 px (at width 50) shift; the final
        // backward map says the photo does not move at all.
        let history = || vec![(shifted_map(50, 30, 15.0), shifted_map(50, 30, -15.0))];

        let (mut fwd, mut bwd) = (shifted_map(100, 60, 0.0), shifted_map(100, 60, 0.0));
        hole(&mut fwd);
        fill_from_history(&mut fwd, &mut bwd, &history(), 2.0, false);
        assert_eq!(
            fwd.grid_coordinates(10, 6),
            (80.0, 30.0),
            "a plain fill keeps it"
        );

        let (mut fwd, mut bwd) = (shifted_map(100, 60, 0.0), shifted_map(100, 60, 0.0));
        hole(&mut fwd);
        fill_from_history(&mut fwd, &mut bwd, &history(), 2.0, true);
        assert!(
            fwd.grid_coordinates(10, 6).0.is_nan(),
            "the round trip is 6 cells off"
        );
        assert_eq!(
            fwd.grid_coordinates(9, 6),
            (45.0, 30.0),
            "unfilled cells stay"
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod device_tests {
    use super::*;
    use crate::correspondence_scoring::tests::noise_photo;

    /// On a device, each step makes its seeds from the maps the last solve left there,
    /// and the solve leaves its own for the next: the maps never have to come over to
    /// make seeds.
    #[test]
    fn steps_on_a_device_seed_from_the_device() {
        let Ok(gpu) = crate::Gpu::new() else {
            eprintln!("skipped: no CUDA device");
            return;
        };
        let photo = noise_photo(240, 160, 5);
        let mut processor = PixelMapProcessor::with_seed(photo.clone(), photo, 120, 1);
        processor.set_gpu(gpu);
        processor.init();
        assert!(processor.device_maps.is_some());
        processor.iterate(240, 5, 5, 2, 2.0);
        assert!(processor.take_gpu_error().is_none());
        // `iterate` used up the device maps the init solve left, and its own solve left
        // new ones, of its width.
        let (forward, _) = processor.device_maps.as_ref().unwrap();
        assert_eq!(forward.grid_width, 240_usize.div_ceil(5));
    }
}
