use crate::ac_grid::ACGrid;
use crate::affine_transform::AffineTransform;
use crate::affine_transform_cell::AffineTransformCell;
use crate::correspondence_scoring::{CorrespondenceScoring, FixedTransform, Samples};
use crate::dense_photo_map::DensePhotoMap;
use crate::patch_colours::PatchColours;
use crate::photo::Photo;
use crate::rng::Rng;
#[cfg(test)]
use crate::seeds;
use std::sync::Arc;

/// How far a cell's score has to drop over one pass before the cell passes its transform
/// on to its neighbours, as a fraction of the score it began the pass with.
///
/// A cell that was empty when the pass began always passes its transform on; this only
/// governs cells that already held one. Replacing a transform by one that scores a
/// fraction of a percent lower is still worth doing for the cell itself, but handing that
/// near-identical transform to four neighbours to score again is where the relaxation's
/// long tail came from.
///
/// Measured on two sets of three real photos (3 to 8 seeds each, judged by how well the
/// three pairwise mappings close the loop A -> B -> C -> A) and on rendered scenes with
/// an exact ground truth: at 0.05 the result stays inside the spread the solver shows
/// from one seed to the next, for about ten percentage points fewer evaluations. At 0.10
/// the loop error on the harder set is visibly worse. On the hardest pairs at
/// `Quality::Low` 0.05 already sits at the weak end of that spread, so this is not a
/// number to raise casually.
const REPRODUCE_GAIN: f32 = 0.05;

/// Whether a cell that began a pass at `score_at_start` and ended it at `score_now`
/// passes its transform on. Only called for cells whose transform changed in the pass.
fn reproduces(score_at_start: f32, score_now: f32) -> bool {
    // `f32::MAX` is the score of an empty cell: whatever filled it is news to the
    // neighbours however well or badly it fits.
    score_at_start == f32::MAX || score_now < score_at_start * (1.0 - REPRODUCE_GAIN)
}

/// The candidates a cell has already evaluated that are worth remembering.
///
/// Scoring is a pure function of a candidate's [`FixedTransform`], a cell's best score
/// only ever falls, and a candidate has to score strictly lower to be accepted. A
/// candidate equal to one the cell has evaluated before would therefore score what that
/// one scored and be rejected, so it can be dropped unscored without changing anything.
///
/// Two are enough to catch the common case. When a cell improves and hands its transform
/// to a neighbour that adopts it unshifted, the neighbour hands the very same transform
/// straight back.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// The candidate whose evaluation produced the cell's current transform.
    accepted: Option<FixedTransform>,
    /// The candidate the cell rejected most recently.
    rejected: Option<FixedTransform>,
}

/// Edge length, in pixels, of the region the queue is grouped by between passes.
///
/// Scoring one transform touches an 11x11 patch of *both* photos. Grouping the queue
/// so that consecutive transforms share most of that patch is what makes the pass
/// cache-resident; at 1600 px the two photos are 5.8 MB each, so an ungrouped pass
/// streams from DRAM.
/// Measured on a 4096x2304 pair at `high`: anything from 6 to 16 performs the same,
/// 4 is worse, and no grouping at all costs about 15%.
const QUEUE_TILE: usize = 10;

/// [`CorrespondenceMappingAlgorithm::order_queue_by_tile`] sorts the queue by key
/// rather than counting it into every tile when there are more than this many tiles per
/// queued transform. Both give the same order; this only picks the faster one.
const SORT_BELOW_TILES_PER_ENTRY: usize = 16;

/// A pass over fewer queued transforms than this runs as one band on the calling
/// thread; see [`CorrespondenceMappingAlgorithm::run_bands`]. Below it, handing the work
/// to other threads costs more than it saves. Measured on a 4128x3096 pair: 1024 beat
/// 4096 by 3–4% at `Medium` through `Ultra`.
const MIN_BANDED_QUEUE: usize = 1024;

/// One queued candidate: the transform `parents[parent]` of
/// [`CorrespondenceMappingAlgorithm`], moved to the grid node `origin`.
///
/// Every candidate after the first pass is a child: a cell's transform at the end of a
/// pass, extrapolated to a neighbour's node. Queuing the four children of a cell as whole
/// transforms stored the same matrix four times, at 28 bytes a child. They now share one
/// copy of it and are 8 bytes each, which at 3200 px, where a pass can queue over a
/// million of them per solver, is most of the queue's memory.
///
/// A seed (a transform queued from outside, not a child) sits at its own origin, which
/// no child ever does; that is how [`resolve`] tells it to use the transform as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueueEntry {
    parent: u32,
    origin_x: u16,
    origin_y: u16,
}

/// The transform `entry` stands for: its parent extrapolated to its node, exactly the
/// value that used to be computed and queued when the parent reproduced.
#[inline(always)]
fn resolve(parents: &[AffineTransform], entry: QueueEntry) -> AffineTransform {
    let p = &parents[entry.parent as usize];
    if (entry.origin_x, entry.origin_y) == (p.origin_x, p.origin_y) {
        *p
    } else {
        p.extrapolate_mapping(entry.origin_x, entry.origin_y)
    }
}

/// Manages an iterative process for matching two images (`photo1` and `photo2`) by
/// assigning an [AffineTransform] to each cell in a grid. The algorithm refines these
/// transforms based on a scoring function (see [CorrespondenceScoring]) until no
/// further improvements are found.
///
/// # How It Works
/// 1. **Initialization**: The images are scaled, a grid is created, and initial transforms
///    are pushed into a queue.
/// 2. **Scoring**: Each transform is evaluated (lower score is better).
/// 3. **Refinement**: Transforms are slightly adjusted, and a cell that ends a pass with a
///    clearly better transform than it began with propagates it to its neighbours,
///    allowing the algorithm to converge over multiple passes.
/// 4. **Final Mapping**: Once no more improvements occur, you can retrieve a [DensePhotoMap]
///    describing the best transforms found for each cell.
pub struct CorrespondenceMappingAlgorithm {
    /// Reference-counted handle to the first (scaled) photo.
    photo1: Arc<Photo>,
    /// Reference-counted handle to the second (scaled) photo.
    photo2: Arc<Photo>,
    /// Size of each grid cell in pixels.
    grid_cell_size: usize,
    /// The candidates of the next pass; see [`QueueEntry`].
    queue: Vec<QueueEntry>,
    /// The transforms `queue` refers to.
    parents: Vec<AffineTransform>,
    /// Scores transforms by comparing corresponding regions of `photo1` and `photo2`.
    scorer: CorrespondenceScoring,
    /// A 2D grid that stores the best-known transform for each cell (and its score).
    ac_grid: ACGrid,
    /// Shuffles the queue between passes.
    ///
    /// Within a pass a cell ends up with the best-scoring candidate it was offered
    /// whatever the order, so the order only decides between candidates that score
    /// exactly the same. That happens often — many candidates resolve to the very same
    /// pixels — and which of them a cell keeps decides what its neighbours are handed
    /// next, so the stream has to be reproducible from the caller's seed for two runs of
    /// the same input to agree.
    rng: Rng,
    /// Reused buffer for the tile-ordering counting sort.
    sort_scratch: Vec<QueueEntry>,
    /// Reused bucket boundaries for the tile-ordering counting sort.
    tile_offsets: Vec<u32>,
    /// Reused `(tile, queue position)` keys for the tile ordering of a small queue.
    sort_keys: Vec<u64>,
    /// Per cell, the candidates it has already evaluated; see [`Seen`].
    seen: Vec<Seen>,
    /// The cells whose transform changed during the pass in progress, in the order they
    /// first did, each with the score it held when the pass began.
    improved: Vec<(u32, f32)>,
    /// Whether a cell is already in `improved`.
    is_improved: Vec<bool>,
    /// Whether candidates a cell has already evaluated are dropped unscored. Always on;
    /// the tests turn it off to check that it changes the work and nothing else.
    skip_seen: bool,
    /// One disc scratch per band of a pass, reused across passes.
    scratch: Vec<Samples>,
    /// The disc radius the scratch is sized for.
    neighborhood_radius: usize,
    /// Comparisons made so far, collected from `scratch` after every pass.
    comparisons: usize,
    /// [`MIN_BANDED_QUEUE`]; the tests lower it to band the small passes they can afford.
    /// Without the `parallel` feature every pass is one band.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    min_banded_queue: usize,
}

/// One band of a pass: a run of the tile-ordered queue, and the grid rows its
/// transforms land in.
struct Band<'a> {
    entries: &'a [QueueEntry],
    first_row: usize,
    cells: &'a mut [AffineTransformCell],
    seen: &'a mut [Seen],
    is_improved: &'a mut [bool],
    scratch: &'a mut Samples,
}

/// What every band of a pass reads.
struct PassContext<'a> {
    scorer: &'a CorrespondenceScoring,
    parents: &'a [AffineTransform],
    grid_width: usize,
    grid_height: usize,
    cell_size: usize,
    photo_width: f32,
    photo_height: f32,
    skip_seen: bool,
}

/// Scores one band's transforms against its cells, last first as the serial pass popped
/// them. Returns the cells that changed, in the order they first did, each with the
/// score it held before; see [`CorrespondenceMappingAlgorithm::run_queue`].
fn run_band(ctx: &PassContext, band: Band) -> Vec<(u32, f32)> {
    let Band {
        entries,
        first_row,
        cells,
        seen,
        is_improved,
        scratch: s,
    } = band;
    let base = first_row * ctx.grid_width;
    let mut improved = Vec::new();
    for &entry in entries.iter().rev() {
        let cm = &resolve(ctx.parents, entry);
        // Skip if the transform is out of scale or its target lies outside photo2.
        let valid = cm.translate_x >= 0.0
            && cm.translate_y >= 0.0
            && cm.translate_x <= ctx.photo_width
            && cm.translate_y <= ctx.photo_height;
        if !cm.is_scale_valid(4.0) || !valid {
            continue;
        }
        // Determine which grid cell the transform belongs to. Optimizing it moves
        // where it lands in `photo2`, never its origin, so this can be decided up
        // front.
        //
        // A transform can sit one cell past the grid: `seeds::from_photomapping`
        // rounds to the nearest grid node, and when a step works at a lower width
        // than the map it starts from, the map's last column or row rounds up to a
        // node at the photo's far edge. There is no cell there to compete for.
        let grid_x = cm.origin_x as usize / ctx.cell_size;
        let grid_y = cm.origin_y as usize / ctx.cell_size;
        if grid_x >= ctx.grid_width || grid_y >= ctx.grid_height {
            continue;
        }
        let cell = grid_x + grid_y * ctx.grid_width;
        // In range: `run_bands` gave this band every row its tile rows contain.
        let local = cell - base;

        // A transform this cell has already evaluated would score the same again and
        // lose; see `Seen`.
        let key = FixedTransform::new(cm);
        let seen_here = seen[local];
        if ctx.skip_seen && (seen_here.accepted == Some(key) || seen_here.rejected == Some(key)) {
            continue;
        }
        // Try it and its +-1 pixel shifts.
        let (score, cm_out) = ctx.scorer.optimize_translation(cm, &key, s);

        // Compare with the current best cell transform/score.
        let square = &cells[local];
        let score_before = square.get_score();
        if score_before > score {
            square.set(cm_out, score);
            seen[local].accepted = Some(key);
            if !is_improved[local] {
                // Remember that the cell changed, and what it had to beat when the pass
                // began. It reproduces after the pass, from whatever it holds by then.
                is_improved[local] = true;
                improved.push((cell as u32, score_before));
            }
        } else {
            seen[local].rejected = Some(key);
        }
    }
    improved
}

impl CorrespondenceMappingAlgorithm {
    /// Creates a new mapping algorithm for the given images and parameters.
    ///
    /// # Parameters
    /// - `photo_width`: The width to which both photos are scaled (preserves aspect ratio).
    /// - `photo1`, `photo2`: References to the original images.
    /// - `grid_cell_size`: Size of each cell in the grid (in pixels).
    /// - `neighborhood_radius`: Radius (in pixels) for the circular neighborhood scoring.
    /// - `seed`: Seeds the queue shuffling. The same seed on the same input reproduces
    ///   the same mapping.
    ///
    /// # Returns
    /// A new `CorrespondenceMappingAlgorithm` with scaled images, an empty queue, and
    /// an initialized scoring mechanism and grid.
    #[cfg(test)]
    pub fn new(
        photo_width: usize,
        photo1: &Photo,
        photo2: &Photo,
        grid_cell_size: usize,
        neighborhood_radius: usize,
        seed: u64,
    ) -> Self {
        // Scale the original photos to the specified width.
        let photo1a = Arc::new(photo1.scaled_to_width(photo_width));
        let photo2a = Arc::new(photo2.scaled_to_width(photo_width));
        Self::with_scaled(photo1a, photo2a, grid_cell_size, neighborhood_radius, seed)
    }

    /// Same as [`Self::new`], but takes photos that have already been scaled to the
    /// working width. Callers that build several algorithms over the same pair of
    /// images can then scale once instead of once per algorithm.
    pub(crate) fn with_scaled(
        photo1: Arc<Photo>,
        photo2: Arc<Photo>,
        grid_cell_size: usize,
        neighborhood_radius: usize,
        seed: u64,
    ) -> Self {
        // Determine how many cells fit in the scaled images. The last cell's origin is
        // `(grid_width - 1) * grid_cell_size`, so the count is derived from the last
        // *pixel* index: `width / grid_cell_size + 1` puts that origin at `width`, one
        // column past the image, where `resolve_disc` finds no pixels to score and the
        // cell can never be filled. That dead column and row then took their neighbours
        // with them through `remove_outliers`, and counted against `coverage()` besides.
        let grid_width = photo1.width.saturating_sub(1) / grid_cell_size + 1;
        let grid_height = photo1.height.saturating_sub(1) / grid_cell_size + 1;

        CorrespondenceMappingAlgorithm {
            photo1: photo1.clone(),
            photo2: photo2.clone(),
            grid_cell_size,
            queue: vec![],
            parents: Vec::new(),
            scorer: CorrespondenceScoring::new(photo1, photo2, neighborhood_radius as isize),
            ac_grid: ACGrid::new(grid_width, grid_height),
            rng: Rng::seed_from_u64(seed),
            sort_scratch: Vec::new(),
            tile_offsets: Vec::new(),
            sort_keys: Vec::new(),
            seen: vec![Seen::default(); grid_width * grid_height],
            improved: Vec::new(),
            is_improved: vec![false; grid_width * grid_height],
            skip_seen: true,
            scratch: Vec::new(),
            neighborhood_radius,
            comparisons: 0,
            min_banded_queue: MIN_BANDED_QUEUE,
        }
    }

    /// Returns the total number of scoring function invocations
    /// performed so far (for diagnostic or debugging purposes): five per scored candidate.
    pub fn total_comparisons(&self) -> usize {
        self.comparisons
    }

    /// Repeatedly processes (and shuffles) the queue of transforms until no more
    /// improvements can be made (i.e., the queue is empty at the end of a cycle).
    pub fn run_until_done(&mut self) {
        loop {
            // Group transforms by image region, shuffling within each region.
            self.order_queue_by_tile();
            let is_done = self.run_queue();
            if is_done {
                break;
            }
        }
    }

    /// Reorders the queue so that transforms whose origins fall in the same tile of
    /// `photo1` are processed together, and shuffles within each tile.
    ///
    /// The original code shuffled the whole queue before every pass, so consecutive
    /// scorings landed on unrelated parts of two multi-megabyte images. Grouping by
    /// tile keeps a pass working inside a region small enough to stay cached; the
    /// `photo2` side follows because the mapping being refined is smooth. The
    /// within-tile shuffle preserves the reason the original shuffled at all — the
    /// bias it avoids is between transforms competing for nearby cells, which is
    /// local. Tiles are visited in serpentine order so that stepping from one tile to
    /// the next is always a step to an adjacent region.
    ///
    /// A large queue is ordered by a counting sort, two linear passes plus a scatter
    /// with buffers reused across passes, which is cheaper than the full-width
    /// Fisher-Yates it replaces. A counting sort costs time in proportion to the number
    /// of tiles as well, though, and that is 77,000 at 3200 px. The relaxation ends in a
    /// long tail of small passes, which spent most of their time on empty tiles. A queue that is small next to the tile count is therefore
    /// sorted by key instead; see [`Self::order_by_sorting`]. Both orders are the same,
    /// and so are the shuffles, so which path runs changes nothing but the time.
    fn order_queue_by_tile(&mut self) {
        let n = self.queue.len();
        if n < 2 {
            return;
        }
        if n * SORT_BELOW_TILES_PER_ENTRY < self.tile_layout().2 {
            self.order_by_sorting();
        } else {
            self.order_by_counting();
        }
    }

    /// The tile grid of [`Self::order_queue_by_tile`]: `(tiles across, tiles down, tiles)`.
    fn tile_layout(&self) -> (usize, usize, usize) {
        let tw = self.photo1.width / QUEUE_TILE + 1;
        let th = self.photo1.height / QUEUE_TILE + 1;
        (tw, th, tw * th)
    }

    /// The position of the tile `cm` starts in, in the serpentine order of
    /// [`Self::order_queue_by_tile`].
    #[inline(always)]
    fn tile_of(cm: &QueueEntry, tw: usize, th: usize) -> usize {
        let tx = (cm.origin_x as usize / QUEUE_TILE).min(tw - 1);
        let ty = (cm.origin_y as usize / QUEUE_TILE).min(th - 1);
        // Serpentine: reverse the x order on odd rows so the last tile of one row
        // is adjacent to the first tile of the next.
        let tx = if ty & 1 == 1 { tw - 1 - tx } else { tx };
        ty * tw + tx
    }

    /// [`Self::order_queue_by_tile`] as a counting sort over every tile.
    fn order_by_counting(&mut self) {
        let n = self.queue.len();
        let (tw, th, n_tiles) = self.tile_layout();

        let queue = std::mem::take(&mut self.queue);
        let mut sorted = std::mem::take(&mut self.sort_scratch);
        let mut offsets = std::mem::take(&mut self.tile_offsets);

        // Tile `t`'s count goes in `offsets[t + 2]`, so that after the prefix sum
        // `offsets[t + 1]` is where tile `t` starts. The scatter then advances it as a
        // cursor, leaving it where tile `t` ends, which is where `t + 1` starts: the
        // finished `offsets[t]..offsets[t + 1]` is tile `t`, with no copy of the
        // boundaries needed to scatter by.
        offsets.clear();
        offsets.resize(n_tiles + 2, 0u32);
        for cm in &queue {
            offsets[Self::tile_of(cm, tw, th) + 2] += 1;
        }
        for i in 2..offsets.len() {
            offsets[i] += offsets[i - 1];
        }

        sorted.clear();
        sorted.resize(n, queue[0]);
        for cm in &queue {
            let cursor = &mut offsets[Self::tile_of(cm, tw, th) + 1];
            sorted[*cursor as usize] = *cm;
            *cursor += 1;
        }

        for w in offsets[..=n_tiles].windows(2) {
            let (a, b) = (w[0] as usize, w[1] as usize);
            if b - a > 1 {
                self.rng.shuffle(&mut sorted[a..b]);
            }
        }

        self.queue = sorted;
        self.sort_scratch = queue;
        self.tile_offsets = offsets;
    }

    /// [`Self::order_queue_by_tile`] by sorting the queue on its tiles, which costs
    /// nothing for the tiles that are empty.
    ///
    /// The key is the tile above the entry's queue position, so equal tiles keep their
    /// queue order, exactly as the counting sort's scatter leaves them. The tiles that
    /// hold more than one entry are then shuffled in increasing order, which is the order
    /// the counting sort shuffles them in, so both draw the same numbers from `rng` for
    /// the same entries.
    fn order_by_sorting(&mut self) {
        let (tw, th, _) = self.tile_layout();

        let queue = std::mem::take(&mut self.queue);
        let mut sorted = std::mem::take(&mut self.sort_scratch);
        let mut keys = std::mem::take(&mut self.sort_keys);

        keys.clear();
        keys.extend(
            queue
                .iter()
                .enumerate()
                .map(|(i, cm)| (Self::tile_of(cm, tw, th) as u64) << 32 | i as u64),
        );
        keys.sort_unstable();

        sorted.clear();
        sorted.extend(keys.iter().map(|&k| queue[k as u32 as usize]));

        let mut a = 0;
        while a < keys.len() {
            let tile = keys[a] >> 32;
            let b = a + keys[a..].iter().take_while(|&&k| k >> 32 == tile).count();
            if b - a > 1 {
                self.rng.shuffle(&mut sorted[a..b]);
            }
            a = b;
        }

        self.queue = sorted;
        self.sort_scratch = queue;
        self.sort_keys = keys;
    }

    /// Adds a new transform to the queue, deriving rotation from the given `angle`.
    /// The transform is then "snapped" to a corresponding grid coordinate; see
    /// [`seeds::from_match`].
    ///
    /// # Parameters
    /// - `x1, y1`: Origin coordinates in `photo1`.
    /// - `x2, y2`: Target coordinates in `photo2`.
    /// - `angle`: Rotation angle (in radians) around `(x1, y1)`.
    #[cfg(test)]
    pub fn add_init_point(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, angle: f32) {
        self.push_seed(seeds::from_match(
            x1,
            y1,
            x2,
            y2,
            angle,
            self.grid_cell_size,
        ));
    }

    /// Queues `seeds`, in order, for the next pass to score.
    pub(crate) fn push_seeds(&mut self, seeds: impl IntoIterator<Item = AffineTransform>) {
        for cm in seeds {
            self.push_seed(cm);
        }
    }

    /// Queues `cm` as it is, for the next pass to score.
    fn push_seed(&mut self, cm: AffineTransform) {
        let parent = u32::try_from(self.parents.len()).expect("fewer than 2^32 transforms");
        self.parents.push(cm);
        self.queue.push(QueueEntry {
            parent,
            origin_x: cm.origin_x,
            origin_y: cm.origin_y,
        });
    }

    /// Runs one pass: scores every queued transform against its grid cell, then lets the
    /// cells that came out of the pass clearly better hand their transform to their
    /// neighbours, which is the queue of the next pass.
    ///
    /// For each transform:
    /// 1. Validates its scale and position (no out-of-bounds).
    /// 2. Drops it unscored if its cell has evaluated the same transform before.
    /// 3. Scores it and its four ±1 pixel shifts.
    /// 4. Stores it in its grid cell if it scores lower than what the cell holds.
    ///
    /// # Who reproduces
    ///
    /// A cell hands on a transform **once per pass, after the pass, from whatever it
    /// holds then** — not at every improvement along the way. It used to queue four
    /// children the moment a transform was accepted, so a transform displaced a moment
    /// later by a better candidate for the same cell had already reproduced, and its
    /// children went on to be scored, sometimes accepted, and to reproduce in turn.
    /// Measured on a 4128x3096 pair at `high`, about half of all evaluations were
    /// children of a transform that left no descendant in the final grid, and a quarter
    /// of all accepted transforms were replaced within the pass that accepted them.
    ///
    /// On top of that, a cell that already held a transform when the pass began hands
    /// its new one on only if the score dropped by more than [`REPRODUCE_GAIN`].
    ///
    /// Together with dropping transforms a cell has already evaluated (see [`Seen`]),
    /// this takes about 40% of the evaluations away. Both the numbers and the checks
    /// that the result did not suffer are described at [`REPRODUCE_GAIN`].
    ///
    /// What was deliberately *not* cut is the spreading of poorly fitting transforms
    /// into cells that have nothing better. That looks like the larger waste — on a
    /// hard pair two thirds of all evaluations land in cells the round-trip check then
    /// discards — but it is how the solver finds the regions it does keep. Limiting how
    /// far a transform may spread through unmapped cells, letting a transform spread
    /// only into worse-fitting cells, and refusing to reproduce from a poorly fitting
    /// entry into an empty cell were all tried, and each cost coverage or accuracy on
    /// the harder of the two photo sets.
    ///
    /// Returns `true` if the queue is empty afterward (no improvements), or
    /// `false` if there are still transforms to process in the next pass.
    fn run_queue(&mut self) -> bool {
        let grid_width = self.ac_grid.get_grid_width();
        let grid_height = self.ac_grid.get_grid_height();

        self.run_bands();

        // Generate child transforms for the neighbours of every cell that came out of
        // the pass clearly better than it went in.
        //
        // These extrapolate the transform the cell holds, which is the *optimized* one,
        // not the candidate that was popped: propagating the pre-optimization transform
        // threw away the +-1 pixel correction `optimize_position` had just found, so
        // every neighbour had to rediscover it. Measured over seven seeds on a 1170x893
        // pair at `medium`, propagating the optimized transform raises the matched area
        // from 0.384 to 0.408 for about 14% more time, the extra time being spent
        // converging to the larger result.
        //
        // The pass is over, so nothing reads the transforms its queue referred to any
        // more: the pool is refilled with the transforms of the cells that reproduce,
        // one each, and their children refer to them.
        let mut improved = std::mem::take(&mut self.improved);
        let mut out_queue: Vec<QueueEntry> = Vec::with_capacity(4 * improved.len());
        let mut parents = std::mem::take(&mut self.parents);
        parents.clear();
        let cell_size = self.grid_cell_size;
        for &(cell, score_at_start) in &improved {
            let cell = cell as usize;
            self.is_improved[cell] = false;
            let (grid_x, grid_y) = (cell % grid_width, cell / grid_width);
            let grid_square = self.ac_grid.get_grid_square(grid_x, grid_y);
            if !reproduces(score_at_start, grid_square.get_score()) {
                continue;
            }
            let Some(cm_out) = grid_square.get_affine_transform() else {
                continue;
            };
            let parent = parents.len() as u32;
            parents.push(cm_out);
            let mut child = |x: usize, y: usize| {
                out_queue.push(QueueEntry {
                    parent,
                    origin_x: (x * cell_size) as u16,
                    origin_y: (y * cell_size) as u16,
                });
            };
            if grid_x > 0 {
                child(grid_x - 1, grid_y);
            }
            if grid_x < grid_width - 1 {
                child(grid_x + 1, grid_y);
            }
            if grid_y > 0 {
                child(grid_x, grid_y - 1);
            }
            if grid_y < grid_height - 1 {
                child(grid_x, grid_y + 1);
            }
        }
        improved.clear();
        self.improved = improved;
        self.parents = parents;

        // Replace the main queue with out_queue for the next pass.
        self.queue = out_queue;
        // If it's empty, the algorithm is done (no further improvements).
        self.queue.is_empty()
    }

    /// The tile row `cm` falls in; see [`Self::order_queue_by_tile`].
    fn tile_row(&self, cm: &QueueEntry) -> usize {
        let th = self.photo1.height / QUEUE_TILE + 1;
        (cm.origin_y as usize / QUEUE_TILE).min(th - 1)
    }

    /// Scores the queue, split into bands of whole tile rows that run side by side.
    ///
    /// The queue is grouped by tile, so a band of whole tile rows holds every candidate
    /// for a band of whole grid rows, in the order the serial pass would score them.
    /// Within a pass a candidate reads and writes only its own cell, so the bands are
    /// independent and the result is the serial one, bit for bit. Only the order the
    /// changed cells are recorded in has to be put back: the serial pass popped the
    /// queue from the back, so the last band's go first.
    fn run_bands(&mut self) {
        let queue = std::mem::take(&mut self.queue);
        let n = queue.len();
        let grid_width = self.ac_grid.get_grid_width();
        let grid_height = self.ac_grid.get_grid_height();

        // Cut points in the queue, at tile-row changes. Up to four bands per thread, so
        // that a band of slow (edge-straddling) discs does not hold the pass up.
        let mut cuts = vec![0usize];
        #[cfg(feature = "parallel")]
        if n >= self.min_banded_queue {
            let min_band = (self.min_banded_queue / 2).max(1);
            let bands = (n / min_band).min(4 * rayon::current_num_threads());
            for i in 1..bands {
                let mut pos = i * n / bands;
                while pos < n && self.tile_row(&queue[pos]) == self.tile_row(&queue[pos - 1]) {
                    pos += 1;
                }
                if pos > *cuts.last().unwrap() && pos < n {
                    cuts.push(pos);
                }
            }
        }
        cuts.push(n);
        let bands = cuts.len() - 1;

        // The grid rows each band owns: from the first row whose cells lie in its first
        // tile row.
        let cs = self.grid_cell_size;
        let mut rows = vec![0usize];
        for &cut in &cuts[1..bands] {
            let ty = self.tile_row(&queue[cut]);
            rows.push(((ty * QUEUE_TILE).div_ceil(cs)).min(grid_height));
        }
        rows.push(grid_height);

        while self.scratch.len() < bands {
            self.scratch.push(Samples::new(self.neighborhood_radius));
        }

        let ctx = PassContext {
            scorer: &self.scorer,
            parents: &self.parents,
            grid_width,
            grid_height,
            cell_size: cs,
            photo_width: self.photo1.width as f32,
            photo_height: self.photo1.height as f32,
            skip_seen: self.skip_seen,
        };
        let mut cells = self.ac_grid.cells_mut();
        let mut seen = &mut self.seen[..];
        let mut is_improved = &mut self.is_improved[..];
        let mut scratch = self.scratch.iter_mut();
        let mut tasks: Vec<Band> = Vec::with_capacity(bands);
        for b in 0..bands {
            let len = (rows[b + 1] - rows[b]) * grid_width;
            let (c, rest) = std::mem::take(&mut cells).split_at_mut(len);
            cells = rest;
            let (sn, rest) = std::mem::take(&mut seen).split_at_mut(len);
            seen = rest;
            let (im, rest) = std::mem::take(&mut is_improved).split_at_mut(len);
            is_improved = rest;
            tasks.push(Band {
                entries: &queue[cuts[b]..cuts[b + 1]],
                first_row: rows[b],
                cells: c,
                seen: sn,
                is_improved: im,
                scratch: scratch.next().expect("one scratch per band"),
            });
        }

        let run = |band: Band| run_band(&ctx, band);
        #[cfg(feature = "parallel")]
        let results: Vec<Vec<(u32, f32)>> = if bands > 1 {
            use rayon::prelude::*;
            tasks.into_par_iter().map(run).collect()
        } else {
            tasks.into_iter().map(run).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Vec<(u32, f32)>> = tasks.into_iter().map(run).collect();

        for r in results.into_iter().rev() {
            self.improved.extend(r);
        }
        for s in &mut self.scratch {
            self.comparisons += s.scored;
            s.scored = 0;
        }
    }

    /// Builds a [DensePhotoMap] from the best transforms currently stored in the [ACGrid].
    /// Each grid cell is translated into a single mapping `(x, y) -> (translate_x, translate_y)`.
    ///
    /// # Returns
    /// A `DensePhotoMap` describing how each cell in `photo1` maps to coordinates in `photo2`.
    pub fn get_photo_mapping(&self) -> DensePhotoMap {
        let ac_grid = &self.ac_grid;
        // The solver laid this grid out, so it passes the spacing rather than letting
        // `DensePhotoMap::new` divide it back out of the photo width — which only
        // recovers it when the width is an exact multiple of the cell size.
        let mut pm = DensePhotoMap::with_cell_size(
            self.photo1.clone(),
            self.photo2.clone(),
            ac_grid.get_grid_width(),
            ac_grid.get_grid_height(),
            self.grid_cell_size,
        );

        for y in 0..ac_grid.get_grid_height() {
            for x in 0..ac_grid.get_grid_width() {
                let grid = self.ac_grid.get_grid_square(x, y);
                // If the cell has a transform, set it in the DensePhotoMap.
                grid.get_affine_transform().iter().for_each(|cmm| {
                    pm.set_grid_coordinates(
                        cmm.origin_x as usize / self.grid_cell_size,
                        cmm.origin_y as usize / self.grid_cell_size,
                        cmm.translate_x,
                        cmm.translate_y,
                    );
                });
            }
        }
        pm
    }

    /// The colours of every mapped cell's patch, through the transform it holds now, on
    /// the grid [`Self::get_photo_mapping`] lays out.
    pub(crate) fn patch_colours(&self) -> PatchColours {
        let (gw, gh) = (
            self.ac_grid.get_grid_width(),
            self.ac_grid.get_grid_height(),
        );
        // The cells are `Cell`s, which cannot be shared across threads; their transforms
        // can.
        let transforms: Vec<Option<AffineTransform>> = (0..gw * gh)
            .map(|i| {
                self.ac_grid
                    .get_grid_square(i % gw, i / gw)
                    .get_affine_transform()
            })
            .collect();
        let (scorer, radius, cell) = (&self.scorer, self.neighborhood_radius, self.grid_cell_size);
        let rows = crate::rows::map_rows(gh, |y| {
            let mut s = Samples::new(radius);
            transforms[y * gw..(y + 1) * gw]
                .iter()
                .enumerate()
                .map(|(x, cm)| {
                    let cm = cm.as_ref()?;
                    debug_assert_eq!(
                        (cm.origin_x as usize, cm.origin_y as usize),
                        (x * cell, y * cell)
                    );
                    scorer.patch_colour(cm, &mut s)
                })
                .collect::<Vec<_>>()
        });
        PatchColours::new(
            gw,
            gh,
            self.grid_cell_size,
            self.neighborhood_radius,
            rows.into_iter().flatten().collect(),
        )
    }
}

/// Views into the solver for the GPU solver's tests, which hold it to the CPU's passes.
#[cfg(all(test, feature = "cuda"))]
impl CorrespondenceMappingAlgorithm {
    /// One pass, exactly as [`Self::run_until_done`] runs it. True if the queue is empty
    /// afterwards.
    pub(crate) fn pass_for_tests(&mut self) -> bool {
        self.order_queue_by_tile();
        self.run_queue()
    }

    /// Every cell's transform and score, row by row.
    pub(crate) fn cells_for_tests(&self) -> Vec<(Option<AffineTransform>, f32)> {
        let grid = &self.ac_grid;
        (0..grid.get_grid_height())
            .flat_map(|y| (0..grid.get_grid_width()).map(move |x| (x, y)))
            .map(|(x, y)| {
                let square = grid.get_grid_square(x, y);
                (square.get_affine_transform(), square.get_score())
            })
            .collect()
    }

    /// The queued candidates, resolved, each with the cell of the transform it descends
    /// from.
    pub(crate) fn queue_for_tests(&self) -> Vec<(usize, AffineTransform)> {
        let gw = self.ac_grid.get_grid_width();
        self.queue
            .iter()
            .map(|&e| {
                let p = &self.parents[e.parent as usize];
                let cs = self.grid_cell_size;
                let cell = p.origin_x as usize / cs + p.origin_y as usize / cs * gw;
                (cell, resolve(&self.parents, e))
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const WIDTH: usize = 120;
    pub(crate) const HEIGHT: usize = 90;
    pub(crate) const SHIFT: usize = 4;

    /// Two windows onto one noisy texture, the second `SHIFT` pixels further along both
    /// axes, so what the first shows at `(x, y)` sits at `(x - SHIFT, y - SHIFT)` in the
    /// second.
    ///
    /// The second window gets a little noise of its own, as two real photos would have,
    /// so that even the true mapping does not score a perfect zero.
    pub(crate) fn shifted_pair() -> (Photo, Photo) {
        let (bw, bh) = (WIDTH + SHIFT, HEIGHT + SHIFT);
        let mut rng = Rng::seed_from_u64(0x7E57_0FF5_9121);
        let mut base = Vec::with_capacity(bw * bh * 4);
        for y in 0..bh {
            for x in 0..bw {
                let noise = (rng.next_u64() % 70) as f32 - 35.0;
                let wave = 127.0 + 100.0 * (x as f32 / 9.0).sin() * (y as f32 / 11.0).cos() + noise;
                let v = wave.clamp(0.0, 255.0) as u8;
                base.extend_from_slice(&[v, (v / 2).wrapping_add(40), 255 - v, 255]);
            }
        }
        let window = |ox: usize, oy: usize| {
            let mut img_data = Vec::with_capacity(WIDTH * HEIGHT * 4);
            for y in 0..HEIGHT {
                let row = (y + oy) * bw + ox;
                img_data.extend_from_slice(&base[row * 4..(row + WIDTH) * 4]);
            }
            Photo {
                img_data,
                width: WIDTH,
                height: HEIGHT,
            }
        };
        let (first, mut second) = (window(0, 0), window(SHIFT, SHIFT));
        for pixel in second.img_data.chunks_exact_mut(4) {
            for channel in &mut pixel[..3] {
                let jitter = (rng.next_u64() % 7) as i32 - 3;
                *channel = (*channel as i32 + jitter).clamp(0, 255) as u8;
            }
        }
        (first, second)
    }

    fn solver(seed: u64) -> CorrespondenceMappingAlgorithm {
        let (a, b) = shifted_pair();
        CorrespondenceMappingAlgorithm::new(WIDTH, &a, &b, 5, 5, seed)
    }

    /// A solver seeded on a coarse lattice with the true shift and, next to each, a
    /// wrong guess: something to spread, something to compete with it, and something
    /// to lose.
    fn seeded_solver(seed: u64) -> CorrespondenceMappingAlgorithm {
        let mut solver = solver(seed);
        let shift = SHIFT as f32;
        for y in (10..HEIGHT - 10).step_by(15) {
            for x in (10..WIDTH - 10).step_by(15) {
                let (x, y) = (x as f32, y as f32);
                solver.add_init_point(x, y, x - shift, y - shift, 0.0);
                solver.add_init_point(x, y, x + 7.0, y - 9.0, 0.3);
            }
        }
        solver
    }

    /// Every cell's transform and score, for comparing two solvers exactly.
    fn grid_state(solver: &CorrespondenceMappingAlgorithm) -> Vec<(Option<AffineTransform>, u32)> {
        let grid = &solver.ac_grid;
        (0..grid.get_grid_height())
            .flat_map(|y| (0..grid.get_grid_width()).map(move |x| (x, y)))
            .map(|(x, y)| {
                let square = grid.get_grid_square(x, y);
                (square.get_affine_transform(), square.get_score().to_bits())
            })
            .collect()
    }

    /// A patch's colours come from the same disc and the same arithmetic the solver
    /// scored the cell with, so its score is the cell's, to the bit; and every mapped
    /// cell of a solve inside the photos has one.
    #[test]
    fn patch_colours_score_as_the_solver_did() {
        let mut solver = seeded_solver(5);
        solver.run_until_done();
        let colours = solver.patch_colours();
        let grid = &solver.ac_grid;
        assert_eq!(
            colours.grid_dimensions(),
            (grid.get_grid_width(), grid.get_grid_height())
        );
        let mut checked = 0;
        for y in 0..grid.get_grid_height() {
            for x in 0..grid.get_grid_width() {
                let cell = grid.get_grid_square(x, y);
                let Some(patch) = colours.get(x, y) else {
                    assert!(
                        cell.get_affine_transform().is_none(),
                        "mapped cell ({x}, {y}) has no patch"
                    );
                    continue;
                };
                assert_eq!(
                    patch.score.to_bits(),
                    cell.get_score().to_bits(),
                    "cell ({x}, {y})"
                );
                assert!(patch.samples > 0);
                checked += 1;
            }
        }
        assert!(checked > 100, "only {checked} patches");
    }

    /// Dropping a candidate a cell has already evaluated is justified by an argument, not
    /// by a measurement: it would have been rejected. So switching the drop off has to
    /// leave every cell with exactly the same transform and score, and only cost more.
    #[test]
    fn dropping_seen_candidates_changes_the_work_and_nothing_else() {
        let mut dropping = seeded_solver(11);
        let mut scoring_everything = seeded_solver(11);
        scoring_everything.skip_seen = false;

        dropping.run_until_done();
        scoring_everything.run_until_done();

        assert!(
            grid_state(&dropping) == grid_state(&scoring_everything),
            "dropping seen candidates changed the grid"
        );
        assert!(
            dropping.total_comparisons() < scoring_everything.total_comparisons(),
            "nothing was dropped: {} comparisons either way",
            dropping.total_comparisons()
        );
        let coverage = dropping.get_photo_mapping().calculate_used_area();
        assert!(
            coverage > 0.9,
            "the solve only filled {coverage:.2} of the grid"
        );
    }

    /// Three candidates for one cell, popped worst first, so the cell is improved more
    /// than once within the pass. Each improvement used to queue four children of its
    /// own; now the cell reproduces once, from the transform it ends the pass with.
    #[test]
    fn a_cell_reproduces_once_per_pass_from_what_it_ends_up_holding() {
        let mut solver = solver(3);
        let (at, landing) = (40.0, 40.0 - SHIFT as f32);
        // The queue is popped from the back, so the true shift goes in first.
        for (dx, dy) in [(0.0, 0.0), (3.0, 0.0), (5.0, -6.0)] {
            solver.add_init_point(at, at, landing + dx, landing + dy, 0.0);
        }

        let done = solver.run_queue();

        assert!(!done, "an improved cell has neighbours to tell");
        assert_eq!(solver.total_comparisons(), 3 * 5, "all three were scored");
        let best = solver
            .ac_grid
            .get_grid_square(8, 8)
            .get_affine_transform()
            .expect("the cell was filled");
        assert_eq!(
            (best.translate_x, best.translate_y),
            (landing, landing),
            "the true shift, scored last, should have displaced the other two"
        );
        assert_eq!(
            solver.queue.len(),
            4,
            "one cell changed, so exactly its four neighbours are queued"
        );
        for child in solver.queue.iter().map(|&e| resolve(&solver.parents, e)) {
            assert_eq!(
                child,
                best.extrapolate_mapping(child.origin_x, child.origin_y),
                "a child that does not descend from the cell's final transform"
            );
        }
    }

    #[test]
    fn only_a_clear_improvement_is_passed_on() {
        assert!(
            reproduces(f32::MAX, 5000.0),
            "whatever fills an empty cell is news to its neighbours"
        );
        assert!(reproduces(100.0, 94.0));
        assert!(!reproduces(100.0, 96.0));
        assert!(!reproduces(100.0, 100.0));
    }

    /// The cause of the straight unmapped bands. A transform that points a cell at the very
    /// edge of the other photo with a compressed matrix keeps a single sample of its disc.
    /// The variance of one sample is zero, the best score there is, so it used to beat the
    /// genuine transform of any cell it was offered to — and since moving along the edge
    /// changes nothing about it, it took the cell above and below as well, and so on down
    /// the whole column. The round-trip check then deleted that column.
    ///
    /// The numbers are the ones found in a real run: every cell of one column of an
    /// 800 px map held `a11 = 0.328, a21 = 0.569`, a target 0.2 px short of the right
    /// edge, a score of exactly 0.0, and 1 sample of 81.
    #[test]
    fn a_transform_that_barely_touches_the_other_photo_cannot_take_over_a_column() {
        let mut solver = seeded_solver(21);
        solver.run_until_done();
        let before = grid_state(&solver);
        let coverage = solver.get_photo_mapping().calculate_used_area();
        assert!(
            coverage > 0.9,
            "the solve only filled {coverage:.2} of the grid"
        );

        let (grid_x, grid_y) = (12usize, 9usize);
        let genuine = solver.ac_grid.get_grid_square(grid_x, grid_y).get_score();
        assert!(
            genuine > 0.0,
            "the true mapping should not score a perfect zero"
        );
        solver.push_seed(AffineTransform {
            origin_x: (grid_x * 5) as u16,
            origin_y: (grid_y * 5) as u16,
            translate_x: WIDTH as f32 - 0.15,
            translate_y: (grid_y * 5) as f32,
            a11: 0.328,
            a12: 0.0,
            a21: 0.569,
            a22: 1.0,
        });
        solver.run_until_done();

        let after = grid_state(&solver);
        let overwritten = before.iter().zip(&after).filter(|(b, a)| b != a).count();
        assert_eq!(
            overwritten, 0,
            "a transform comparing almost nothing overwrote {overwritten} cells"
        );
    }

    /// Which of the two orderings runs depends on the queue length only for speed, so
    /// they must agree on the order and leave the shuffle stream in the same place.
    #[test]
    fn sorting_and_counting_order_the_queue_the_same() {
        let mut source = Rng::seed_from_u64(0x5047_7155);
        for (round, len) in [2usize, 3, 7, 40, 129, 600].into_iter().enumerate() {
            let queue: Vec<AffineTransform> = (0..len)
                .map(|i| AffineTransform {
                    // Origins past the photo exercise the clamp into the last tile.
                    origin_x: (source.next_u64() % (WIDTH as u64 + 15)) as u16,
                    origin_y: (source.next_u64() % (HEIGHT as u64 + 15)) as u16,
                    translate_x: i as f32,
                    translate_y: round as f32,
                    a11: 1.0,
                    a12: 0.0,
                    a21: 0.0,
                    a22: 1.0,
                })
                .collect();
            let (mut counting, mut sorting) = (solver(round as u64), solver(round as u64));
            for &cm in &queue {
                counting.push_seed(cm);
                sorting.push_seed(cm);
            }

            counting.order_by_counting();
            sorting.order_by_sorting();

            assert!(
                counting.queue == sorting.queue,
                "the orders differ for {len} entries"
            );
            assert_eq!(
                counting.rng.next_u64(),
                sorting.rng.next_u64(),
                "the shuffles drew differently for {len} entries"
            );
        }
    }

    /// Bands are an argument, not a measurement: within a pass a candidate touches only
    /// its own cell. So splitting every pass into bands has to leave every cell, the
    /// count of comparisons and the shuffle stream exactly as one serial band does.
    #[test]
    fn bands_give_the_serial_result() {
        let mut banded = seeded_solver(13);
        banded.min_banded_queue = 2;
        let mut serial = seeded_solver(13);
        serial.min_banded_queue = usize::MAX;
        banded.run_until_done();
        serial.run_until_done();
        assert!(grid_state(&banded) == grid_state(&serial));
        assert_eq!(banded.total_comparisons(), serial.total_comparisons());
        assert_eq!(banded.rng.next_u64(), serial.rng.next_u64());
    }

    /// The same candidate offered to a cell twice is scored once.
    #[test]
    fn a_repeated_candidate_is_not_scored_again() {
        let mut solver = solver(5);
        let (at, landing) = (40.0, 40.0 - SHIFT as f32);
        for _ in 0..3 {
            solver.add_init_point(at, at, landing + 3.0, landing, 0.0);
        }
        solver.run_queue();
        assert_eq!(solver.total_comparisons(), 5);
    }
}
