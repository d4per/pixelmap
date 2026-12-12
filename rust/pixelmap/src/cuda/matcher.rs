//! The feature matcher on the device: `CircularFeatureDescriptorMatcher::match_photos`
//! with the descriptors and the tree search in the kernels of `kernels/matcher.cuh`.
//!
//! Everything stays on the device: photo 1's descriptors are deduplicated and built into a
//! tree there, in `KdTree::build`'s layout, and only the matches come back. The tree is
//! not the CPU's own, but the search is exact, so its answers are.

use super::scoring::DevicePhoto;
use super::steps::DeviceSeeds;
use super::{driver_error, Gpu};
use crate::affine_transform::AffineTransform;
use crate::circular_feature_descriptor_matcher::CircularFeatureDescriptorMatcher;
#[cfg(test)]
use crate::circular_feature_descriptor_matcher::FeatureMatch;
use crate::circular_feature_grid::row_half_widths;
use crate::kdtree::Point;
use crate::photo::Photo;
use crate::Error;
use cudarc::driver::{
    CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use std::sync::Arc;

/// `MAX_DESC_RADIUS` of `matcher.cuh`: the largest disc its tiles have room for.
const MAX_DESC_RADIUS: usize = 12;

/// `CircularFeatureDescriptorMatcher::match_photos` on `gpu`: the same matches, in the same
/// order. Their `angle_delta` may differ in the last bits, the device's `atan2` not being
/// the host's. The run itself never brings the matches over ([`match_seeds`]); this is the
/// tests' view of them.
#[cfg(test)]
pub(crate) fn match_photos(
    gpu: &Gpu,
    photo1: &Arc<Photo>,
    photo2: &Arc<Photo>,
    circle_radius: usize,
    stride: usize,
) -> Result<Vec<FeatureMatch>, Error> {
    assert!(
        circle_radius <= MAX_DESC_RADIUS,
        "descriptor radius {circle_radius} is past the kernel's {MAX_DESC_RADIUS}"
    );
    let stride = CircularFeatureDescriptorMatcher::effective_stride(stride);
    on_a_lane(gpu, |stream| {
        let photo2 = || photo2.clone();
        let Some(found) = find(gpu, stream, photo1, photo2, circle_radius, stride)? else {
            return Ok(Vec::new());
        };
        let ids = stream.clone_dtoh(&found.ids)?;
        let deltas = stream.clone_dtoh(&found.deltas)?;
        let (w1, w2) = (photo1.width, found.w2);
        Ok((0..found.count)
            .map(|q| {
                let (id, at) = (ids[q] as usize, q * stride);
                FeatureMatch {
                    x1: (id % w1) as u16,
                    y1: (id / w1) as u16,
                    x2: (at % w2) as u16,
                    y2: (at / w2) as u16,
                    angle_delta: deltas[q],
                }
            })
            .collect())
    })
}

/// The seeds of the init solves, forward from `photo1` to `photo2` and backward, on grids
/// of `cell_size`: what `PixelMapProcessor::init` makes of [`match_photos`]' matches,
/// made on the device from the matches there, which never come over. `None` when there
/// are no matches. The seeds are ready to read from any stream.
///
/// `photo2` is asked for only once photo 1's half of the work is queued, so a photo 2
/// still being made can be finished while the device works.
///
/// The seeds' rotations may differ from the host's by an ulp; see `seed_from_match`.
pub(crate) fn match_seeds(
    gpu: &Gpu,
    photo1: &Arc<Photo>,
    photo2: impl FnOnce() -> Arc<Photo>,
    circle_radius: usize,
    stride: usize,
    cell_size: usize,
) -> Result<Option<(DeviceSeeds, DeviceSeeds)>, Error> {
    assert!(
        circle_radius <= MAX_DESC_RADIUS,
        "descriptor radius {circle_radius} is past the kernel's {MAX_DESC_RADIUS}"
    );
    let stride = CircularFeatureDescriptorMatcher::effective_stride(stride);
    on_a_lane(gpu, |stream| {
        let Some(found) = find(gpu, stream, photo1, photo2, circle_radius, stride)? else {
            return Ok(None);
        };
        let n = found.count;
        // SAFETY: `match_seeds` writes a seed into each for every query.
        let (mut forward, mut backward) = unsafe {
            (
                stream.alloc::<AffineTransform>(n)?,
                stream.alloc::<AffineTransform>(n)?,
            )
        };
        let (n32, stride32, cell) = (n as u32, stride as u32, cell_size as u32);
        let (w1, w2) = (photo1.width as u32, found.w2 as u32);
        let mut launch = stream.launch_builder(&gpu.kernels().match_seeds);
        launch
            .arg(&found.ids)
            .arg(&found.deltas)
            .arg(&n32)
            .arg(&stride32)
            .arg(&w1)
            .arg(&w2)
            .arg(&cell)
            .arg(&mut forward)
            .arg(&mut backward);
        // SAFETY: matches `match_seeds`: an id and an angle per query, ids below photo 1's
        // pixel count, queries at pixels below photo 2's, and room for a seed per query in
        // both.
        unsafe { launch.launch(flat_config(gpu, n)) }?;
        let seeds = |seeds| DeviceSeeds { seeds, len: n };
        Ok(Some((seeds(forward), seeds(backward))))
    })
}

/// Runs `work` on a lane's stream, and waits for the stream before returning, so that
/// whatever `work` leaves on the device is ready to read from any stream; then gives the
/// lane back.
fn on_a_lane<T>(
    gpu: &Gpu,
    work: impl FnOnce(&Arc<CudaStream>) -> Result<T, DriverError>,
) -> Result<T, Error> {
    let lane = gpu.lane().map_err(driver_error)?;
    let result = work(&lane.stream).and_then(|t| lane.stream.synchronize().map(|()| t));
    // Everything the kernels read was allocated on the lane's stream; it is reused only
    // once that stream has finished.
    if lane.stream.synchronize().is_ok() {
        gpu.give_back(lane);
    }
    result.map_err(driver_error)
}

/// What `match_queries` leaves on the device: for each of `count` queries, the id of
/// photo 1's descriptor nearest to it, and the angle between the two; and the width of
/// photo 2, whose pixels the queries are.
struct Found {
    ids: CudaSlice<u32>,
    deltas: CudaSlice<f32>,
    count: usize,
    w2: usize,
}

/// The descriptors of one photo on the device: `points[i]` (the key, and id `i`) and
/// `angles[i]` for pixel `i`.
struct Described {
    points: CudaSlice<Point>,
    angles: CudaSlice<f32>,
}

// SAFETY: `Point` is `#[repr(C)]` plain old data, six `i16` and a `u32` in 16 bytes, the
// layout of `struct KeyPoint` in `matcher.cuh`; every bit pattern is a valid `Point`.
unsafe impl DeviceRepr for Point {}
unsafe impl ValidAsZeroBits for Point {}

/// The largest subtree the device's tree keeps as a leaf, and so the largest its search
/// scans rather than descends; see `warp_nearest`. At least `LEAF_SIZE` of kdtree.rs,
/// as the tests also search the CPU's tree with it, which also keeps the subtrees
/// `build_bottom` splits at once within its `MAX_LIVE`.
const GPU_LEAF: u32 = 192;

/// A warp per query, `QUERY_WARPS` of `matcher.cuh` to a block, the grid striding over
/// the queries.
fn query_config(gpu: &Gpu, count: u32) -> LaunchConfig {
    const QUERY_WARPS: u32 = 4;
    let blocks = count
        .div_ceil(QUERY_WARPS)
        .clamp(1, 64 * gpu.multiprocessors());
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (32 * QUERY_WARPS, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn describe(
    gpu: &Gpu,
    stream: &Arc<CudaStream>,
    photo: &DevicePhoto,
    radius: usize,
    half: &CudaSlice<i32>,
) -> Result<Described, DriverError> {
    let (w, h, r) = (photo.width(), photo.height(), radius as i32);
    let n = (w * h) as usize;
    // SAFETY: device memory that `describe` writes in full, a point and an angle per
    // pixel, before anything reads it.
    let (mut points, mut angles) = unsafe { (stream.alloc::<Point>(n)?, stream.alloc::<f32>(n)?) };
    let pixels = photo.ptr(stream);
    let cfg = LaunchConfig {
        grid_dim: ((w as u32).div_ceil(32), (h as u32).div_ceil(8), 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = stream.launch_builder(&gpu.kernels().describe);
    launch
        .arg(&pixels)
        .arg(&w)
        .arg(&h)
        .arg(&r)
        .arg(half)
        .arg(&mut points)
        .arg(&mut angles);
    // SAFETY: the arguments match `describe` one for one: a `w` x `h` RGBA photo, a table
    // of `2r + 1` half-widths with `r` at most `MAX_DESC_RADIUS` (asserted by the caller),
    // and room for a point and an angle per pixel. The grid covers every pixel. The caller
    // keeps the photo alive until the stream has finished.
    unsafe { launch.launch(cfg) }?;
    Ok(Described { points, angles })
}

/// A grid striding over `n` items, a thread each.
pub(super) fn flat_config(gpu: &Gpu, n: usize) -> LaunchConfig {
    let blocks = (n as u32)
        .div_ceil(256)
        .clamp(1, 16 * gpu.multiprocessors());
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `SCAN_BLOCK` of `matcher.cuh`: the values one block of `scan_block` sums.
const SCAN_BLOCK: usize = 1024;

/// The exclusive prefix sum of `values`.
pub(super) fn exclusive_scan(
    gpu: &Gpu,
    stream: &Arc<CudaStream>,
    values: &CudaSlice<u32>,
) -> Result<CudaSlice<u32>, DriverError> {
    let n = values.len();
    let blocks = n.div_ceil(SCAN_BLOCK);
    // SAFETY: `scan_block` writes every value of both before they are read.
    let (mut out, mut sums) = unsafe { (stream.alloc::<u32>(n)?, stream.alloc::<u32>(blocks)?) };
    let n32 = n as u32;
    let mut launch = stream.launch_builder(&gpu.kernels().scan_block);
    launch.arg(values).arg(&n32).arg(&mut out).arg(&mut sums);
    let cfg = LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: matches `scan_block`: `n` values in and out, and a total per block of
    // `SCAN_BLOCK` values, of which the grid has one per block.
    unsafe { launch.launch(cfg) }?;
    if blocks > 1 {
        let offsets = exclusive_scan(gpu, stream, &sums)?;
        let mut launch = stream.launch_builder(&gpu.kernels().scan_add);
        launch.arg(&mut out).arg(&n32).arg(&offsets);
        // SAFETY: matches `scan_add`, a thread per value, with an offset per block.
        unsafe { launch.launch(LaunchConfig::for_num_elems(n32)) }?;
    }
    Ok(out)
}

/// The points whose key no lower id shares, in id order: the set `KdTree::build` keeps,
/// and how many there are. `points[i].id` must be `i`.
fn distinct_points(
    gpu: &Gpu,
    stream: &Arc<CudaStream>,
    points: &CudaSlice<Point>,
) -> Result<(CudaSlice<Point>, usize), DriverError> {
    let n = points.len();
    let n32 = n as u32;
    let slots = (2 * n).next_power_of_two();
    let mask = (slots - 1) as u32;
    let k = gpu.kernels();
    let mut table = stream.alloc_zeros::<u32>(slots)?;
    let mut launch = stream.launch_builder(&k.dedup_insert);
    launch.arg(points).arg(&n32).arg(&mut table).arg(&mask);
    // SAFETY: matches `dedup_insert`: `n` points with ids `0..n`, and an empty table of
    // `mask + 1` slots, more than `n`, so every probe ends.
    unsafe { launch.launch(flat_config(gpu, n)) }?;

    // SAFETY: `dedup_flag` writes a flag for every point.
    let mut keep = unsafe { stream.alloc::<u32>(n)? };
    let mut launch = stream.launch_builder(&k.dedup_flag);
    launch
        .arg(points)
        .arg(&n32)
        .arg(&table)
        .arg(&mask)
        .arg(&mut keep);
    // SAFETY: matches `dedup_flag`; every point's key is in the table.
    unsafe { launch.launch(flat_config(gpu, n)) }?;

    let at = exclusive_scan(gpu, stream, &keep)?;
    let last_at = stream.clone_dtoh(&at.slice(n - 1..n))?[0];
    let last_keep = stream.clone_dtoh(&keep.slice(n - 1..n))?[0];
    let count = (last_at + last_keep) as usize;
    // SAFETY: `dedup_scatter` writes each of the `count` kept points once.
    let mut out = unsafe { stream.alloc::<Point>(count)? };
    let mut launch = stream.launch_builder(&k.dedup_scatter);
    launch
        .arg(points)
        .arg(&n32)
        .arg(&keep)
        .arg(&at)
        .arg(&mut out);
    // SAFETY: matches `dedup_scatter`: `at` numbers the kept points `0..count`.
    unsafe { launch.launch(flat_config(gpu, n)) }?;
    Ok((out, count))
}

/// `CHUNK`, `BOTTOM` and `BINS` of `matcher.cuh`: the most points of a chunk of a top
/// level, the largest subtree `build_bottom` builds, and a subtree's histogram's size.
const CHUNK: usize = 2048;
const BOTTOM: usize = 1024;
const BINS: usize = 512;

/// `Segment` and `Chunk` of `matcher.cuh`, four words each.
type Words4 = [u32; 4];

/// How `build_tree` builds a tree of `n` points with leaves of up to `leaf`: the
/// subtrees of every top level and their chunks, and the subtrees `build_bottom` takes.
/// The subtrees are those of `KdTree::build`'s layout, which depends on `n` alone.
#[derive(Default)]
struct BuildPlan {
    levels: Vec<(Vec<Words4>, Vec<Words4>)>,
    bottom: Vec<Words4>,
}

impl BuildPlan {
    fn new(n: usize, leaf: usize) -> Self {
        let mut plan = BuildPlan::default();
        plan.visit(0, n, 0, leaf);
        plan
    }

    fn visit(&mut self, lo: usize, len: usize, depth: usize, leaf: usize) {
        if len <= leaf {
            return;
        }
        if len <= BOTTOM {
            self.bottom.push([lo as u32, len as u32, 0, 0]);
            return;
        }
        if self.levels.len() == depth {
            self.levels.push(Default::default());
        }
        let (segments, chunks) = &mut self.levels[depth];
        let first = chunks.len();
        for start in (lo..lo + len).step_by(CHUNK) {
            let end = (start + CHUNK).min(lo + len);
            chunks.push([segments.len() as u32, start as u32, end as u32, 0]);
        }
        segments.push([
            lo as u32,
            len as u32,
            first as u32,
            (chunks.len() - first) as u32,
        ]);
        let half = len / 2;
        self.visit(lo, half, depth + 1, leaf);
        self.visit(lo + half + 1, len - half - 1, depth + 1, leaf);
    }
}

/// `blocks` blocks of `threads` threads.
fn blocks(blocks: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Arranges `points` into the layout of a kd-tree with leaves of up to `GPU_LEAF`
/// points, as `KdTree::build` would, and returns its axes; see `matcher.cuh`.
fn build_tree(
    gpu: &Gpu,
    stream: &Arc<CudaStream>,
    points: &mut CudaSlice<Point>,
) -> Result<CudaSlice<u8>, DriverError> {
    let n = points.len();
    let plan = BuildPlan::new(n, GPU_LEAF as usize);
    let k = gpu.kernels();
    let mut axes = stream.alloc_zeros::<u8>(n.max(1))?;
    if !plan.levels.is_empty() {
        let most_segments = plan.levels.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
        let most_chunks = plan.levels.iter().map(|(_, c)| c.len()).max().unwrap_or(0);
        // SAFETY: each is written before it is read: `scratch` by `build_scatter` before
        // `build_copy`, `select` and `hist` by `build_axis` before the rest of a level,
        // `counts` by `build_count` before `build_scatter`.
        let (mut scratch, mut select, mut hist, mut counts) = unsafe {
            (
                stream.alloc::<Point>(n)?,
                stream.alloc::<u32>(6 * most_segments)?,
                stream.alloc::<u32>(BINS * most_segments)?,
                stream.alloc::<u32>(2 * most_chunks)?,
            )
        };
        let mut words: Vec<u32> = Vec::new();
        let mut spans = Vec::new();
        for (segments, chunks) in &plan.levels {
            let a = words.len();
            words.extend(segments.iter().flatten());
            let b = words.len();
            words.extend(chunks.iter().flatten());
            spans.push((a, b, words.len()));
        }
        let table = stream.clone_htod(&words)?;
        for &(a, b, c) in &spans {
            let (segments, chunks) = (table.slice(a..b), table.slice(b..c));
            let (n_segments, n_chunks) = ((b - a) / 4, (c - b) / 4);

            let mut launch = stream.launch_builder(&k.build_axis);
            launch
                .arg(&*points)
                .arg(&segments)
                .arg(&mut select)
                .arg(&mut hist)
                .arg(&mut axes);
            // SAFETY: matches `build_axis`, a block per subtree of the level, with room for
            // each one's `Select` and histogram; every subtree lies within the points.
            unsafe { launch.launch(blocks(n_segments, 256)) }?;
            for round in 0u32..2 {
                let mut launch = stream.launch_builder(&k.build_histogram);
                launch
                    .arg(&*points)
                    .arg(&chunks)
                    .arg(&select)
                    .arg(&mut hist)
                    .arg(&round);
                // SAFETY: matches `build_histogram`, a block per chunk.
                unsafe { launch.launch(blocks(n_chunks, 256)) }?;
                let mut launch = stream.launch_builder(&k.build_select);
                launch.arg(&mut select).arg(&mut hist).arg(&round);
                // SAFETY: matches `build_select`, a warp per subtree.
                unsafe { launch.launch(blocks(n_segments, 32)) }?;
            }
            let mut launch = stream.launch_builder(&k.build_count);
            launch
                .arg(&*points)
                .arg(&chunks)
                .arg(&select)
                .arg(&mut counts);
            // SAFETY: matches `build_count`, a block per chunk, two counts each.
            unsafe { launch.launch(blocks(n_chunks, 256)) }?;
            let mut launch = stream.launch_builder(&k.build_scatter);
            launch
                .arg(&*points)
                .arg(&mut scratch)
                .arg(&segments)
                .arg(&chunks)
                .arg(&select)
                .arg(&counts);
            // SAFETY: matches `build_scatter`, a block per chunk; each subtree's points go
            // to its own positions of `scratch`, which has as many as `points`.
            unsafe { launch.launch(blocks(n_chunks, 256)) }?;
            let mut launch = stream.launch_builder(&k.build_copy);
            launch.arg(&mut *points).arg(&scratch).arg(&chunks);
            // SAFETY: matches `build_copy`, a block per chunk.
            unsafe { launch.launch(blocks(n_chunks, 256)) }?;
        }
    }
    if !plan.bottom.is_empty() {
        let bottom: Vec<u32> = plan.bottom.iter().flatten().copied().collect();
        let bottom = stream.clone_htod(&bottom)?;
        let mut launch = stream.launch_builder(&k.build_bottom);
        launch
            .arg(&mut *points)
            .arg(&mut axes)
            .arg(&bottom)
            .arg(&GPU_LEAF);
        // SAFETY: matches `build_bottom`, a block per subtree, each of more than
        // `GPU_LEAF` and at most `BOTTOM` points, within the points.
        unsafe { launch.launch(blocks(plan.bottom.len(), 256)) }?;
    }
    Ok(axes)
}

/// For every `stride`-th pixel of photo 2, the nearest descriptor of photo 1, as
/// `match_photos` finds it, left on the device; `None` if either photo is empty or photo
/// 1 has no descriptors. `photo2` is called once photo 1's tree is building.
fn find(
    gpu: &Gpu,
    stream: &Arc<CudaStream>,
    photo1: &Arc<Photo>,
    photo2: impl FnOnce() -> Arc<Photo>,
    radius: usize,
    stride: usize,
) -> Result<Option<Found>, DriverError> {
    if photo1.width * photo1.height == 0 {
        return Ok(None);
    }
    let half: Vec<i32> = row_half_widths(radius).iter().map(|&h| h as i32).collect();
    let half = stream.clone_htod(&half)?;

    // Photo 1's descriptors make the tree, its distinct keys, built in place.
    //
    // This returns with the kernels still queued. The buffers made here are freed in
    // stream order, after them; the device photos are the cache's, kept while the host
    // photos the caller lends live.
    let device1 = gpu.device_photo(stream, photo1)?;
    let one = describe(gpu, stream, &device1, radius, &half)?;
    let (mut tree_points, tree_n) = distinct_points(gpu, stream, &one.points)?;
    if tree_n == 0 {
        return Ok(None);
    }
    let tree_axes = build_tree(gpu, stream, &mut tree_points)?;
    let tree_n = tree_n as u32;

    let photo2 = photo2();
    let w2 = photo2.width;
    if w2 * photo2.height == 0 {
        return Ok(None);
    }
    let device2 = gpu.device_photo(stream, &photo2)?;
    let two = describe(gpu, stream, &device2, radius, &half)?;
    let count = (w2 * photo2.height).div_ceil(stride);
    let (count32, stride32) = (count as u32, stride as u32);
    // SAFETY: written in full by `match_queries` before they are read.
    let (mut ids, mut deltas) = unsafe {
        (
            stream.alloc::<u32>(count.max(1))?,
            stream.alloc::<f32>(count.max(1))?,
        )
    };
    let cfg = query_config(gpu, count32);
    let mut launch = stream.launch_builder(&gpu.kernels().match_queries);
    launch
        .arg(&tree_points)
        .arg(&tree_axes)
        .arg(&tree_n)
        .arg(&GPU_LEAF)
        .arg(&two.points)
        .arg(&two.angles)
        .arg(&one.angles)
        .arg(&count32)
        .arg(&stride32)
        .arg(&mut ids)
        .arg(&mut deltas);
    // SAFETY: the arguments match `match_queries` one for one: a tree of `tree_n` points
    // with an axis each, photo 2's descriptors for every pixel (the queries are pixels
    // `0, stride, ..`, all below `w2 * h2`), photo 1's angles for every id the tree
    // holds, and room for `count` results.
    unsafe { launch.launch(cfg) }?;
    Ok(Some(Found {
        ids,
        deltas,
        count,
        w2,
    }))
}

// `Point` is `KeyPoint` of `matcher.cuh`, which the kernels load 16 bytes at a time.
const _: () = assert!(std::mem::size_of::<Point>() == 16);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circular_feature_descriptor::CircularFeatureDescriptor;
    use crate::circular_feature_grid::DescriptorRows;
    use crate::correspondence_scoring::tests::{noise_photo, Rng};
    use crate::kdtree::KdTree;

    fn gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                eprintln!("skipped, no usable CUDA device: {e}");
                None
            }
        }
    }

    /// A photo with smooth structure and flat patches as well as noise: flat regions are
    /// where keys collide and the tree's tie-break has to hold.
    fn structured_photo(width: usize, height: usize, seed: u64) -> Photo {
        let mut rng = Rng(seed);
        let mut img_data = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let flat = x < width / 4 && y < height / 3;
                let wave = 127.0 + 90.0 * (x as f32 / 7.0).sin() * (y as f32 / 5.0).cos();
                let n = rng.next_u32();
                let v = |shift: u32| -> u8 {
                    if flat {
                        80
                    } else {
                        (wave + ((n >> shift) % 40) as f32 - 20.0).clamp(0.0, 255.0) as u8
                    }
                };
                img_data.extend_from_slice(&[v(0), v(8), v(16), 255]);
            }
        }
        Photo {
            img_data,
            width,
            height,
        }
    }

    /// The device's descriptors are the CPU's: keys to the bit, angles to within the
    /// difference of two `atan2` implementations. Sizes include photos barely bigger than
    /// the disc, where every centre wraps.
    #[test]
    fn device_descriptors_match_the_cpu() {
        let Some(gpu) = gpu() else { return };
        let lane = gpu.lane().unwrap();
        let stream = &lane.stream;
        for (w, h, radius) in [
            (97, 61, 10),
            (21, 23, 10),
            (25, 21, 10),
            (40, 30, 4),
            (64, 48, 12),
        ] {
            for photo in [
                Arc::unwrap_or_clone(noise_photo(w, h, (w * h) as u64)),
                structured_photo(w, h, 7),
            ] {
                let half: Vec<i32> = row_half_widths(radius).iter().map(|&h| h as i32).collect();
                let half = stream.clone_htod(&half).unwrap();
                let device = DevicePhoto::upload(stream, &photo).unwrap();
                let d = describe(&gpu, stream, &device, radius, &half).unwrap();
                let points = stream.clone_dtoh(&d.points).unwrap();
                let angles = stream.clone_dtoh(&d.angles).unwrap();

                let rows = DescriptorRows::new(&photo, radius);
                let mut row = vec![CircularFeatureDescriptor::default(); w];
                for y in 0..h {
                    rows.fill_row(y, &mut row);
                    for (x, cpu) in row.iter().enumerate() {
                        let i = y * w + x;
                        assert_eq!(points[i].id, i as u32);
                        assert_eq!(
                            points[i].v, cpu.feature_vector,
                            "{w}x{h} r{radius} at ({x}, {y})"
                        );
                        let da = (angles[i] - cpu.total_angle).abs();
                        assert!(
                            da <= 1e-5,
                            "{w}x{h} r{radius} at ({x}, {y}): angle {} vs {}",
                            angles[i],
                            cpu.total_angle
                        );
                    }
                }
            }
        }
        gpu.give_back(lane);
    }

    /// The whole matcher: the same matches as the CPU's, in the same order, on photos with
    /// many tied keys, at several strides.
    #[test]
    fn device_matches_are_the_cpus() {
        let Some(gpu) = gpu() else { return };
        for (seed, stride) in [(1, 1), (2, 4), (3, 7)] {
            let photo1 = Arc::new(structured_photo(160, 120, seed));
            let photo2 = Arc::new(structured_photo(150, 110, seed + 100));
            let cpu = CircularFeatureDescriptorMatcher::match_photos(&photo1, &photo2, 10, stride);
            let dev = match_photos(&gpu, &photo1, &photo2, 10, stride).unwrap();
            assert_eq!(cpu.len(), dev.len(), "stride {stride}");
            for (c, d) in cpu.iter().zip(&dev) {
                assert_eq!(
                    (c.x1, c.y1, c.x2, c.y2),
                    (d.x1, d.y1, d.x2, d.y2),
                    "stride {stride}"
                );
                assert!((c.angle_delta - d.angle_delta).abs() <= 2e-5);
            }
        }
    }

    /// The init seeds made on the device are the host's, `seeds::from_match` of the very
    /// same matches in both directions, except that a rotation may be an ulp apart where
    /// the host's `sin` or `cos` is not correctly rounded; and where the rotation agrees,
    /// so does everything else, to the bit.
    #[test]
    fn device_seeds_are_the_hosts() {
        let Some(gpu) = gpu() else { return };
        let (photo1, photo2) = (
            Arc::new(structured_photo(160, 120, 5)),
            Arc::new(structured_photo(150, 110, 105)),
        );
        let (stride, cell) = (3, 5);
        let matches = match_photos(&gpu, &photo1, &photo2, 10, stride).unwrap();
        let (forward, backward) = match_seeds(&gpu, &photo1, || photo2.clone(), 10, stride, cell)
            .unwrap()
            .expect("the photos match");
        let (forward, backward) = (forward.download().unwrap(), backward.download().unwrap());
        assert_eq!(
            (forward.len(), backward.len()),
            (matches.len(), matches.len())
        );
        let ulps = |a: f32, b: f32| (a.to_bits() as i32).wrapping_sub(b.to_bits() as i32).abs();
        let mut rotations_apart = 0;
        for (m, dev) in matches.iter().zip(forward.iter().zip(&backward)) {
            let (x1, y1, x2, y2) = (m.x1 as f32, m.y1 as f32, m.x2 as f32, m.y2 as f32);
            let vv = -m.angle_delta;
            let host = (
                crate::seeds::from_match(x1, y1, x2, y2, vv, cell),
                crate::seeds::from_match(x2, y2, x1, y1, -vv, cell),
            );
            for (h, d) in [(host.0, *dev.0), (host.1, *dev.1)] {
                assert_eq!((h.origin_x, h.origin_y), (d.origin_x, d.origin_y));
                let (hr, dr) = ([h.a11, h.a12, h.a21, h.a22], [d.a11, d.a12, d.a21, d.a22]);
                if hr.map(f32::to_bits) == dr.map(f32::to_bits) {
                    assert_eq!(h, d, "same rotation, different seed");
                } else {
                    rotations_apart += 1;
                    assert!(
                        hr.iter().zip(&dr).all(|(&a, &b)| ulps(a, b) <= 1),
                        "{h:?} {d:?}"
                    );
                    let off = (h.translate_x - d.translate_x).abs()
                        + (h.translate_y - d.translate_y).abs();
                    assert!(off < 1e-3, "{h:?} {d:?}");
                }
            }
        }
        assert!(
            rotations_apart * 20 < 2 * matches.len(),
            "{rotations_apart} rotations apart"
        );
    }

    /// A key from `-spread..=spread` per component, or with the even components
    /// correlated, the way real keys are; with a small spread, keys tie often.
    fn key(rng: &mut Rng, spread: i32, correlated: bool) -> [i16; 6] {
        let base = (rng.next_u32() % (2 * spread as u32 + 1)) as i32 - spread;
        let mut v = [0i16; 6];
        for (k, slot) in v.iter_mut().enumerate() {
            let own = (rng.next_u32() % (2 * spread as u32 + 1)) as i32 - spread;
            let x = if correlated && k % 2 == 0 {
                base + own / 10
            } else {
                own
            };
            *slot = x.clamp(-32768, 32767) as i16;
        }
        v
    }

    fn points(rng: &mut Rng, n: usize, spread: i32, correlated: bool) -> Vec<Point> {
        (0..n)
            .map(|i| Point {
                v: key(rng, spread, correlated),
                id: i as u32,
            })
            .collect()
    }

    /// `match_queries` of every one of `queries` in the tree `points`, `axes`, whose ids
    /// are below `ids`: the ids found.
    fn search(
        gpu: &Gpu,
        stream: &Arc<CudaStream>,
        points: &CudaSlice<Point>,
        axes: &CudaSlice<u8>,
        ids: usize,
        queries: &[Point],
    ) -> Vec<u32> {
        let tree_n = points.len() as u32;
        let d_queries = stream.clone_htod(queries).unwrap();
        // Photo 1's angles, read at every id found, and photo 2's, at every query.
        let zeros = stream.alloc_zeros::<f32>(ids.max(queries.len())).unwrap();
        let (count, one) = (queries.len() as u32, 1u32);
        let mut ids = stream.alloc_zeros::<u32>(queries.len()).unwrap();
        let mut deltas = stream.alloc_zeros::<f32>(queries.len()).unwrap();
        let mut launch = stream.launch_builder(&gpu.kernels().match_queries);
        launch
            .arg(points)
            .arg(axes)
            .arg(&tree_n)
            .arg(&GPU_LEAF)
            .arg(&d_queries)
            .arg(&zeros)
            .arg(&zeros)
            .arg(&count)
            .arg(&one)
            .arg(&mut ids)
            .arg(&mut deltas);
        // SAFETY: as in `run`; the zero angles cover every id and every query.
        unsafe {
            launch.launch(query_config(gpu, count)).unwrap();
        }
        stream.clone_dtoh(&ids).unwrap()
    }

    /// The search alone, on the CPU's own tree, against `KdTree::nearest`, on keys built
    /// to tie and to correlate the way real ones do, and on keys at the ends of `i16`.
    #[test]
    fn device_search_is_the_trees() {
        let Some(gpu) = gpu() else { return };
        let lane = gpu.lane().unwrap();
        let stream = &lane.stream;
        let mut rng = Rng(0xC0FFEE);
        for (n, spread, correlated) in [
            (1usize, 1000, false),
            (25, 1000, false),
            (5000, 3, false),
            (20000, 1000, true),
            (3000, 32767, false),
        ] {
            let points = points(&mut rng, n, spread, correlated);
            let queries: Vec<Point> = (0..2000)
                .map(|i| Point {
                    v: key(&mut rng, spread + spread / 5, correlated),
                    id: i,
                })
                .collect();
            let tree = KdTree::build(points);
            let (tp, ta) = tree.parts();
            let ids = search(
                &gpu,
                stream,
                &stream.clone_htod(tp).unwrap(),
                &stream.clone_htod(ta).unwrap(),
                n,
                &queries,
            );
            for (q, &id) in queries.iter().zip(&ids) {
                let expected = tree.nearest(&q.v).unwrap().id;
                assert_eq!(id, expected, "{n} points, spread {spread}, query {:?}", q.v);
            }
        }
        gpu.give_back(lane);
    }

    /// `project` of kdtree.rs.
    fn project(axis: u8, v: &[i16; 6]) -> i64 {
        let v = |k: usize| v[k] as i64;
        match axis {
            0 => v(0) + v(2) + v(4),
            1 => v(0) - v(2),
            2 => v(0) + v(2) - 2 * v(4),
            3 => v(1),
            4 => v(3),
            5 => v(5),
            _ => panic!("axis {axis}"),
        }
    }

    /// Every subtree of `points[lo..lo + len]` that is no leaf has its median, along its
    /// axis, in the middle, with no greater point before it and no smaller one after.
    fn assert_layout(points: &[Point], axes: &[u8], lo: usize, len: usize) {
        if len <= GPU_LEAF as usize {
            return;
        }
        let middle = lo + len / 2;
        let axis = axes[middle];
        let pivot = project(axis, &points[middle].v);
        for (i, p) in points[lo..lo + len].iter().enumerate() {
            let x = project(axis, &p.v);
            match (lo + i).cmp(&middle) {
                std::cmp::Ordering::Less => assert!(x <= pivot, "subtree {lo}+{len}, {i}"),
                std::cmp::Ordering::Greater => assert!(x >= pivot, "subtree {lo}+{len}, {i}"),
                std::cmp::Ordering::Equal => {}
            }
        }
        assert_layout(points, axes, lo, len / 2);
        assert_layout(points, axes, middle + 1, len - len / 2 - 1);
    }

    /// The device's own tree: the lowest id of every key, in id order, built into the
    /// layout of `KdTree::build`, and so searched, the CPU tree's answers. Sizes straddle
    /// a leaf, `BOTTOM` and many `CHUNK`s, keys tie heavily or barely.
    #[test]
    fn device_tree_is_a_kd_tree() {
        let Some(gpu) = gpu() else { return };
        let lane = gpu.lane().unwrap();
        let stream = &lane.stream;
        let mut rng = Rng(0xBEEF);
        for (n, spread, correlated) in [
            (1usize, 1000, false),
            (193, 1000, false),
            (1024, 1000, false),
            (1100, 2, false),
            (5000, 3, false),
            (70_000, 1000, true),
            (300_000, 40, true),
            (200_000, 32767, false),
        ] {
            let points = points(&mut rng, n, spread, correlated);
            let mut seen = std::collections::HashSet::new();
            let distinct: Vec<u32> = points
                .iter()
                .filter(|p| seen.insert(p.v))
                .map(|p| p.id)
                .collect();

            let (mut tree_points, count) =
                distinct_points(&gpu, stream, &stream.clone_htod(&points).unwrap()).unwrap();
            let kept = stream.clone_dtoh(&tree_points).unwrap();
            assert_eq!(count, distinct.len());
            assert!(
                kept.iter().map(|p| p.id).eq(distinct.iter().copied()),
                "{n} points"
            );

            let axes = build_tree(&gpu, stream, &mut tree_points).unwrap();
            let built = stream.clone_dtoh(&tree_points).unwrap();
            let mut ids: Vec<u32> = built.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            assert_eq!(ids, distinct, "{n} points: not a permutation");
            assert!(built.iter().all(|p| p.v == points[p.id as usize].v));
            assert_layout(&built, &stream.clone_dtoh(&axes).unwrap(), 0, count);

            let queries: Vec<Point> = (0..3000)
                .map(|i| Point {
                    v: key(&mut rng, spread + spread / 5, correlated),
                    id: i,
                })
                .collect();
            let found = search(&gpu, stream, &tree_points, &axes, n, &queries);
            let tree = KdTree::build(points);
            for (q, &id) in queries.iter().zip(&found) {
                assert_eq!(
                    id,
                    tree.nearest(&q.v).unwrap().id,
                    "{n} points, query {:?}",
                    q.v
                );
            }
        }
        gpu.give_back(lane);
    }
}
