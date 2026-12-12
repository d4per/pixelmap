//! Between two solves on the device: the round-trip check, the smoothing and the seeds
//! of `PixelMapProcessor::iterate`, on the maps the last solve left on the device, so
//! that the next solve starts from seeds already there. The kernels, in
//! `kernels/steps.cuh`, give the CPU's results to the bit.

use super::matcher::{exclusive_scan, flat_config};
use super::{driver_error, Gpu};
use crate::affine_transform::AffineTransform;
use crate::dense_photo_map::DensePhotoMap;
use crate::Error;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, DriverError, PushKernelArg};
use std::sync::Arc;

/// A solve's map on the device, in [`DensePhotoMap`]'s layout, and the facts about it the
/// next step needs.
pub(crate) struct DeviceMap {
    pub(crate) grid: CudaSlice<f32>,
    pub(crate) grid_width: usize,
    pub(crate) grid_height: usize,
    pub(crate) cell_size: usize,
    /// The width of the photo the map maps from.
    pub(crate) photo1_width: usize,
}

impl DeviceMap {
    /// The device copy of `map`, which `grid` holds.
    pub(crate) fn of(map: &DensePhotoMap, grid: CudaSlice<f32>) -> Self {
        let (grid_width, grid_height) = map.grid_dimensions();
        DeviceMap {
            grid,
            grid_width,
            grid_height,
            cell_size: map.grid_cell_size(),
            photo1_width: map.photo1().width,
        }
    }
}

/// What the step about to run asks of the last one's maps: the arguments of `iterate`
/// that shape its seeds.
pub(crate) struct NextStep {
    pub(crate) clean_max_dist: f32,
    pub(crate) smooth_iterations: usize,
    pub(crate) cell_size: usize,
    /// The working widths of the forward solve's `photo1` and the backward one's.
    pub(crate) widths: [usize; 2],
}

/// Seeds in device memory, `len` of them, for a solve to start from.
pub(crate) struct DeviceSeeds {
    pub(crate) seeds: CudaSlice<AffineTransform>,
    pub(crate) len: usize,
}

impl DeviceSeeds {
    /// The seeds in host memory.
    pub(crate) fn download(&self) -> Result<Vec<AffineTransform>, DriverError> {
        let mut seeds = self.seeds.stream().clone_dtoh(&self.seeds)?;
        seeds.truncate(self.len);
        Ok(seeds)
    }
}

/// The seeds of the next step's forward and backward solves, from the last step's
/// forward and backward maps: what `iterate` makes of them on the CPU, made here. The
/// seeds are ready to read from any stream.
pub(crate) fn next_seeds(
    gpu: &Gpu,
    forward: &DeviceMap,
    backward: &DeviceMap,
    step: &NextStep,
) -> Result<(DeviceSeeds, DeviceSeeds), Error> {
    let lane = gpu.lane().map_err(driver_error)?;
    let s = &lane.stream;
    let run = || -> Result<(DeviceSeeds, DeviceSeeds), DriverError> {
        // `remove_outliers` in both directions, the backward check against the cleaned
        // forward map, as `iterate` does it.
        let f = outliers(
            gpu,
            s,
            forward,
            &forward.grid,
            backward,
            &backward.grid,
            step,
        )?;
        let b = outliers(gpu, s, backward, &backward.grid, forward, &f, step)?;
        let f = smooth(gpu, s, forward, f, step.smooth_iterations)?;
        let b = smooth(gpu, s, backward, b, step.smooth_iterations)?;
        let f = seeds(gpu, s, forward, &f, step.widths[0], step.cell_size)?;
        let b = seeds(gpu, s, backward, &b, step.widths[1], step.cell_size)?;
        Ok((f, b))
    };
    let result = run();
    // The seed counts came back through copies that waited for every kernel, so the
    // stream is idle and the lane free to reuse.
    if lane.stream.synchronize().is_ok() {
        gpu.give_back(lane);
    }
    result.map_err(driver_error)
}

/// `struct Grid` of `steps.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GridArg {
    data: u64,
    w: i32,
    h: i32,
    cell: i32,
}

// SAFETY: `#[repr(C)]` plain old data matching `struct Grid`: a device pointer and three
// `int32_t`, 24 bytes with the padding both sides add.
unsafe impl DeviceRepr for GridArg {}
const _: () = assert!(std::mem::size_of::<GridArg>() == 24);

fn grid_arg(map: &DeviceMap, grid: &CudaSlice<f32>, stream: &CudaStream) -> GridArg {
    GridArg {
        data: grid.device_ptr(stream).0,
        w: map.grid_width as i32,
        h: map.grid_height as i32,
        cell: map.cell_size as i32,
    }
}

fn cells(map: &DeviceMap) -> usize {
    map.grid_width * map.grid_height
}

/// Device memory for `len` values, which a kernel writes in full before anything reads
/// them.
fn written<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>, DriverError> {
    // SAFETY: device memory, which the host never reads before a kernel has written it.
    unsafe { stream.alloc(len.max(1)) }
}

/// `grid`, the map `map` describes, with the cells cleared that fail the round trip
/// through `other` (held in `other_grid`): `remove_outliers`.
fn outliers(
    gpu: &Gpu,
    s: &Arc<CudaStream>,
    map: &DeviceMap,
    grid: &CudaSlice<f32>,
    other: &DeviceMap,
    other_grid: &CudaSlice<f32>,
    step: &NextStep,
) -> Result<CudaSlice<f32>, DriverError> {
    let mut out = written::<f32>(s, 2 * cells(map))?;
    let (me, them) = (grid_arg(map, grid, s), grid_arg(other, other_grid, s));
    let mut launch = s.launch_builder(&gpu.kernels().steps_outliers);
    launch
        .arg(&me)
        .arg(&them)
        .arg(&step.clean_max_dist)
        .arg(&mut out);
    // SAFETY: matches `steps_outliers`: both grids hold two values per cell of the sizes
    // their arguments give, and `out` has room for as many as `grid`. The pointers stay
    // valid until the stream is synchronized, before `next_seeds` returns.
    unsafe { launch.launch(flat_config(gpu, cells(map))) }?;
    Ok(out)
}

/// `grid` after `iterations` rounds of `average_grid_points`.
fn smooth(
    gpu: &Gpu,
    s: &Arc<CudaStream>,
    map: &DeviceMap,
    mut grid: CudaSlice<f32>,
    iterations: usize,
) -> Result<CudaSlice<f32>, DriverError> {
    if iterations == 0 {
        return Ok(grid);
    }
    let mut other = written::<f32>(s, 2 * cells(map))?;
    for _ in 0..iterations {
        let input = grid_arg(map, &grid, s);
        let mut launch = s.launch_builder(&gpu.kernels().steps_smooth);
        launch.arg(&input).arg(&mut other);
        // SAFETY: matches `steps_smooth`: `grid` and `other` both hold two values per
        // cell, and are distinct buffers.
        unsafe { launch.launch(flat_config(gpu, cells(map))) }?;
        std::mem::swap(&mut grid, &mut other);
    }
    Ok(grid)
}

/// `seeds::from_photomapping` of the map `map` describes, held in `grid`, for a working
/// width of `photo1_width` and a grid of `cell_size`: its seeds in the same order.
fn seeds(
    gpu: &Gpu,
    s: &Arc<CudaStream>,
    map: &DeviceMap,
    grid: &CudaSlice<f32>,
    photo1_width: usize,
    cell_size: usize,
) -> Result<DeviceSeeds, DriverError> {
    let n = cells(map);
    let input = grid_arg(map, grid, s);
    let mut flags = written::<u32>(s, n)?;
    let mut launch = s.launch_builder(&gpu.kernels().steps_seed_flags);
    launch.arg(&input).arg(&mut flags);
    // SAFETY: matches `steps_seed_flags`: a flag per cell of `grid`.
    unsafe { launch.launch(flat_config(gpu, n)) }?;
    let offsets = exclusive_scan(gpu, s, &flags)?;
    let (mut last_offset, mut last_flag) = ([0u32], [0u32]);
    s.memcpy_dtoh(&offsets.slice(n - 1..), &mut last_offset)?;
    s.memcpy_dtoh(&flags.slice(n - 1..), &mut last_flag)?;
    let len = (last_offset[0] + last_flag[0]) as usize;

    let mut seeds = written::<AffineTransform>(s, len)?;
    let (pm_width, width, cell) = (
        map.photo1_width as i32,
        photo1_width as i32,
        cell_size as i32,
    );
    let mut launch = s.launch_builder(&gpu.kernels().steps_seeds);
    launch
        .arg(&input)
        .arg(&pm_width)
        .arg(&width)
        .arg(&cell)
        .arg(&offsets)
        .arg(&mut seeds);
    // SAFETY: matches `steps_seeds`: an offset per cell, and room for a seed at each
    // flagged cell's offset, all below `len`.
    unsafe { launch.launch(flat_config(gpu, n)) }?;
    Ok(DeviceSeeds { seeds, len })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correspondence_scoring::tests::noise_photo;
    use crate::rng::Rng;

    fn gpu() -> Option<Gpu> {
        Gpu::new()
            .inspect_err(|e| eprintln!("skipped, no usable CUDA device: {e}"))
            .ok()
    }

    /// A map of a `width`×`height` photo onto one shifted by about `(dx, dy)`, wobbling,
    /// with holes, stray cells and the odd cell mapped far away: what a solve leaves.
    fn rough_map(
        width: usize,
        height: usize,
        cell: usize,
        dx: f32,
        dy: f32,
        seed: u64,
    ) -> DensePhotoMap {
        let photo = noise_photo(width, height, seed);
        let mut map = DensePhotoMap::with_cell_size(
            photo.clone(),
            photo,
            width.saturating_sub(1) / cell + 1,
            height.saturating_sub(1) / cell + 1,
            cell,
        );
        let mut rng = Rng::seed_from_u64(seed);
        let (w, h) = map.grid_dimensions();
        for y in 0..h {
            for x in 0..w {
                let roll = (rng.next_u64() as u32) % 100;
                if roll < 12 {
                    continue; // a hole
                }
                let (px, py) = ((x * cell) as f32, (y * cell) as f32);
                let wobble = |r: &mut Rng| ((r.next_u64() as u32) % 1000) as f32 / 400.0 - 1.25;
                let (mut mx, mut my) = (px + dx + wobble(&mut rng), py + dy + wobble(&mut rng));
                if roll < 16 {
                    // An outlier, sometimes outside the photo.
                    mx += ((rng.next_u64() as u32) % 200) as f32 - 100.0;
                    my += ((rng.next_u64() as u32) % 200) as f32 - 100.0;
                }
                map.set_grid_coordinates(x, y, mx, my);
            }
        }
        map
    }

    fn upload(gpu: &Gpu, s: &Arc<CudaStream>, map: &DensePhotoMap) -> DeviceMap {
        let _ = gpu;
        DeviceMap::of(map, s.clone_htod(map.map_data()).unwrap())
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn seed_bits(seeds: &[AffineTransform]) -> Vec<[u32; 7]> {
        seeds
            .iter()
            .map(|t| {
                [
                    t.origin_x as u32 | (t.origin_y as u32) << 16,
                    t.translate_x.to_bits(),
                    t.translate_y.to_bits(),
                    t.a11.to_bits(),
                    t.a12.to_bits(),
                    t.a21.to_bits(),
                    t.a22.to_bits(),
                ]
            })
            .collect()
    }

    /// Every stage, and the whole of `next_seeds`, against the CPU code it replaces, to
    /// the bit: on grids of unequal sizes, cell sizes that do not divide the photos, and
    /// rescaling both up and down.
    #[test]
    fn steps_on_the_device_are_the_cpus() {
        let Some(gpu) = gpu() else { return };
        let lane = gpu.lane().unwrap();
        let s = &lane.stream;
        for (w, h, cell, next_width, next_cell, seed) in [
            (160, 120, 4, 320, 5, 1),
            (203, 97, 5, 101, 3, 2),
            (64, 48, 3, 64, 3, 3),
        ] {
            let pm1 = rough_map(w, h, cell, 6.5, -3.25, seed);
            let pm2 = rough_map(w, h, cell, -6.5, 3.25, seed + 10);
            let step = NextStep {
                clean_max_dist: 1.5,
                smooth_iterations: 2,
                cell_size: next_cell,
                widths: [next_width, next_width],
            };
            let (d1, d2) = (upload(&gpu, s, &pm1), upload(&gpu, s, &pm2));

            // The round trip, backward against the cleaned forward map.
            let (mut c1, mut c2) = (pm1.clone(), pm2.clone());
            c1.remove_outliers(&c2, step.clean_max_dist);
            c2.remove_outliers(&c1, step.clean_max_dist);
            let o1 = outliers(&gpu, s, &d1, &d1.grid, &d2, &d2.grid, &step).unwrap();
            let o2 = outliers(&gpu, s, &d2, &d2.grid, &d1, &o1, &step).unwrap();
            assert_eq!(
                bits(&s.clone_dtoh(&o1).unwrap()),
                bits(c1.map_data()),
                "{w}×{h}"
            );
            assert_eq!(
                bits(&s.clone_dtoh(&o2).unwrap()),
                bits(c2.map_data()),
                "{w}×{h}"
            );
            let cleared = c1.map_data().iter().filter(|v| v.is_nan()).count();
            assert!(cleared > pm1.map_data().iter().filter(|v| v.is_nan()).count());

            let smooth1 = c1.smooth_grid_points_n_times(2);
            let o1 = smooth(&gpu, s, &d1, o1, 2).unwrap();
            assert_eq!(bits(&s.clone_dtoh(&o1).unwrap()), bits(smooth1.map_data()));

            let cpu = crate::seeds::from_photomapping(&smooth1, next_width, next_cell);
            let dev = seeds(&gpu, s, &d1, &o1, next_width, next_cell).unwrap();
            assert_eq!(dev.len, cpu.len());
            let dev = s.clone_dtoh(&dev.seeds).unwrap();
            assert_eq!(seed_bits(&dev[..cpu.len()]), seed_bits(&cpu), "{w}×{h}");

            // All of it, both directions.
            let smooth2 = c2.smooth_grid_points_n_times(2);
            let cpu2 = crate::seeds::from_photomapping(&smooth2, next_width, next_cell);
            let (f, b) = next_seeds(&gpu, &d1, &d2, &step).unwrap();
            let (f_len, b_len) = (f.len, b.len);
            let (f, b) = (
                s.clone_dtoh(&f.seeds).unwrap(),
                s.clone_dtoh(&b.seeds).unwrap(),
            );
            assert_eq!(seed_bits(&f[..f_len]), seed_bits(&cpu));
            assert_eq!(seed_bits(&b[..b_len]), seed_bits(&cpu2));
        }
        gpu.give_back(lane);
    }
}
