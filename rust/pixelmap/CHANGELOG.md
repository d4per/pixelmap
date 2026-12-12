# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.5.0 - 2026-12-12

### Added

- The `cuda` feature: `Gpu`, a CUDA device, and `Builder::gpu`, which runs the feature
  matching and the solver on it, and keeps everything between the solves of a run on
  the device too, eight to ten times as fast as the CPU from `Medium` up (one 12 MP pair
  at `High`: 2.0 s → 0.24 s on a GTX 1660 Ti). The kernels ship as PTX
  and the driver is loaded at run time, so the build needs no CUDA toolkit; without a
  device, `Gpu::new` returns the new `Error::Gpu`. GPU mappings are deterministic per
  seed and as good as the CPU's, but not identical to them, since the GPU settles ties
  between equally scoring candidates differently. The feature needs Rust 1.88; the
  default build stays at 1.80. It needs a GPU of compute capability 7.5 (Turing) or
  newer and a driver for CUDA 12.0 or newer; `Gpu::new` returns `Error::Gpu` on an
  older one.
- `PhotoCache` and `Builder::photo_cache`: runs sharing photos share the working-resolution
  copies too, so each photo is scaled to each width once, and on a GPU uploaded once.
  That takes about a fifth off each pair on a GPU, and a little on the CPU. Mappings are
  the same with or without it.
- With the `bench` feature, `PIXELMAP_GPU=1` runs on the first CUDA device.

### Changed

- Photo scaling, outlier removal, smoothing and seeding between steps, and filling the
  empty cells at the end, are faster: the scaling sums rows before columns, and the rest
  runs row by row in parallel with the `parallel` feature. Mappings are unchanged, bit for
  bit.

## 0.4.2 - 2026-11-22

### Fixed

- `PixelMapProcessor::finish` used up the maps it fills holes from, so with a `FillMode`
  other than `Off` only the first call filled anything, and a call between two
  `iterate`s dropped the earlier widths from every later result. It now leaves the
  processor as it was, and calling it after every step gives the same final mapping as
  calling it once at the end. `Correspondence::builder()` calls it once, so its mappings
  are unchanged.

## 0.4.1 - 2026-11-22

### Added

- `Builder::neighborhood_radius` and `Builder::init_neighborhood_radius`: the radius of
  the disc the solver scores matches over, in every solve or in the initial solve alone.
  `PixelMapProcessor::set_init_neighborhood_radius` does the same for the initial solve.
  The default stays 5, so every preset maps as before. On the benchmarks, a radius of 9
  in the initial solve alone mapped more of the strongly warped HPatches pairs within
  3 px of the truth (72.8% → 76.2% at `High`) for 20–30% more time, with no measurable
  effect elsewhere. A radius of 9 in every solve also raised the share within 1 px on
  ETH3D, HPatches and KITTI by 3–7 points, but lowered Sintel's share within 3 px a
  little and took about twice the time.
- `MAX_NEIGHBORHOOD_RADIUS` (51), the largest radius the solver accepts.

### Fixed

- An `IterationParams::neighborhood_radius` above 51 overflowed the scorer's 32-bit
  sums, which went unnoticed in release builds and silently corrupted the scores. It
  now panics.

### Changed

Faster at every preset and much leaner at `Ultra`, with the same output: every preset
gives the same mapping as 0.4.0, bit for bit, whatever the number of threads. On a
4128x3096 pair:

| preset | 0.4.0 | now | peak memory, 0.4.0 → now |
|---|---|---|---|
| `Ultra` | 5.2 s | 2.55 s | 484 MB → 239 MB |
| `High` | 3.04 s | 1.56 s | 168 MB → 138 MB |
| `Medium` | 0.88 s | 0.57 s | unchanged |
| `Low` | 0.37 s | 0.31 s | unchanged |

- The initial feature match is about twice as fast (875 ms → about 400 ms at 1600 px),
  and still exact: every query finds the same nearest descriptor, ties included.
  - The kd-tree prunes a subtree by the distance to its whole box, accumulated over every
    axis, instead of along the last split alone.
  - It splits along the axis of widest spread, in a basis fitted to the descriptor: the
    red, green and blue components of a key move together, so it splits along their
    common direction and across it rather than along each in turn. Together with the
    box bound, a query visits 77 nodes and 355 leaf points instead of 142 and 1042.
  - Descriptors near the image border are slid along the row like the rest instead of
    each walking its whole wrapped disc. The border was 3% of the descriptors and 30% of
    the time spent computing them.
- The solver uses every core instead of two. Each pass is split into bands of whole grid
  rows that are scored side by side. Within a pass a candidate reads and writes only its
  own cell, so the bands are independent and the result is the serial one. Passes of
  fewer than 1024 candidates still run on one thread. Without the `parallel` feature
  (wasm) every pass runs on one thread, as before.
- Grouping the solver's queue by image tile cost time for every tile of the photo on
  every pass. That is 77,000 tiles at 3200 px, and the solve ends in a long run of small
  passes. A queue that is small next to the tile count is now sorted by key instead.
- Each candidate's fixed-point transform is computed once instead of twice: the solver
  already computes it to recognize repeated candidates.
- The `photo2` indices of a disc that lies wholly inside both photos are computed in one
  pass over the whole disc instead of one short pass per row, which vectorizes better.
- Queued candidates are 8 bytes instead of 28: the four children of a cell share one copy
  of its transform. At 3200 px a pass can queue over a million of them per solver.
- The scorer reads pixels straight from the photos' RGBA bytes instead of from a second,
  packed copy of every working-width photo (61 MB for the pair at 3200 px).
- The processor keeps each step's maps instead of its solvers, so the previous step's
  pair of solvers (about 120 MB at 3200 px) is gone before the next pair is built.
- A working width's scaled photos are dropped after the last step that uses them, and
  `prepare` lets each full-resolution photo go as soon as its own working widths are
  scaled.

## 0.4.0 - 2026-11-19

A minor-version bump because `Medium` and `High` now produce different mappings by
default, and `ProcessingMode::ALL` grew from 3 to 4 entries. Code that names the presets
or builds a `Builder` compiles unchanged.

### Added

- `Quality::Ultra`: `High`, then two more steps at the photos' own width, up to 3200 px,
  for photos wider than 1600 px. On photos that have the detail it maps more of them, and
  more precisely: on real 3200 px photos under known homographies, the share of pixels
  within 1 px of the truth rose from 94.7% to 96.8%, at about 1.6x `High`'s time. On
  photos up to 1600 px wide it is the same as `High`.
- `FillMode` and `Builder::fill_mode`, `PixelMapProcessor::set_fill_mode`: how the cells
  the final step left unmapped are treated. `Plain` takes them from the last map of each
  earlier, coarser working width.
- `Quality::steps_for(source_width)`, the schedule that actually runs for photos of a given
  width, and `Quality::fill_mode`. `PixelMapProcessor::source_width`.

### Changed

- **`Medium` and `High` produce different mappings.** `Low` is unchanged.
  - No step works wider than the photos any more. `High`'s 1600 px steps used to scale
    photos narrower than that up, which gives the solver nothing new to match: it
    lowered accuracy and doubled the time. On a 1024 px photo they now run at 1024 px.
  - They fill holes (`FillMode::Plain`). A cell that loses the round-trip check at the
    final width used to be gone even when a coarser step had mapped it consistently.

  On the optical flow and homography benchmarks in `benchmarks/` (photos 700 to 1540 px
  wide), `High`'s share of pixels within 3 px of the truth, counting unmapped pixels as
  misses, rose from 66.8% to 77.0% on ETH3D, 55.5% to 65.2% on HPatches, 65.0% to 70.2% on
  KITTI 2015 and 85.7% to 86.6% / 78.9% to 81.0% on Sintel clean / final, and it ran in
  about half the time. The average error over the mapped pixels grew (ETH3D 1.4 to 2.0
  px), because the filled cells are less precise. `Builder::fill_mode(FillMode::Off)`
  restores the strict behaviour.
- `ProcessingMode::run` runs `steps_for` the processor's photos rather than `steps`.
- The documentation of `Builder::max_round_trip_error` and
  `DensePhotoMap::remove_outliers` now says what the threshold is measured in: grid cells
  at the working width, not pixels.

## 0.3.1 - 2026-11-17

### Changed

- **The mapping for a given seed is no longer the one 0.3.0 produced.** It is still fully
  determined by the photos, the schedule and the seed; it is a different, equally good
  mapping, reached with about 40% fewer region comparisons. On a 4128x3096 pair `High`
  went from 5.9 s to 4.3 s and `Medium` from 1.7 s to 1.3 s.

  The solver used to let a grid cell hand its transform to its four neighbours every time
  the cell improved. Measured on real photos, about half of all comparisons were spent on
  the offspring of transforms that left no trace in the result: a quarter of all accepted
  transforms were replaced within the very pass that accepted them, after they had already
  reproduced. Three things changed:

  - A cell now reproduces once per pass, after the pass, from the transform it ends up
    holding.
  - A cell that already held a transform reproduces only if its score dropped by more than
    5% over the pass. Smaller gains are still kept by the cell itself.
  - A transform a cell has already evaluated is not scored a second time. This one changes
    the work and nothing else: such a transform could only have been rejected.

  The result was checked against an exact ground truth on rendered scenes, where the median
  error is unchanged or slightly lower, and on two sets of three real photos by how well
  the three pairwise mappings close the loop from the first photo to the second, the third
  and back. On both it stays inside the spread the solver shows from one seed to the next.
  On the hardest pairs at `Low` it sits at the weak end of that spread.
- `Correspondence::comparisons()` reports correspondingly fewer comparisons.

### Fixed

- Straight unmapped bands, one grid cell wide, could run down a column or along a row of
  the mapping, usually near where it leaves the edge of the second photo. A cell's score
  is the variance of the colour differences over the part of its disc that lands inside
  the second photo, and nothing required that part to be large. A transform aimed at the
  very edge kept a single sample, whose variance is exactly zero, the best possible
  score. It then won every cell it was offered along that column or row, and the
  round-trip check deleted them all afterwards. A transform is now scored only if at
  least half of the disc pixels the first photo offers land inside the second photo.
  Cells on the border of the first photo, whose discs are smaller to begin with, are
  unaffected. On the pair that showed it, the bands appeared with 2 of 6 seeds at
  `Medium` and `High` and are now gone at every quality and seed tried; cycle
  consistency on two sets of three photos stays within the seed-to-seed spread.
- `Medium` and `High` panicked in any build with debug assertions on photos 800 px wide or
  more. Their first steps work at a lower width than the map they start from, which can
  place a candidate one cell past the grid; the solver has always skipped those, but also
  carried a `debug_assert!` claiming it could not happen. Release builds were unaffected.

## 0.3.0 - 2026-09-24

### Added

- `Builder::run_with_control`, which runs the pipeline with a progress callback that can
  stop it. Returning `ControlFlow::Break(())` abandons the run and yields `Ok(None)`.
  Cancellation is deliberately not an `Error` variant: every one of those describes a
  problem with the input, and a caller asking a run to stop is not one. A run is abandoned
  only between schedule steps, so a `Break` waits at most one step.
  `run_with_progress` now delegates to it with a callback that never breaks.

### Changed

- Faster and leaner, with output unchanged: for the same input and seed the dense map is
  bit-identical to 0.2.0 at every `Quality`. The forward and backward solvers now run
  concurrently, descriptor rows are streamed into the matcher instead of being held all at
  once, the packed photo words are shared between the passes that read them, `prepare()`
  drops the original photos once they are no longer needed, and `scaled_to_width` runs in
  parallel. The kd-tree keeps only one point per distinct descriptor key: flat image
  regions produce the same key hundreds of thousands of times, and every query landing on
  it had to visit all of them, which made matching quadratic. On one pair of test photos
  `High` went from 9.2 s to 4.8 s and from 318 MB to 215 MB peak memory; on a pair with
  large flat regions it went from 93 s to 2.8 s.

## 0.2.0 - 2026-09-07

Fixes the unmapped bands that could open up in the correspondence grid, and the dead
column and row along its right and bottom edges.

### Fixed

- The grid was laid out one cell wider and taller than the image it describes: the cell
  count came from `width / cell_size + 1`, which puts the last cell's origin at `width`,
  one column past the last pixel. That column and row could never be filled, took their
  neighbours with them through `remove_outliers`, and counted against `coverage()`.
- `interpolated_point` required all four surrounding corners to be set even when only one
  or two of them carried a non-zero bilinear weight. Run through `remove_outliers`, which
  queries exact grid nodes, that discarded a good cell whenever its right or lower
  neighbour was missing — so each pass ate one more column, and the last column, having no
  right-hand neighbour at all, went every time. These were the dark bands.
- `average_grid_points` computed one centre averaged over all four neighbours and used it
  for both the horizontal and the vertical test, so a single `NaN` neighbour poisoned that
  centre and failed both. The documented "average only the valid ones" could never
  happen and a gap wider than one cell never closed. Each axis is now judged on its own
  pair of neighbours.
- An unmapped sample reaching the write in `interpolate_photo` landed on the top left
  pixel, because blending with `NaN` gives `NaN` and `f32::round(NaN) as usize` is 0.
- `interpolated_point` read a negative or `NaN` coordinate as cell zero with a nonsensical
  fraction, since `as usize` saturates. It now reports no mapping.
- `get_photo_mapping` let `DensePhotoMap::new` divide the cell size back out of the photo
  width, which only recovers the original spacing when the width is an exact multiple of
  it.
- `remove_outliers` compared a squared distance against an unsquared threshold.

### Added

- `DensePhotoMap::with_cell_size`, for a producer that laid the grid out itself and knows
  the spacing exactly, rather than having `DensePhotoMap::new` infer it from the width.
- An integration test suite covering the public API.

### Changed

- **`DensePhotoMap::remove_outliers` reinterprets `max_dist`.** It is now squared
  internally, so the parameter means a tolerance in whole grid cells; previously it was
  compared against the squared distance directly, so it meant `sqrt(max_dist)` cells. A
  caller that passed `2.0` and wanted the old behaviour must now pass `1.414`.
- **`DensePhotoMap::interpolate_photo` no longer paints unmapped pixels red.** A source
  pixel with no mapping contributes nothing, and an output pixel nothing lands on is left
  opaque black. Use `Correspondence::lookup` to distinguish a region with no
  correspondence from one the warp stretched past `detail_level`.
- `DensePhotoMap::new` now panics when the cell size it infers comes out as zero — a grid
  finer than the photo it describes, which every later lookup would have divided by zero.
- Corrected the README's Performance section and the `.cargo/config.toml` comment. The
  scoring inner loop walks `photo2` in 16.16 fixed point and vectorizes to a 32-bit
  integer multiply, which SSE2 lacks (`pmulld`); it does not use `f32::round`.

## 0.1.0 - 2026-09-05

Initial release: the reference implementation of the PIXELMAP framework for dense image
correspondence.

- `Correspondence` and its `Builder` as the high-level entry point, with `correspond` as
  the one-call shorthand.
- `Quality` presets (`Low`, `Medium`, `High`) over an explicit `IterationParams` schedule,
  and `PixelMapProcessor` for callers driving the solver step by step.
- `DensePhotoMap` for the raw forward and backward correspondence grids, including a
  versioned serialization format that validates on decode.
- `Photo` as a plain RGBA buffer, with `From` conversions for the `image` crate's types
  behind the `image` feature.
- Deterministic results from a seed, identical with and without the `parallel` feature.
