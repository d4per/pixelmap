# pixelmap

[![crates.io](https://img.shields.io/crates/v/pixelmap.svg)](https://crates.io/crates/pixelmap)
[![docs.rs](https://docs.rs/pixelmap/badge.svg)](https://docs.rs/pixelmap)
[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Dense image correspondence: given two photographs of the same scene, work out where
each pixel of the first one went in the second.

This is the reference implementation of the **PIXELMAP** framework
([white paper](https://doi.org/10.36227/techrxiv.173749998.89779329/v1)). Every cell of
an *affine correspondence grid* acts as an autonomous agent holding its own local affine
transform; agents refine their transform against the image data and propagate what they
find to their neighbours, and a forward/backward consistency check culls the ones that
disagree. Repeating that coarse-to-fine yields a dense, geometrically consistent mapping.

Useful for optical flow, image registration and stitching, stereo matching, morphing, and
as the front half of a 3D reconstruction — the `pixelmap_model_3d` crate in the
[repository](https://github.com/d4per/pixelmap) lifts a finished mapping into a textured
3D mesh.

![Two photographs of a monkey statue taken from different positions, above three renderings of the correspondence recovered between them](https://raw.githubusercontent.com/d4per/pixelmap/v0.3.0/images/docs/apa.webp)

*Two views of the same statue (top) and the correspondence recovered between them,
rendered at three settings (bottom). Regions left blank are those with no accepted
match.*

## Example

```rust,no_run
use pixelmap::{Correspondence, Photo, Quality};

let a = Photo::from_rgba(width, height, rgba_bytes)?;
let b = Photo::from_rgba(width, height, other_bytes)?;   // same dimensions

let mapping = Correspondence::builder()
    .quality(Quality::Low)
    .run(a, b)?;

// Where did the pixel at (120, 84) go?
match mapping.lookup(120.0, 84.0) {
    Some((x, y)) => println!("({x:.1}, {y:.1})"),
    None => println!("not mapped here"),
}

println!("mapped {:.0}% of the image", mapping.coverage() * 100.0);
```

With the `image` feature, `Photo::from(image::open("a.jpg")?)` replaces the decoding step.

Regions the algorithm could not map — occlusions, featureless sky, anything the
forward/backward consistency check rejected — come back as `None` rather than as a
sentinel value, so "no mapping here" cannot be mistaken for a coordinate.

`lookup` answers in the coordinates of the photos you passed in. The solver works at a
reduced resolution internally; `forward()` and `backward()` expose those raw grids, and
`working_scale()` relates the two.

## Quality

`Quality` picks the iteration schedule, trading time for accuracy:

| Mode | Working widths | Iterations | Fills holes |
|---|---|---|---|
| `Low` | 400 | 4 | no |
| `Medium` | 400, 800 | 10 | yes |
| `High` | 400, 800, 1600 | 13 | yes |
| `Ultra` | 400, 800, 1600, 3200 | 15 | yes |

Above `Low`, no step works wider than the photos themselves: on a 1024 px photo `High`'s
last steps run at 1024 px, not 1600. Scaling a photo up gives the solver nothing new to
match and measurably lowered accuracy. `Ultra`'s two 3200 px steps run only for photos
wider than 1600 px, so on smaller ones it is the same as `High`. `Quality::steps_for`
gives the schedule that runs for a given photo width.

Filling holes takes cells the final step left unmapped from the last map of each earlier,
coarser working width. That raises coverage and the share of pixels mapped within a few
pixels of the truth, but the filled cells are less precise than the rest. Use
`Builder::fill_mode(FillMode::Off)` when a wrong answer costs more than no answer.

`Builder::schedule` takes an explicit list of `IterationParams` for callers tuning the
algorithm itself.

`Builder::neighborhood_radius` sets the radius of the disc the solver compares the photos
over. It defaults to 5 pixels at the working width. `Builder::init_neighborhood_radius`
sets it for the initial solve alone, the one that grows the mapping out from the feature
matches. A larger disc matches weakly textured or strongly warped regions more reliably.
But it blurs the mapping across motion and depth edges, and the time grows with its area.
On the benchmarks, `init_neighborhood_radius(9)` was the cheap gain: on HPatches, 76% of
pixels mapped within 3 px of the truth instead of 73%, for 20–30% more time.

```rust,no_run
let mapping = Correspondence::builder()
    .quality(Quality::High)
    .init_neighborhood_radius(9)
    .run(a, b)?;
```

## Progress and cancelling

`Builder::run_with_progress` reports a `Progress` after the initial matching pass and after
every schedule step. `Builder::run_with_control` does the same but lets the callback return
`ControlFlow::Break(())` to abandon the run, which comes back as `Ok(None)`:

```rust,no_run
let mapping = Correspondence::builder()
    .run_with_control(a, b, |p| {
        if stop_requested() { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    })?;
```

A stopped run is not an error — nothing about the input was wrong — so it is an `Option`
rather than an `Error` variant. A run is abandoned only between steps, so a `Break` waits at
most one schedule step; the final steps of `Ultra` work at up to 3200 px and are the slowest.
Cancelling discards the work done so far: there is no partial mapping.

## Reproducibility

The order in which the solver drains its queue decides which local optimum the relaxation
settles into, so it is seeded, and the seed defaults to `DEFAULT_SEED`. The same photos,
schedule and seed give the same mapping — run to run, thread to thread, and machine to
machine. Use `Builder::seed` to vary it. Enabling or disabling `parallel` does not change
the result.

## Threading

Everything a caller holds is `Send + Sync`, so a mapping can be computed on a worker
thread and shared afterwards, and independent pairs can be mapped concurrently without
influencing each other.

## Errors

Bad input is reported, never panicked on: `Error::SizeMismatch` when the photos disagree
on dimensions, `Error::PhotoTooSmall`, `Error::EmptyPhoto`, and `Error::BufferLength` when
a pixel buffer does not match the dimensions it claims.

A finished mapping can be written out with `DensePhotoMap::serialize` and read back with
`DensePhotoMap::deserialize`. The encoding carries a magic number and a version, and the
decoder validates every field before using it, so bytes off a disc or a network come back
as `Error::Decode` rather than as a panic.

## Features

| Feature | Default | Effect |
|---|:---:|---|
| `parallel` | ✅ | Multi-threaded feature matching via rayon. Turn it off for `wasm32-unknown-unknown`, which has no threads to hand out; the matcher falls back to a serial search that produces the same result. |
| `image` | | `From<image::RgbaImage>` and `From<image::DynamicImage>` for `Photo`, for callers that already decode with the [`image`](https://crates.io/crates/image) crate. |
| `bench` | | Compiles the matcher benchmark harness. Not part of the pipeline. |
| `cuda` | | `Gpu` and `Builder::gpu`: runs the feature matching and the solver on an NVIDIA GPU. See [Running on a GPU](#running-on-a-gpu). |

The only default dependency is `rayon`, and with `--no-default-features` there are **no
dependencies at all**. The crate does no file or
network I/O and never writes to stdout — a `Photo` is a plain RGBA byte buffer, decoding
images is the caller's business, and progress is reported through
`Builder::run_with_progress` rather than printed.

## Performance

The scoring inner loop walks `photo2` in 16.16 fixed point, and the per-pixel step it
vectorizes to is a 32-bit integer multiply — an instruction (`pmulld`) that SSE2, the
baseline `x86_64` targets by default, does not have. Building with at least

```toml
# .cargo/config.toml
[build]
rustflags = ["-C", "target-cpu=x86-64-v2"]
```

lets that loop vectorize properly. `target-cpu=native` doubles the lane count again on an
AVX2 host, at the cost of a binary that will not run on older hardware.

## Running on a GPU

With the `cuda` feature, the feature matching and the solver run on an NVIDIA GPU of
compute capability 7.5 (Turing: GTX 16xx, RTX 20xx, T4) or newer, with a driver for
CUDA 12.0 or newer (525.60 or newer on Linux, 527.41 on Windows), on Linux, Windows or
WSL2:

```rust,ignore
let gpu = pixelmap::Gpu::new()?; // the first CUDA device
let mapping = Correspondence::builder()
    .quality(Quality::High)
    .gpu(gpu.clone())
    .run(photo1, photo2)?;
```

The kernels ship with the crate as PTX and the CUDA driver is loaded at run time, so
building needs no CUDA toolkit, and on a machine without a driver or a device `Gpu::new`
returns `Error::Gpu` rather than failing to start, as it does for a driver or device
older than the above. Opening a device takes most of a
second; a `Gpu` is cheap to clone and keeps its context, so open one and pass it to every
run. Everything between the solves of a run stays on the device too: the maps one step
ends with become the next step's seeds there.

Runs that share photos, such as every pair of a set of photos, can also share a
`PhotoCache` through `Builder::photo_cache`. Each photo is then scaled to each working
width once rather than once per run, and on a GPU uploaded once as well, which takes about
a fifth off each pair there. The cache does not change the mapping, on either engine.

One pair of 12 MP photos, with the device already open, on a GTX 1660 Ti against a
6-core i7-9750H, the laptop in its performance power mode:

| Quality | CPU | GPU |
|---------|-----|-----|
| low     | 0.12 s | 0.02 s |
| medium  | 0.51 s | 0.06 s |
| high    | 2.0 s | 0.24 s |
| ultra   | 4.0 s | 0.40 s |

In a power-saving mode the GPU runs take 20–40% longer: the host's share of the work,
launching kernels and scaling photos, comes in short bursts that idle cores run at a low
clock.

The GPU is deterministic like the CPU, the same photos and seed giving the same mapping
on a given device, but it settles ties between equally scoring candidates differently,
so its mappings differ from the CPU's while being as good.

## Minimum supported Rust version

1.80, set by `rayon`, and checked by CI. Treated as a breaking change if raised. The
`cuda` feature needs 1.88.

## License

MIT — see [LICENSE](LICENSE).
