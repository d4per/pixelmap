//! The CUDA engine, behind the `cuda` feature.
//!
//! [`Gpu`] is a handle to one device: its context, created once, and later the kernels
//! loaded into it. Creating it is the expensive part, a hundred milliseconds or more, so a
//! caller that maps many pairs creates one and hands clones of it to every
//! [`Builder`](crate::Builder).
//!
//! The driver is loaded at run time. A build with the feature therefore needs no CUDA
//! toolkit and runs on machines without a GPU; there [`Gpu::new`] simply returns an error.

use crate::photo::Photo;
use crate::Error;
use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DriverError, PinnedHostSlice,
};
use cudarc::nvrtc::Ptx;
use scoring::DevicePhoto;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

mod matcher;
mod scoring;
mod solver;
mod steps;

pub(crate) use matcher::match_seeds;
pub(crate) use solver::solve_pair;
pub(crate) use steps::{next_seeds, DeviceMap, DeviceSeeds, NextStep};

/// The oldest CUDA version, as `cuDriverGetVersion` reports it, whose driver
/// [`Gpu::new`] accepts. The PTX alone would load from CUDA 11.0 on, but the solver's
/// graphs use `cuGraphAddKernelNode_v2` and `cuGraphExecKernelNodeSetParams_v2`, which
/// drivers have from CUDA 12.0 on.
const MIN_DRIVER: i32 = 12000;

/// The kernels, built from `kernels/*.cu` by `tools/build-ptx.sh`. The driver compiles
/// them for the device when [`Gpu::new`] loads them.
const PTX: &str = include_str!("ptx/pixelmap.ptx");

/// A CUDA device the pipeline can run on.
///
/// Needs an NVIDIA GPU of compute capability 7.5 (Turing) or newer and a driver for
/// CUDA 12.0 or newer, on Linux, Windows or WSL2. No CUDA toolkit or runtime is needed,
/// to build or to run: the driver compiles the kernels for the device.
///
/// Cheap to clone: clones share the one context. Pass it to
/// [`Builder::gpu`](crate::Builder::gpu).
#[derive(Clone)]
pub struct Gpu {
    inner: Arc<Inner>,
}

struct Inner {
    ctx: Arc<CudaContext>,
    kernels: Kernels,
    name: String,
    multiprocessors: u32,
    /// Lanes no solver is using; see [`Gpu::lane`].
    lanes: Mutex<Vec<Lane>>,
    /// Photos already on the device, each kept while its host copy lives; see
    /// [`Gpu::device_photo`].
    photos: Mutex<Vec<(Weak<Photo>, Arc<DevicePhoto>)>>,
}

/// What a solver needs from the host side to run: a stream of its own, and two slots of
/// page-locked memory to read its queue length into. Creating them costs far more than a
/// small solve does, so the [`Gpu`] keeps the ones its solvers are done with.
///
/// A lane also keeps the chunk graphs its solvers have built, for the next solver on it;
/// see [`solver::ChunkGraph`].
pub(crate) struct Lane {
    pub(crate) graphs: [Option<solver::ChunkGraph>; 2],
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) lens: [PinnedHostSlice<u32>; 2],
}

impl Drop for Lane {
    fn drop(&mut self) {
        // The graphs are destroyed on whatever thread lets the lane go, which need not
        // have the context current.
        let _ = self.stream.context().bind_to_thread();
        self.graphs = [None, None];
    }
}

/// The entry points of the loaded module.
pub(crate) struct Kernels {
    /// Keeps the module loaded; the functions point into it.
    _module: Arc<CudaModule>,
    #[cfg_attr(not(test), allow(dead_code))] // The scorer's test bench.
    pub(crate) score_transforms: CudaFunction,
    /// The two kernels of a solver pass; see `kernels/solver.cuh`.
    pub(crate) solve_score: CudaFunction,
    pub(crate) solve_commit: CudaFunction,
    pub(crate) solve_init: CudaFunction,
    pub(crate) sort_scan: CudaFunction,
    pub(crate) sort_scatter: CudaFunction,
    pub(crate) solve_export: CudaFunction,
    pub(crate) steps_outliers: CudaFunction,
    pub(crate) steps_smooth: CudaFunction,
    pub(crate) steps_seed_flags: CudaFunction,
    pub(crate) steps_seeds: CudaFunction,
    /// The feature matcher's kernels; see `kernels/matcher.cuh`.
    pub(crate) describe: CudaFunction,
    pub(crate) match_queries: CudaFunction,
    pub(crate) match_seeds: CudaFunction,
    pub(crate) dedup_insert: CudaFunction,
    pub(crate) dedup_flag: CudaFunction,
    pub(crate) dedup_scatter: CudaFunction,
    pub(crate) scan_block: CudaFunction,
    pub(crate) scan_add: CudaFunction,
    pub(crate) build_axis: CudaFunction,
    pub(crate) build_histogram: CudaFunction,
    pub(crate) build_select: CudaFunction,
    pub(crate) build_count: CudaFunction,
    pub(crate) build_scatter: CudaFunction,
    pub(crate) build_copy: CudaFunction,
    pub(crate) build_bottom: CudaFunction,
}

impl Kernels {
    fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, DriverError> {
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let match_queries = module.load_function("match_queries")?;
        // Its search stacks use enough shared memory that the driver would give it the
        // larger shared-memory split, leaving the smaller L1 for the tree it walks. The
        // larger L1 wins even with fewer blocks resident: 11% faster on a GTX 1660 Ti.
        // `solve_score` uses no shared memory and gets the larger L1 by default.
        match_queries.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            0,
        )?;
        Ok(Kernels {
            score_transforms: module.load_function("score_transforms")?,
            solve_score: module.load_function("solve_score")?,
            solve_commit: module.load_function("solve_commit")?,
            solve_init: module.load_function("solve_init")?,
            sort_scan: module.load_function("sort_scan")?,
            sort_scatter: module.load_function("sort_scatter")?,
            solve_export: module.load_function("solve_export")?,
            steps_outliers: module.load_function("steps_outliers")?,
            steps_smooth: module.load_function("steps_smooth")?,
            steps_seed_flags: module.load_function("steps_seed_flags")?,
            steps_seeds: module.load_function("steps_seeds")?,
            describe: module.load_function("describe")?,
            match_queries,
            match_seeds: module.load_function("match_seeds")?,
            dedup_insert: module.load_function("dedup_insert")?,
            dedup_flag: module.load_function("dedup_flag")?,
            dedup_scatter: module.load_function("dedup_scatter")?,
            scan_block: module.load_function("scan_block")?,
            scan_add: module.load_function("scan_add")?,
            build_axis: module.load_function("build_axis")?,
            build_histogram: module.load_function("build_histogram")?,
            build_select: module.load_function("build_select")?,
            build_count: module.load_function("build_count")?,
            build_scatter: module.load_function("build_scatter")?,
            build_copy: module.load_function("build_copy")?,
            build_bottom: module.load_function("build_bottom")?,
            _module: module,
        })
    }
}

impl Gpu {
    /// Opens the first CUDA device.
    ///
    /// # Errors
    /// [`Error::Gpu`] if the CUDA driver is not installed or is older than CUDA 12.0,
    /// there is no device, it is older than compute capability 7.5 (Turing), or it
    /// cannot be initialized.
    pub fn new() -> Result<Gpu, Error> {
        Gpu::with_ordinal(0)
    }

    /// Opens the CUDA device with the given index.
    ///
    /// # Errors
    /// As [`Gpu::new`], and if there is no device with that index.
    pub fn with_ordinal(ordinal: usize) -> Result<Gpu, Error> {
        // cudarc panics when it first touches a driver library that is not there, so ask
        // before touching it.
        // SAFETY: only tries to open the driver library; nothing is called through it.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(gpu_error("the CUDA driver library is not installed"));
        }
        // cudarc also panics when it first calls a function the driver lacks, which an
        // older driver would only show mid-run; see `MIN_DRIVER`.
        let mut version = 0;
        // SAFETY: writes one int; needs no initialized driver.
        unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) }
            .result()
            .map_err(driver_error)?;
        if version < MIN_DRIVER {
            return Err(gpu_error(format!(
                "the CUDA driver supports CUDA {}.{}; pixelmap needs {}.{} or newer \
                 (driver 525.60 or newer on Linux, 527.41 on Windows)",
                version / 1000,
                version % 1000 / 10,
                MIN_DRIVER / 1000,
                MIN_DRIVER % 1000 / 10,
            )));
        }
        let count = CudaContext::device_count().map_err(driver_error)?;
        if ordinal >= count.max(0) as usize {
            return Err(gpu_error(format!(
                "no CUDA device {ordinal}: {count} found"
            )));
        }
        let ctx = CudaContext::new(ordinal).map_err(driver_error)?;
        let name = ctx.name().map_err(driver_error)?;
        let multiprocessors = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(driver_error)?
            .max(1) as u32;
        // Fails on a device older than the PTX's target, compute capability 7.5; see
        // tools/build-ptx.sh.
        let kernels = Kernels::load(&ctx)
            .map_err(|e| gpu_error(format!("could not load the kernels: {e}")))?;
        Ok(Gpu {
            inner: Arc::new(Inner {
                ctx,
                kernels,
                name,
                multiprocessors,
                lanes: Mutex::new(Vec::new()),
                photos: Mutex::new(Vec::new()),
            }),
        })
    }

    /// The device's name, as the driver reports it.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// The context every stream and buffer of this device lives in.
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.inner.ctx
    }

    pub(crate) fn kernels(&self) -> &Kernels {
        &self.inner.kernels
    }

    /// A lane for a solver to run on: one a finished solver gave back, or a new one.
    /// Whatever ran on its stream before has been waited for.
    pub(crate) fn lane(&self) -> Result<Lane, DriverError> {
        if let Some(lane) = self
            .inner
            .lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(lane);
        }
        let ctx = &self.inner.ctx;
        // SAFETY: page-locked host memory for one u32 each, which is only read after a
        // copy has filled it.
        let lens = unsafe {
            [
                ctx.alloc_pinned_with_flags::<u32>(1, 0)?,
                ctx.alloc_pinned_with_flags::<u32>(1, 0)?,
            ]
        };
        Ok(Lane {
            graphs: [None, None],
            stream: ctx.new_stream()?,
            lens,
        })
    }

    /// `photo` on the device, uploaded on `stream` unless it is there already: the steps
    /// of a run solve on the same scaled photos again and again, the matcher and the
    /// first solve share theirs, and runs sharing a [`crate::PhotoCache`] share them all.
    /// A photo is known by its allocation, which stays unique while the cache holds a
    /// `Weak` to it. The device copy is kept as long as the host copy lives, and let go
    /// by the first call after that, so the device holds what the host does: the scaled
    /// photos of the runs in progress, and those a `PhotoCache` keeps. The upload is
    /// waited for, so any stream can read the photo it returns.
    pub(crate) fn device_photo(
        &self,
        stream: &Arc<CudaStream>,
        photo: &Arc<Photo>,
    ) -> Result<Arc<DevicePhoto>, DriverError> {
        let mut photos = self.inner.photos.lock().unwrap_or_else(|e| e.into_inner());
        photos.retain(|(held, _)| held.strong_count() > 0);
        if let Some(at) = photos
            .iter()
            .position(|(held, _)| std::ptr::eq(held.as_ptr(), Arc::as_ptr(photo)))
        {
            return Ok(photos[at].1.clone());
        }
        let device = Arc::new(DevicePhoto::upload(stream, photo)?);
        stream.synchronize()?;
        photos.push((Arc::downgrade(photo), device.clone()));
        Ok(device)
    }

    /// Takes back a lane whose stream has finished its work.
    pub(crate) fn give_back(&self, lane: Lane) {
        self.inner
            .lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(lane);
    }

    /// How many multiprocessors the device has, which sizes the kernels' grids.
    pub(crate) fn multiprocessors(&self) -> u32 {
        self.inner.multiprocessors
    }
}

/// Two handles are equal when they are clones of each other, sharing one context.
impl PartialEq for Gpu {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Gpu {}

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gpu")
            .field("name", &self.inner.name)
            .finish()
    }
}

fn gpu_error(message: impl Into<String>) -> Error {
    Error::Gpu {
        message: message.into(),
    }
}

/// An [`Error::Gpu`] carrying the driver's report.
pub(crate) fn driver_error(e: DriverError) -> Error {
    gpu_error(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opens the device when there is one, and otherwise must fail with an error rather
    /// than a panic: a build with the feature has to run on machines without a GPU.
    #[test]
    fn opening_a_device_succeeds_or_reports_why_not() {
        match Gpu::new() {
            Ok(gpu) => assert!(!gpu.name().is_empty()),
            Err(e) => {
                assert!(matches!(e, Error::Gpu { .. }));
                eprintln!("no usable CUDA device, as reported: {e}");
            }
        }
        assert!(matches!(Gpu::with_ordinal(1 << 20), Err(Error::Gpu { .. })));
    }

    /// The committed PTX must be what `tools/build-ptx.sh` makes of the kernels' source.
    /// Runs the script's own check, which needs nvcc; and nvcc of the release that built
    /// the committed file, because another release emits different (equally good) PTX.
    #[test]
    fn committed_ptx_is_fresh() {
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/build-ptx.sh");
        if !std::path::Path::new(script).exists() {
            eprintln!("skipped: no {script} (not a checkout of the repository)");
            return;
        }
        let release = PTX
            .lines()
            .find(|l| l.starts_with("// Cuda compilation tools"))
            .expect("the PTX names the nvcc release that built it");
        let nvcc = ["nvcc", "/usr/local/cuda/bin/nvcc"]
            .iter()
            .find_map(|nvcc| {
                std::process::Command::new(nvcc)
                    .arg("--version")
                    .output()
                    .ok()
            });
        let Some(nvcc) = nvcc else {
            eprintln!("skipped: no nvcc");
            return;
        };
        let version = String::from_utf8_lossy(&nvcc.stdout);
        if !version.contains(release.trim_start_matches("// ")) {
            eprintln!("skipped: the PTX was built by another nvcc ({release})");
            return;
        }
        let check = std::process::Command::new("bash")
            .args([script, "--check"])
            .output()
            .expect("runs bash");
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
}
