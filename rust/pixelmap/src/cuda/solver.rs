//! The solver on the device: `CorrespondenceMappingAlgorithm`'s relaxation as passes of
//! the kernels in `kernels/solver.cuh`, with the grid and the queue resident on the GPU.
//!
//! The host only launches. Each pass is two kernels that take the queue length from
//! device memory, so passes queue up back to back without the host looking at them; it
//! reads the length only once per [`CHUNK`] passes, to learn when the queue has run dry.
//! The passes launched past that point find an empty queue and do nothing.
//!
//! The passes after the first are launched a chunk at a time, as a CUDA graph captured
//! once per solver: a small pass takes the device a few microseconds, less than the host
//! needs to launch one kernel, so launched one by one they left it idle most of the time.
//!
//! The forward and the backward solve of a step run side by side, each on its own stream.

use super::scoring::{DeviceDisc, DevicePhoto, DiscArg, ImagesArg};
use super::{driver_error, Gpu, Lane};
use crate::affine_transform::AffineTransform;
use crate::correspondence_scoring::CorrespondenceScoring;
use crate::dense_photo_map::DensePhotoMap;
use crate::photo::Photo;
use crate::pixelmap_processor::{Seeds, SolveJob};
use crate::Error;
use cudarc::driver::{
    result, sys, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, DriverError,
    LaunchConfig, PushKernelArg,
};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

/// Passes launched between two looks at the queue length, as one graph. A look costs a
/// round trip, and the passes launched past the end cost two empty kernels each. Even, so
/// that every chunk after the first pass starts on the same parity.
const CHUNK: usize = 8;
const _: () = assert!(CHUNK % 2 == 0);

/// Words per transform in device memory: `struct Tf` of `solver.cuh`.
const TF_WORDS: usize = 8;

/// The words of `counters` in `struct State`.
const COUNTERS: usize = 5;

/// The result of one solve: its map, and how many comparisons it made.
pub(crate) struct Solved {
    pub(crate) map: DensePhotoMap,
    pub(crate) comparisons: usize,
    /// `map`'s cells, as the device holds them.
    pub(crate) grid: CudaSlice<f32>,
}

/// Runs the forward and the backward solve of a step, which map `forward.photo1` to
/// `forward.photo2` and back.
pub(crate) fn solve_pair(
    gpu: &Gpu,
    forward: SolveJob,
    backward: SolveJob,
) -> Result<(Solved, Solved), Error> {
    debug_assert!(Arc::ptr_eq(&forward.photo1, &backward.photo2));
    debug_assert!(Arc::ptr_eq(&forward.photo2, &backward.photo1));
    let run = || -> Result<(Solved, Solved), DriverError> {
        let (l0, l1) = (gpu.lane()?, gpu.lane()?);
        let p1 = gpu.device_photo(&l0.stream, &forward.photo1)?;
        let p2 = gpu.device_photo(&l0.stream, &forward.photo2)?;
        let mut a = GpuSolver::new(gpu, l0, [p1.clone(), p2.clone()], forward)?;
        let mut b = GpuSolver::new(gpu, l1, [p2, p1], backward)?;
        run_together(&mut [&mut a, &mut b])?;
        Ok((a.solved()?, b.solved()?))
    };
    run().map_err(driver_error)
}

/// Runs every solver until its queue is empty, keeping all of them busy at once.
fn run_together(solvers: &mut [&mut GpuSolver]) -> Result<(), DriverError> {
    // Chunk `k`'s queue length is read only after chunk `k + 1` is launched, so the device
    // never waits for the host to decide.
    let mut chunk = 0;
    loop {
        let mut running = false;
        for s in solvers.iter_mut().filter(|s| !s.done) {
            running = true;
            s.launch_chunk()?;
            s.copy_queue_len(chunk % 2)?;
        }
        if !running {
            return Ok(());
        }
        if chunk > 0 {
            for s in solvers.iter_mut().filter(|s| !s.done) {
                s.last_len = s.queue_len((chunk - 1) % 2)? as usize;
                s.done = s.last_len == 0;
            }
        }
        chunk += 1;
    }
}

/// The side, in cells, of the tiles a long queue is ordered by; see `sort_scan` in
/// `solver.cuh`. Measured at High and Ultra: 2 does as well on the scorer but costs three
/// times as much to sort, 8 starts to lose locality.
const TILE_CELLS: usize = 4;

/// The queue length from which a pass is ordered by tile. Below it the sort costs more
/// than it saves; the long passes it does order take nearly all of a solve's time.
const SORT_FROM: usize = 2000;

/// `struct State` of `solver.cuh`: the photos, the disc, the grid, and device pointers to
/// every buffer of [`Buffers`].
#[repr(C)]
#[derive(Clone, Copy)]
struct StateArg {
    images: ImagesArg,
    disc: DiscArg,
    grid_w: i32,
    grid_h: i32,
    cell_size: i32,
    tile_cells: i32,
    tiles_w: i32,
    group_from: i32,
    seed: u64,
    cells: u64,
    score: u64,
    best_key: u64,
    rej_key: u64,
    seen_acc: u64,
    seen_rej: u64,
    parents: [u64; 2],
    seeds: u64,
    entry_key: u64,
    entry_cell: u64,
    entry_shift: u64,
    counters: u64,
    comparisons: u64,
    tile_count: u64,
    tile_next: u64,
    sorted: u64,
}

// SAFETY: plain old data with the C layout of `struct State`: the 32-byte `Images`, the
// 16-byte `Disc`, six ints, the seed, then seventeen device pointers, 216 bytes in all.
unsafe impl DeviceRepr for StateArg {}
const _: () = assert!(std::mem::size_of::<StateArg>() == 216);

/// `SCORE_GROUP` of `solver.cuh`: the lanes per candidate of `solve_score` on a long
/// queue.
const SCORE_GROUP: u32 = 8;

/// The launch of `solve_score`: enough warps to fill every multiprocessor of a device
/// with `sms` of them; a longer queue is strided.
fn score_config(sms: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (8 * sms, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The shortest queue `solve_score` scores by groups of [`SCORE_GROUP`] lanes rather than
/// by whole warps (see `State::group_from` in `solver.cuh`): one that has an entry for
/// every group of `config`'s threads. A shorter one leaves lanes idle either way, and
/// whole warps get it done sooner; from there, the smaller groups waste fewer lanes. On a
/// GTX 1660 Ti, groups of 8 from there took 18% off `solve_score` at High and Ultra,
/// where groups of 8 throughout gained less, and groups of 4 or 16 less still.
fn group_from(config: &LaunchConfig) -> i32 {
    (config.grid_dim.0 * config.block_dim.0 / SCORE_GROUP) as i32
}

/// The device memory of one solver; see `struct State` in `solver.cuh`.
struct Buffers {
    cells: CudaSlice<u32>,
    score: CudaSlice<f32>,
    best_key: CudaSlice<u64>,
    rej_key: CudaSlice<u64>,
    seen_acc: CudaSlice<u32>,
    seen_rej: CudaSlice<u32>,
    /// The two halves of `parents` in `struct State`, one after the other.
    parents: CudaSlice<u32>,
    seeds: CudaSlice<AffineTransform>,
    entry_key: CudaSlice<u64>,
    entry_cell: CudaSlice<i32>,
    entry_shift: CudaSlice<u8>,
    queues: [CudaSlice<u32>; 2],
    counters: CudaSlice<u32>,
    comparisons: CudaSlice<u64>,
    tile_count: CudaSlice<u32>,
    tile_next: CudaSlice<u32>,
    sorted: CudaSlice<u32>,
}

/// One solver on the device.
///
/// Its kernels take raw pointers to its buffers, which cudarc does not track; instead
/// every buffer lives on the solver's own stream, the photos it shares with the other
/// solver of the step are only read, and dropping it waits for its stream first.
struct GpuSolver {
    gpu: Gpu,
    /// The lane it runs on, given back to `gpu` when it is dropped.
    lane: Option<Lane>,
    stream: Arc<CudaStream>,
    photo1: Arc<Photo>,
    photo2: Arc<Photo>,
    /// Read by the kernels through `state`.
    _device_photos: [Arc<DevicePhoto>; 2],
    _disc: DeviceDisc,
    bufs: Buffers,
    state: StateArg,
    queue_ptrs: [u64; 2],
    grid_width: usize,
    grid_height: usize,
    cell_size: usize,
    /// Passes launched so far. The first scores the seeds.
    passes: u64,
    /// The latest queue length the host has seen.
    last_len: usize,
    /// The queue length from which a pass is ordered by tile; [`SORT_FROM`] but in tests.
    sort_from: usize,
    /// Whether chunks run as graphs; always but in the test that compares the two.
    use_graphs: bool,
    /// Whether the lane's chunk graphs, `[unsorted, sorted]`, hold this solver's arguments.
    loaded: [bool; 2],
    /// Whether the queue has been seen empty.
    done: bool,
    score_cfg: LaunchConfig,
    cell_cfg: LaunchConfig,
}

// SAFETY: `#[repr(C)]` plain old data, two `u16` and six `f32` in 28 bytes, the layout
// of `struct Seed` in `solver.cuh`; any bit pattern is a valid value.
unsafe impl DeviceRepr for AffineTransform {}
const _: () = assert!(std::mem::size_of::<AffineTransform>() == 28);

/// `Option<AffineTransform>` as `struct Tf` holds it.
#[cfg(test)]
fn tf_words(cm: &AffineTransform) -> [u32; TF_WORDS] {
    [
        cm.origin_x as u32 | (cm.origin_y as u32) << 16,
        cm.translate_x.to_bits(),
        cm.translate_y.to_bits(),
        cm.a11.to_bits(),
        cm.a12.to_bits(),
        cm.a21.to_bits(),
        cm.a22.to_bits(),
        1,
    ]
}

fn device_ptr<T>(slice: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    slice.device_ptr(stream).0
}

/// [`CHUNK`] passes as an executable graph, launched with one call.
///
/// Built node by node rather than captured from a stream: a capture in progress is broken
/// by any call that synchronizes the whole device meanwhile, from whatever thread, such as
/// another run freeing page-locked memory.
///
/// A graph outlives the solver that built it: it stays with the [`Lane`], and the next
/// solver on that lane loads its own arguments into the nodes ([`GpuSolver::load_chunk`]),
/// a tenth of the cost of building another.
pub(crate) struct ChunkGraph {
    graph: sys::CUgraph,
    /// Null until the graph is instantiated.
    exec: sys::CUgraphExec,
    /// The kernel nodes, in the order `pass_kernels` gives their kernels.
    nodes: Vec<sys::CUgraphNode>,
}

// SAFETY: driver handles, which any thread may use while the context is current; a graph
// is used by one thread at a time, whichever holds its lane.
unsafe impl Send for ChunkGraph {}

impl ChunkGraph {
    fn launch(&self, stream: &CudaStream) -> Result<(), DriverError> {
        // SAFETY: an instantiated graph of the stream's context, alive until dropped. Its
        // kernels read the buffers of the solver that loaded its arguments last, which
        // waits for the stream before freeing them.
        unsafe { result::graph::launch(self.exec, stream.cu_stream()) }
    }
}

impl Drop for ChunkGraph {
    fn drop(&mut self) {
        // SAFETY: handles this graph created and nothing else holds; launches still in
        // flight complete normally.
        unsafe {
            if !self.exec.is_null() {
                let _ = result::graph::exec_destroy(self.exec);
            }
            let _ = result::graph::destroy(self.graph);
        }
    }
}

/// Where `GpuSolver::pass_kernels` hands each kernel of a pass: the function, its launch
/// configuration and its parameters.
type KernelSink<'a> =
    dyn FnMut(&CudaFunction, LaunchConfig, &mut [*mut c_void]) -> Result<(), DriverError> + 'a;

/// The driver's description of a kernel node: `func` launched with `cfg` and `params`.
fn kernel_node(
    func: &CudaFunction,
    cfg: LaunchConfig,
    params: &mut [*mut c_void],
) -> sys::CUDA_KERNEL_NODE_PARAMS {
    sys::CUDA_KERNEL_NODE_PARAMS {
        func: func.cu_function(),
        gridDimX: cfg.grid_dim.0,
        gridDimY: cfg.grid_dim.1,
        gridDimZ: cfg.grid_dim.2,
        blockDimX: cfg.block_dim.0,
        blockDimY: cfg.block_dim.1,
        blockDimZ: cfg.block_dim.2,
        sharedMemBytes: cfg.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: ptr::null_mut(),
        kern: ptr::null_mut(),
        ctx: ptr::null_mut(),
    }
}

/// A kernel parameter for the driver: a pointer to its value, which the driver copies.
fn param<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

/// Device memory for `len` values, left as it is: the kernels write each value before
/// they read it, `solve_init` the ones a solve starts from.
fn uninit<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>, DriverError> {
    // SAFETY: device memory, which the host never reads before a kernel has written it.
    unsafe { stream.alloc(len.max(1)) }
}

impl GpuSolver {
    /// A solver for `job` whose photos are already on the device, `photos[0]` the one it
    /// maps from. Uploads the seeds and sets up an empty grid on the lane's stream.
    fn new(
        gpu: &Gpu,
        lane: Lane,
        photos: [Arc<DevicePhoto>; 2],
        job: SolveJob,
    ) -> Result<Self, DriverError> {
        let stream = lane.stream.clone();
        let SolveJob {
            photo1,
            photo2,
            cell_size,
            radius,
            seed,
            seeds,
        } = job;
        // The grid of `CorrespondenceMappingAlgorithm::with_scaled`.
        let grid_width = photo1.width.saturating_sub(1) / cell_size + 1;
        let grid_height = photo1.height.saturating_sub(1) / cell_size + 1;
        let n = grid_width * grid_height;
        let tiles_w = grid_width.div_ceil(TILE_CELLS);
        let tiles = tiles_w * grid_height.div_ceil(TILE_CELLS);
        let seed_count = match &seeds {
            Seeds::Host(seeds) => seeds.len(),
            Seeds::Device(seeds) => seeds.len,
        };
        // A pass queues at most four children per cell; the first queues the seeds.
        let entries = (4 * n).max(seed_count);

        let disc = DeviceDisc::upload(
            &stream,
            &CorrespondenceScoring::new(photo1.clone(), photo2.clone(), radius as isize),
        )?;
        let s = &stream;
        let bufs = Buffers {
            cells: uninit(s, TF_WORDS * n)?,
            score: uninit(s, n)?,
            best_key: uninit(s, n)?,
            rej_key: uninit(s, n)?,
            seen_acc: uninit(s, TF_WORDS * n)?,
            seen_rej: uninit(s, TF_WORDS * n)?,
            parents: uninit(s, 2 * TF_WORDS * n)?,
            seeds: match seeds {
                Seeds::Host(seeds) if seeds.is_empty() => uninit(s, 1)?,
                Seeds::Host(seeds) => s.clone_htod(&seeds)?,
                // Made on another stream, which has finished.
                Seeds::Device(seeds) => seeds.seeds,
            },
            entry_key: uninit(s, entries)?,
            entry_cell: uninit(s, entries)?,
            entry_shift: uninit(s, entries)?,
            queues: [uninit(s, 4 * n)?, uninit(s, 4 * n)?],
            counters: uninit(s, COUNTERS)?,
            comparisons: uninit(s, 1)?,
            tile_count: s.alloc_zeros(tiles)?,
            tile_next: uninit(s, tiles)?,
            sorted: uninit(s, 4 * n)?,
        };
        let state = StateArg {
            images: ImagesArg::new(s, &photos[0], &photos[1]),
            disc: disc.arg(s),
            grid_w: grid_width as i32,
            grid_h: grid_height as i32,
            cell_size: cell_size as i32,
            tile_cells: TILE_CELLS as i32,
            tiles_w: tiles_w as i32,
            group_from: group_from(&score_config(gpu.multiprocessors())),
            seed,
            cells: device_ptr(&bufs.cells, s),
            score: device_ptr(&bufs.score, s),
            best_key: device_ptr(&bufs.best_key, s),
            rej_key: device_ptr(&bufs.rej_key, s),
            seen_acc: device_ptr(&bufs.seen_acc, s),
            seen_rej: device_ptr(&bufs.seen_rej, s),
            parents: {
                let first = device_ptr(&bufs.parents, s);
                [first, first + (4 * TF_WORDS * n) as u64]
            },
            seeds: device_ptr(&bufs.seeds, s),
            entry_key: device_ptr(&bufs.entry_key, s),
            entry_cell: device_ptr(&bufs.entry_cell, s),
            entry_shift: device_ptr(&bufs.entry_shift, s),
            counters: device_ptr(&bufs.counters, s),
            comparisons: device_ptr(&bufs.comparisons, s),
            tile_count: device_ptr(&bufs.tile_count, s),
            tile_next: device_ptr(&bufs.tile_next, s),
            sorted: device_ptr(&bufs.sorted, s),
        };
        let queue_ptrs = [
            device_ptr(&bufs.queues[0], s),
            device_ptr(&bufs.queues[1], s),
        ];
        let sms = gpu.multiprocessors();
        let cell_cfg = LaunchConfig {
            grid_dim: (4 * sms, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let seed_count = seed_count as u32;
        let mut init = s.launch_builder(&gpu.kernels().solve_init);
        init.arg(&state).arg(&seed_count);
        // SAFETY: the arguments match `solve_init` one for one; it writes the per-cell
        // buffers of `state`, sized for the grid above, and the counters.
        unsafe { init.launch(cell_cfg) }?;
        Ok(GpuSolver {
            gpu: gpu.clone(),
            lane: Some(lane),
            stream,
            photo1,
            photo2,
            _device_photos: photos,
            _disc: disc,
            bufs,
            state,
            queue_ptrs,
            grid_width,
            grid_height,
            cell_size,
            passes: 0,
            done: false,
            last_len: seed_count as usize,
            sort_from: SORT_FROM,
            use_graphs: true,
            loaded: [false; 2],
            score_cfg: score_config(sms),
            cell_cfg,
        })
    }

    /// Launches one pass.
    fn launch_pass(&mut self) -> Result<(), DriverError> {
        let parity = (self.passes & 1) as i32;
        let seeded = self.passes == 0;
        // The first pass reads the seeds, identified by their position, so it keeps its
        // order.
        let sorted = !seeded && self.sorts();
        self.gpu.context().bind_to_thread()?;
        let stream = self.stream.cu_stream();
        self.pass_kernels(parity, seeded, sorted, &mut |func, cfg, params| {
            // SAFETY: `pass_kernels` gives each kernel its arguments one for one. Every
            // pointer among them points into this solver's buffers, sized in `new` for the
            // grid and the longest queue a pass can produce, and alive until `drop` has
            // waited for the stream.
            unsafe {
                result::launch_kernel(
                    func.cu_function(),
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    stream,
                    params,
                )
            }
        })?;
        self.passes += 1;
        Ok(())
    }

    /// Whether the next passes are ordered by tile: when the queue was long when last
    /// seen, a chunk or two ago. Queue lengths change gradually.
    fn sorts(&self) -> bool {
        self.last_len >= self.sort_from
    }

    /// Launches the next [`CHUNK`] passes, and before them the first pass if it has not
    /// run: the passes after it as a graph, built on first use.
    fn launch_chunk(&mut self) -> Result<(), DriverError> {
        if !self.use_graphs {
            for _ in 0..CHUNK {
                self.launch_pass()?;
            }
            return Ok(());
        }
        if self.passes == 0 {
            self.launch_pass()?;
        }
        // Every chunk starts one pass past a multiple of `CHUNK`, on the parity the graphs
        // were built for.
        debug_assert_eq!(self.passes % CHUNK as u64, 1);
        let sorted = self.sorts();
        let v = sorted as usize;
        let lane = self.lane.as_mut().expect("a running solver has its lane");
        let chunk = match lane.graphs[v].take() {
            Some(chunk) if self.loaded[v] => chunk,
            Some(chunk) => {
                self.load_chunk(&chunk, sorted)?;
                chunk
            }
            None => self.build_chunk(sorted)?,
        };
        self.loaded[v] = true;
        let launched = chunk.launch(&self.stream);
        self.lane.as_mut().expect("taken from it above").graphs[v] = Some(chunk);
        launched?;
        self.passes += CHUNK as u64;
        Ok(())
    }

    /// Loads this solver's arguments into the nodes of `chunk`, a graph of the `sorted`
    /// variant built by an earlier solver on this lane, which has finished with it.
    fn load_chunk(&self, chunk: &ChunkGraph, sorted: bool) -> Result<(), DriverError> {
        self.gpu.context().bind_to_thread()?;
        let mut nodes = chunk.nodes.iter();
        for k in 0..CHUNK {
            let parity = 1 ^ (k as i32 & 1);
            self.pass_kernels(parity, false, sorted, &mut |func, cfg, params| {
                let node = *nodes.next().expect("one node per kernel");
                let node_params = kernel_node(func, cfg, params);
                // SAFETY: the node of the same kernel in a graph of the same variant, whose
                // launches have completed (its lane was handed on only once its stream had
                // finished); the driver copies the parameters, which `pass_kernels` gives
                // one for one, pointing into this solver's buffers.
                unsafe { sys::cuGraphExecKernelNodeSetParams_v2(chunk.exec, node, &node_params) }
                    .result()
            })?;
        }
        Ok(())
    }

    /// [`CHUNK`] passes, the first of parity 1, as a graph: each kernel a node that waits
    /// for the one before.
    fn build_chunk(&self, sorted: bool) -> Result<ChunkGraph, DriverError> {
        self.gpu.context().bind_to_thread()?;
        let mut graph = ptr::null_mut();
        // SAFETY: creates an empty graph into `graph`.
        unsafe { sys::cuGraphCreate(&mut graph, 0) }.result()?;
        // Destroys the graph if anything below fails.
        let mut chunk = ChunkGraph {
            graph,
            exec: ptr::null_mut(),
            nodes: Vec::new(),
        };
        for k in 0..CHUNK {
            let parity = 1 ^ (k as i32 & 1);
            self.pass_kernels(parity, false, sorted, &mut |func, cfg, params| {
                let node_params = kernel_node(func, cfg, params);
                let dependencies = chunk.nodes.last().map(std::slice::from_ref).unwrap_or(&[]);
                let mut node = ptr::null_mut();
                // SAFETY: adds a kernel node to the graph created above, after the node
                // before it. The driver copies the parameters, which `pass_kernels` gives
                // one for one, pointing into this solver's buffers: the graph is launched
                // with them only by this solver, which waits for its stream before freeing
                // them, and the next solver loads its own before launching it.
                unsafe {
                    sys::cuGraphAddKernelNode_v2(
                        &mut node,
                        graph,
                        dependencies.as_ptr(),
                        dependencies.len(),
                        &node_params,
                    )
                }
                .result()?;
                chunk.nodes.push(node);
                Ok(())
            })?;
        }
        // SAFETY: instantiates the complete graph created above.
        chunk.exec =
            unsafe { result::graph::instantiate(graph, sys::CUgraphInstantiate_flags(0)) }?;
        Ok(chunk)
    }

    /// The kernels of one pass of parity `parity`, in order, each with its launch
    /// configuration and arguments, handed to `sink`: the first pass if `seeded`, ordered
    /// by tile if `sorted`. Every argument but these three is fixed for the solver, and the
    /// kernels take the rest from device memory, so a pass of a parity is the same launch
    /// every time, which a graph can replay.
    fn pass_kernels(
        &self,
        parity: i32,
        seeded: bool,
        sorted: bool,
        sink: &mut KernelSink<'_>,
    ) -> Result<(), DriverError> {
        let kernels = self.gpu.kernels();
        let mut state = self.state;
        let (mut parity, mut seeded) = (parity, seeded as i32);
        let mut in_q = self.queue_ptrs[parity as usize];
        let mut out_q = self.queue_ptrs[parity as usize ^ 1];
        if sorted {
            // `sort_scan`: one block of `SORT_THREADS`; the tile counts are the previous
            // pass's, of exactly this pass's queue.
            let one_block = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            };
            sink(
                &kernels.sort_scan,
                one_block,
                &mut [param(&mut state), param(&mut parity)],
            )?;
            // `sort_scatter`: `sorted` has room for the longest queue, and the tile
            // offsets for every entry of this one.
            sink(
                &kernels.sort_scatter,
                self.cell_cfg,
                &mut [param(&mut state), param(&mut in_q), param(&mut parity)],
            )?;
        }
        sink(
            &kernels.solve_score,
            self.score_cfg,
            &mut [
                param(&mut state),
                param(&mut in_q),
                param(&mut parity),
                param(&mut seeded),
            ],
        )?;
        // `out_q` has room for four children per cell.
        sink(
            &kernels.solve_commit,
            self.cell_cfg,
            &mut [
                param(&mut state),
                param(&mut in_q),
                param(&mut out_q),
                param(&mut parity),
                param(&mut seeded),
            ],
        )
    }

    /// Copies the length of the queue the last launched pass produced into `lens[slot]`,
    /// once the stream gets there.
    fn copy_queue_len(&mut self, slot: usize) -> Result<(), DriverError> {
        let next = (self.passes & 1) as usize;
        let view = self.bufs.counters.slice(next..next + 1);
        let lane = self.lane.as_mut().expect("a running solver has its lane");
        self.stream.memcpy_dtoh(&view, &mut lane.lens[slot])
    }

    /// Waits for the copy into `lens[slot]` and returns it.
    fn queue_len(&self, slot: usize) -> Result<u32, DriverError> {
        let lane = self.lane.as_ref().expect("a running solver has its lane");
        Ok(lane.lens[slot].as_slice()?[0])
    }

    /// The finished grid as a map, as `CorrespondenceMappingAlgorithm::get_photo_mapping`
    /// builds it, and the comparisons made.
    fn solved(&self) -> Result<Solved, DriverError> {
        let n = self.grid_width * self.grid_height;
        let mut grid = uninit::<f32>(&self.stream, 2 * n)?;
        let mut export = self.stream.launch_builder(&self.gpu.kernels().solve_export);
        export.arg(&self.state).arg(&mut grid);
        // SAFETY: matches `solve_export`, which writes two values for each of the grid's
        // `n` cells into `grid`.
        unsafe { export.launch(self.cell_cfg) }?;
        let comparisons = self.stream.clone_dtoh(&self.bufs.comparisons)?[0] as usize;
        let map = DensePhotoMap::from_grid_data(
            self.photo1.clone(),
            self.photo2.clone(),
            self.grid_width,
            self.grid_height,
            self.cell_size,
            self.stream.clone_dtoh(&grid)?,
        );
        Ok(Solved {
            map,
            comparisons,
            grid,
        })
    }
}

impl Drop for GpuSolver {
    fn drop(&mut self) {
        // The kernels hold raw pointers into the buffers, and the other solver of the step
        // reads the same photos: nothing may be freed while either is still running. A
        // lane whose stream cannot be waited for is not reused.
        if self.stream.synchronize().is_ok() {
            if let Some(lane) = self.lane.take() {
                self.gpu.give_back(lane);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correspondence_mapping_algorithm::tests::{shifted_pair, HEIGHT, SHIFT, WIDTH};
    use crate::correspondence_scoring::tests::Rng;
    use crate::correspondence_scoring::{FixedTransform, Samples};
    use crate::seeds;

    const CELL: usize = 5;
    const RADIUS: usize = 5;

    /// The transform `struct Tf` words hold, if any.
    fn tf_from_words(w: &[u32]) -> Option<AffineTransform> {
        (w[7] == 1).then(|| AffineTransform {
            origin_x: (w[0] & 0xffff) as u16,
            origin_y: (w[0] >> 16) as u16,
            translate_x: f32::from_bits(w[1]),
            translate_y: f32::from_bits(w[2]),
            a11: f32::from_bits(w[3]),
            a12: f32::from_bits(w[4]),
            a21: f32::from_bits(w[5]),
            a22: f32::from_bits(w[6]),
        })
    }

    impl GpuSolver {
        /// A solver of its own, with its own stream and its own copy of the photos.
        fn standalone(gpu: &Gpu, job: SolveJob) -> GpuSolver {
            let lane = gpu.lane().unwrap();
            let p1 = Arc::new(DevicePhoto::upload(&lane.stream, &job.photo1).unwrap());
            let p2 = Arc::new(DevicePhoto::upload(&lane.stream, &job.photo2).unwrap());
            let mut solver = GpuSolver::new(gpu, lane, [p1, p2], job).unwrap();
            // The solver writes a cell's parent only when it reproduces; zeroed, the whole
            // table can come down in one copy for `queue`.
            let parents = &mut solver.bufs.parents;
            solver.stream.memset_zeros(parents).unwrap();
            solver
        }

        fn run_until_done(&mut self) {
            run_together(&mut [self]).unwrap();
        }

        /// Every cell's transform and score, row by row, as
        /// `CorrespondenceMappingAlgorithm::cells_for_tests` lists them.
        fn cells(&self) -> Vec<(Option<AffineTransform>, f32)> {
            let words = self.stream.clone_dtoh(&self.bufs.cells).unwrap();
            let scores = self.stream.clone_dtoh(&self.bufs.score).unwrap();
            words
                .chunks_exact(TF_WORDS)
                .map(tf_from_words)
                .zip(scores)
                .collect()
        }

        /// The queue the next pass will score, resolved, each candidate with the cell of
        /// the transform it descends from; as
        /// `CorrespondenceMappingAlgorithm::queue_for_tests` lists it.
        fn queue(&self) -> Vec<(usize, AffineTransform)> {
            let parity = (self.passes & 1) as usize;
            let n = self.stream.clone_dtoh(&self.bufs.counters).unwrap()[parity] as usize;
            // Only the queue's first `n` entries are written: read just those.
            let queue = (n > 0).then(|| {
                let entries = self.bufs.queues[parity].slice(0..n);
                self.stream.clone_dtoh(&entries).unwrap()
            });
            // The last pass, of the other parity, wrote the parents this queue reads.
            let parents = self.stream.clone_dtoh(&self.bufs.parents).unwrap();
            let n_words = TF_WORDS * self.grid_width * self.grid_height;
            let parents = &parents[(parity ^ 1) * n_words..][..n_words];
            let gw = self.grid_width;
            queue
                .unwrap_or_default()
                .iter()
                .map(|&e| {
                    let cell = (e >> 2) as usize;
                    let p = tf_from_words(&parents[TF_WORDS * cell..][..TF_WORDS])
                        .expect("a cell that reproduces holds a transform");
                    let (dx, dy) = [(-1, 0), (1, 0), (0, -1), (0, 1)][(e & 3) as usize];
                    let x = ((cell % gw) as i32 + dx) as usize * self.cell_size;
                    let y = ((cell / gw) as i32 + dy) as usize * self.cell_size;
                    let child = if (x as u16, y as u16) == (p.origin_x, p.origin_y) {
                        p
                    } else {
                        p.extrapolate_mapping(x as u16, y as u16)
                    };
                    (cell, child)
                })
                .collect()
        }
    }

    fn gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                eprintln!("skipped, no usable CUDA device: {e}");
                None
            }
        }
    }

    fn job(seed: u64, seeds: Vec<AffineTransform>) -> SolveJob {
        let (a, b) = shifted_pair();
        SolveJob {
            photo1: Arc::new(a),
            photo2: Arc::new(b),
            cell_size: CELL,
            radius: RADIUS,
            seed,
            seeds: seeds.into(),
        }
    }

    /// Three seeds for every grid node, near the true shift but scattered by up to six
    /// pixels and a little rotation and scale, so that each cell has candidates to choose
    /// between; and seeds every pass must drop: out of scale, landing outside the photo,
    /// and past the grid.
    fn scattered_seeds() -> Vec<AffineTransform> {
        let mut rng = Rng(0x5eed_5eed);
        let mut seeds = Vec::new();
        for gy in 0..=(HEIGHT - 1) / CELL {
            for gx in 0..=(WIDTH - 1) / CELL {
                let (x, y) = ((gx * CELL) as f32, (gy * CELL) as f32);
                for _ in 0..3 {
                    let (angle, scale) = (rng.f32_in(-0.2, 0.2), rng.f32_in(0.8, 1.25));
                    let (s, c) = angle.sin_cos();
                    seeds.push(AffineTransform {
                        origin_x: x as u16,
                        origin_y: y as u16,
                        translate_x: x - SHIFT as f32 + rng.f32_in(-6.0, 6.0),
                        translate_y: y - SHIFT as f32 + rng.f32_in(-6.0, 6.0),
                        a11: c * scale,
                        a12: -s * scale,
                        a21: s * scale,
                        a22: c * scale,
                    });
                }
            }
        }
        let fine = seeds[40];
        seeds.push(AffineTransform { a11: 5.0, ..fine });
        seeds.push(AffineTransform {
            translate_x: -1.0,
            ..fine
        });
        seeds.push(AffineTransform {
            origin_x: WIDTH as u16,
            ..fine
        });
        seeds
    }

    /// Per cell, whether its lowest score is shared by candidates that would leave it
    /// holding different transforms: the cells where the order of the queue decides, and
    /// the CPU and the GPU may rightly differ.
    fn tied_cells(job: &SolveJob) -> Vec<bool> {
        let gw = (job.photo1.width - 1) / CELL + 1;
        let gh = (job.photo1.height - 1) / CELL + 1;
        let scoring =
            CorrespondenceScoring::new(job.photo1.clone(), job.photo2.clone(), RADIUS as isize);
        let mut samples = Samples::new(RADIUS);
        let mut offers: Vec<Vec<(f32, AffineTransform)>> = vec![Vec::new(); gw * gh];
        let Seeds::Host(seeds) = &job.seeds else {
            unreachable!("test jobs are seeded from the host")
        };
        for cm in seeds {
            let (w, h) = (job.photo1.width as f32, job.photo1.height as f32);
            let inside = cm.translate_x >= 0.0
                && cm.translate_y >= 0.0
                && cm.translate_x <= w
                && cm.translate_y <= h;
            let (gx, gy) = (cm.origin_x as usize / CELL, cm.origin_y as usize / CELL);
            if !inside || !cm.is_scale_valid(4.0) || gx >= gw || gy >= gh {
                continue;
            }
            let scored = scoring.optimize_translation(cm, &FixedTransform::new(cm), &mut samples);
            offers[gx + gy * gw].push(scored);
        }
        offers
            .iter()
            .map(|o| {
                let best = o.iter().map(|&(s, _)| s).fold(f32::MAX, f32::min);
                let mut winners = o.iter().filter(|&&(s, _)| s == best && s < f32::MAX);
                let first = winners.next().map(|&(_, cm)| cm);
                winners.any(|&(_, cm)| Some(cm) != first)
            })
            .collect()
    }

    fn sorted_bits(
        queue: Vec<(usize, AffineTransform)>,
        keep: impl Fn(usize) -> bool,
    ) -> Vec<[u32; 9]> {
        let mut v: Vec<[u32; 9]> = queue
            .into_iter()
            .filter(|&(cell, _)| keep(cell))
            .map(|(cell, cm)| {
                let w = tf_words(&cm);
                [cell as u32, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]
            })
            .collect();
        v.sort_unstable();
        v
    }

    /// The plan's oracle for a pass: from the same queue, the GPU leaves every cell with
    /// the CPU's score to the bit, and with the CPU's transform wherever the lowest score
    /// is not tied; and the cells hand on the same children. Scored by groups of
    /// `SCORE_GROUP` lanes and by whole warps alike.
    #[test]
    fn a_pass_leaves_every_cell_with_the_cpus_best() {
        let Some(gpu) = gpu() else { return };
        for group_from in [0, i32::MAX] {
            a_pass_is_the_cpus(&gpu, group_from);
        }
    }

    fn a_pass_is_the_cpus(gpu: &Gpu, group_from: i32) {
        let seeds = scattered_seeds();
        let tied = tied_cells(&job(1, seeds.clone()));

        let mut cpu = job(1, seeds.clone()).into_cpu();
        assert!(!cpu.pass_for_tests());
        let mut dev = GpuSolver::standalone(gpu, job(1, seeds));
        dev.state.group_from = group_from;
        dev.launch_pass().unwrap();

        let (on_cpu, on_gpu) = (cpu.cells_for_tests(), dev.cells());
        assert_eq!(on_cpu.len(), on_gpu.len());
        let mut filled = 0;
        for (cell, ((cpu_cm, cpu_score), (gpu_cm, gpu_score))) in
            on_cpu.iter().zip(&on_gpu).enumerate()
        {
            assert_eq!(
                cpu_score.to_bits(),
                gpu_score.to_bits(),
                "cell {cell}: CPU {cpu_score}, GPU {gpu_score}"
            );
            if !tied[cell] {
                assert_eq!(cpu_cm, gpu_cm, "cell {cell}, untied");
            }
            filled += cpu_cm.is_some() as usize;
        }
        let ties = tied.iter().filter(|&&t| t).count();
        assert!(filled * 10 > on_cpu.len() * 9, "only {filled} cells filled");
        assert!(ties * 20 < filled, "{ties} of {filled} cells tied");

        let (cpu_queue, gpu_queue) = (cpu.queue_for_tests(), dev.queue());
        assert_eq!(
            cpu_queue.len(),
            gpu_queue.len(),
            "different cells reproduced"
        );
        assert_eq!(
            sorted_bits(cpu_queue, |c| !tied[c]),
            sorted_bits(gpu_queue, |c| !tied[c]),
            "the untied cells handed on different children"
        );
    }

    /// The seeds of the CPU solver's own tests: the true shift on a coarse lattice, and
    /// next to each a wrong guess.
    fn lattice_seeds() -> Vec<AffineTransform> {
        let shift = SHIFT as f32;
        let mut seeds = Vec::new();
        for y in (10..HEIGHT - 10).step_by(15) {
            for x in (10..WIDTH - 10).step_by(15) {
                let (x, y) = (x as f32, y as f32);
                seeds.push(seeds::from_match(x, y, x - shift, y - shift, 0.0, CELL));
                seeds.push(seeds::from_match(x, y, x + 7.0, y - 9.0, 0.3, CELL));
            }
        }
        seeds
    }

    /// The cells that hold the true shift, give or take the one pixel the scorer moves.
    fn correct(cells: &[(Option<AffineTransform>, f32)]) -> usize {
        cells
            .iter()
            .filter_map(|&(cm, _)| cm)
            .filter(|cm| {
                let (x, y) = (
                    cm.origin_x as f32 - SHIFT as f32,
                    cm.origin_y as f32 - SHIFT as f32,
                );
                (cm.translate_x - x).abs() <= 1.0 && (cm.translate_y - y).abs() <= 1.0
            })
            .count()
    }

    /// Ordering the queue by tile changes how long a pass takes and nothing else: a solve
    /// that sorts every pass ends with the grid, scores and comparison count of one that
    /// sorts none, to the bit. The shifted pair's queues are short, so the threshold is
    /// set aside both ways.
    #[test]
    fn sorting_the_queue_changes_nothing() {
        let Some(gpu) = gpu() else { return };
        let solve = |sort_from| {
            let mut dev = GpuSolver::standalone(&gpu, job(5, lattice_seeds()));
            dev.sort_from = sort_from;
            dev.run_until_done();
            let comparisons = dev.stream.clone_dtoh(&dev.bufs.comparisons).unwrap()[0];
            let cells: Vec<_> = dev
                .cells()
                .iter()
                .map(|(cm, score)| (cm.as_ref().map(tf_words), score.to_bits()))
                .collect();
            (cells, comparisons, dev.passes)
        };
        let (sorted, sorted_comparisons, passes) = solve(0);
        let (unsorted, comparisons, unsorted_passes) = solve(usize::MAX);
        assert!(passes > 2, "only {passes} passes");
        assert_eq!(passes, unsorted_passes);
        assert_eq!(sorted_comparisons, comparisons);
        assert!(sorted == unsorted, "sorting the queue changed the grid");
    }

    /// Replaying the passes as graphs changes how they are launched and nothing else: the
    /// grid, scores and comparison count come out as when every pass is launched on its
    /// own, both with the queue ordered by tile and without.
    #[test]
    fn graphs_change_nothing() {
        let Some(gpu) = gpu() else { return };
        let solve = |use_graphs, sort_from| {
            let mut dev = GpuSolver::standalone(&gpu, job(7, lattice_seeds()));
            dev.use_graphs = use_graphs;
            dev.sort_from = sort_from;
            dev.run_until_done();
            assert_eq!(dev.loaded.iter().any(|&l| l), use_graphs);
            let comparisons = dev.stream.clone_dtoh(&dev.bufs.comparisons).unwrap()[0];
            let cells: Vec<_> = dev
                .cells()
                .iter()
                .map(|(cm, score)| (cm.as_ref().map(tf_words), score.to_bits()))
                .collect();
            (cells, comparisons, dev.passes)
        };
        for sort_from in [0, usize::MAX] {
            let (direct, direct_comparisons, direct_passes) = solve(false, sort_from);
            let (graphed, comparisons, _) = solve(true, sort_from);
            assert!(direct_passes > CHUNK as u64, "only {direct_passes} passes");
            assert_eq!(direct_comparisons, comparisons);
            assert!(direct == graphed, "graphs changed the grid");
        }
    }

    /// A chunk graph left on a lane by one solver runs the next solver on that lane with
    /// the next solver's arguments: each solve on graphs left by another, of another seed
    /// and seeds, ends as it does launched pass by pass.
    #[test]
    fn a_lanes_graphs_serve_the_next_solver() {
        let Some(gpu) = gpu() else { return };
        let solve = |seed, seeds: Vec<AffineTransform>, sort_from, use_graphs| {
            let mut dev = GpuSolver::standalone(&gpu, job(seed, seeds));
            dev.sort_from = sort_from;
            dev.use_graphs = use_graphs;
            // `sort_from` 0 runs every chunk sorted, `usize::MAX` none.
            let fresh = dev.lane.as_ref().unwrap().graphs[(sort_from == 0) as usize].is_none();
            dev.run_until_done();
            let comparisons = dev.stream.clone_dtoh(&dev.bufs.comparisons).unwrap()[0];
            let cells: Vec<_> = dev
                .cells()
                .iter()
                .map(|(cm, score)| (cm.as_ref().map(tf_words), score.to_bits()))
                .collect();
            ((cells, comparisons), fresh)
        };
        for sort_from in [0, usize::MAX] {
            let (direct7, _) = solve(7, lattice_seeds(), sort_from, false);
            let (direct3, _) = solve(3, scattered_seeds(), sort_from, false);
            // One lane throughout: each solver gives it back before the next takes it.
            let (first, fresh) = solve(7, lattice_seeds(), sort_from, true);
            assert!(fresh, "the first solver on graphs builds them");
            assert!(first == direct7, "a built graph changed the grid");
            let (second, fresh) = solve(3, scattered_seeds(), sort_from, true);
            assert!(!fresh, "the second solver finds them");
            assert!(second == direct3, "a reused graph changed the grid");
            let (third, _) = solve(7, lattice_seeds(), sort_from, true);
            assert!(third == direct7, "a graph reused again changed the grid");
        }
    }

    /// Scoring by groups of `SCORE_GROUP` lanes rather than whole warps changes nothing:
    /// whole solves, one scored by groups throughout and one by warps throughout, end with
    /// the same grid, scores and comparison count.
    #[test]
    fn score_groups_change_nothing() {
        let Some(gpu) = gpu() else { return };
        let solve = |group_from| {
            let mut dev = GpuSolver::standalone(&gpu, job(9, lattice_seeds()));
            dev.state.group_from = group_from;
            dev.run_until_done();
            let comparisons = dev.stream.clone_dtoh(&dev.bufs.comparisons).unwrap()[0];
            let cells: Vec<_> = dev
                .cells()
                .iter()
                .map(|(cm, score)| (cm.as_ref().map(tf_words), score.to_bits()))
                .collect();
            (cells, comparisons, dev.passes)
        };
        let (grouped, grouped_comparisons, passes) = solve(0);
        let (warps, comparisons, _) = solve(i32::MAX);
        assert!(passes > CHUNK as u64, "only {passes} passes");
        assert_eq!(grouped_comparisons, comparisons);
        assert!(grouped == warps, "groups changed the grid");
    }

    /// A whole solve spreads the true shift as far as the CPU's does, and the same seed
    /// gives the same grid to the bit.
    #[test]
    fn a_solve_is_deterministic_and_finds_what_the_cpu_finds() {
        let Some(gpu) = gpu() else { return };
        let mut cpu = job(11, lattice_seeds()).into_cpu();
        cpu.run_until_done();
        let on_cpu = cpu.cells_for_tests();

        let solve = |seed| {
            let mut dev = GpuSolver::standalone(&gpu, job(seed, lattice_seeds()));
            dev.run_until_done();
            let comparisons = dev.stream.clone_dtoh(&dev.bufs.comparisons).unwrap()[0];
            (dev.cells(), comparisons)
        };
        let (first, comparisons) = solve(11);
        let (again, comparisons_again) = solve(11);
        let bits = |cells: &[(Option<AffineTransform>, f32)]| -> Vec<Option<[u32; 8]>> {
            cells
                .iter()
                .map(|(cm, _)| cm.as_ref().map(tf_words))
                .collect()
        };
        assert!(bits(&first) == bits(&again), "two runs of one seed differ");
        assert_eq!(comparisons, comparisons_again);
        assert!(comparisons > 0);

        let n = on_cpu.len();
        let (cpu_right, gpu_right) = (correct(&on_cpu), correct(&first));
        assert!(cpu_right * 10 > n * 9, "the CPU got {cpu_right} of {n}");
        assert!(
            gpu_right + n / 100 >= cpu_right,
            "the GPU got {gpu_right} of {n} right, the CPU {cpu_right}"
        );
    }

    /// The step of a run: both directions at once, on two streams, through the entry
    /// point the processor calls.
    #[test]
    fn both_directions_solve_side_by_side() {
        let Some(gpu) = gpu() else { return };
        let (a, b) = shifted_pair();
        let (a, b) = (Arc::new(a), Arc::new(b));
        let mirror = |cm: AffineTransform| AffineTransform {
            origin_x: cm.translate_x.round() as u16,
            origin_y: cm.translate_y.round() as u16,
            translate_x: cm.origin_x as f32,
            translate_y: cm.origin_y as f32,
            ..cm
        };
        let forward = SolveJob {
            seeds: lattice_seeds().into(),
            ..job(3, Vec::new())
        };
        let forward = SolveJob {
            photo1: a.clone(),
            photo2: b.clone(),
            ..forward
        };
        let backward = SolveJob {
            photo1: b,
            photo2: a,
            cell_size: CELL,
            radius: RADIUS,
            seed: 4,
            seeds: lattice_seeds()
                .into_iter()
                .map(mirror)
                .collect::<Vec<_>>()
                .into(),
        };
        let (f, b) = solve_pair(&gpu, forward, backward).unwrap();
        for (name, solved) in [("forward", f), ("backward", b)] {
            let coverage = solved.map.calculate_used_area();
            assert!(coverage > 0.8, "{name} covers only {coverage:.2}");
            assert!(solved.comparisons > 0);
        }
    }
}
