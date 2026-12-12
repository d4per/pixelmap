// The GPU twin of `CorrespondenceMappingAlgorithm` (correspondence_mapping_algorithm.rs):
// one pass of the relaxation as three kernels, `solve_score`, `solve_commit` and
// `solve_reproduce`, launched in that order on one stream.
//
// The CPU pass scores its queue one candidate at a time, and a cell ends it holding the
// lowest-scoring candidate it was offered that beat what it held when the pass began. The
// queue order decides only between candidates that score exactly the same. Here every
// candidate is scored at once, and the winner is picked by an `atomicMin` on the key
// `score bits << 32 | tie-break`: scores are never negative, so their bits order like
// the values, and the tie-break is a bijective hash of the candidate's identity, which is
// unique within the pass and the same from run to run. So the pass is independent of the
// order, and the solve deterministic, although the queue is compacted through an atomic
// counter in whatever order the threads arrive.
//
// `Seen`, the candidates a cell has evaluated before, is read as it stood when the pass
// began. Within a pass the CPU also drops a candidate the cell scored earlier in the same
// pass; here such a repeat is scored again and loses again. That changes the work and
// nothing else, for the reason `Seen` is sound at all.
#pragma once

#include "scoring.cuh"

typedef unsigned long long u64;

// The key of an entry that was not scored: no cell to compete for, or seen before.
#define SKIPPED 0xffffffffffffffffull

// `1.0 - REPRODUCE_GAIN` in f32, folded as the CPU folds it.
#define REPRODUCE_FACTOR (1.0f - 0.05f)

// `AffineTransform`, as `cuda/solver.rs` lays it out, plus whether it is there at all: an
// `Option<AffineTransform>` of a cell, 32 bytes.
// A seed as the host's `AffineTransform` lays it out: a `Tf` without `has`.
struct Seed {
    uint32_t origin;
    float tx, ty;
    float a11, a12, a21, a22;
};

struct Tf {
    uint32_t origin;  // x in the low 16 bits, y in the high 16
    float tx, ty;
    float a11, a12, a21, a22;
    uint32_t has;
};

// Everything one solver keeps on the device. Per cell: its transform, its score, the
// score it held when the pass began, the keys of the pass's winner and loser, the two
// `Seen` transforms (`Fixed::pad` is 1 where one is set) and the transform it last handed
// on. Per entry of the queue in flight: its key, its cell (-1 if it was skipped) and the
// shift its scoring chose.
struct State {
    Images im;
    Disc disc;
    int32_t grid_w, grid_h, cell_size;
    // The tiles `sort_scatter` orders the queue by: `tile_cells` cells on a side,
    // `tiles_w` across.
    int32_t tile_cells, tiles_w, pad;
    Tf* cells;
    float* score;
    float* start_score;
    u64* best_key;
    u64* rej_key;
    Fixed* seen_acc;
    Fixed* seen_rej;
    Tf* parents;
    const Seed* seeds;
    u64* entry_key;
    int32_t* entry_cell;
    uint8_t* entry_shift;
    // The cells that changed in the pass, `counters[2]` of them.
    int32_t* improved;
    // [0], [1]: the queue lengths, the pass reading `counters[parity]` and writing
    // `counters[parity ^ 1]`; [2]: the number of `improved` cells; [3]: whether the pass
    // reads `sorted` rather than its queue.
    uint32_t* counters;
    u64* comparisons;
    // Per tile: how many entries of the next queue descend from its cells, and, once
    // `sort_scan` has run, where its entries go in `sorted`.
    uint32_t* tile_count;
    uint32_t* tile_next;
    // The pass's queue ordered by tile, when `counters[3]` says so.
    uint32_t* sorted;
};

// The tile of cell `c`, numbered in serpentine order so that consecutive tiles are
// neighbours.
__device__ __forceinline__ uint32_t tile_of(const State& s, int32_t c) {
    const int32_t tx = (c % s.grid_w) / s.tile_cells, ty = (c / s.grid_w) / s.tile_cells;
    return (uint32_t)(ty * s.tiles_w + ((ty & 1) ? s.tiles_w - 1 - tx : tx));
}

// The queue the pass reads: its own, or the same entries ordered by tile.
__device__ __forceinline__ const uint32_t* pass_queue(const State& s, const uint32_t* q) {
    return s.counters[3] ? s.sorted : q;
}

// murmur3's finalizer: a bijection of the 32-bit words, so distinct identities get
// distinct tie-breaks.
__device__ __forceinline__ uint32_t mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

// `AffineTransform::extrapolate_mapping`, rounding as the CPU does: the intrinsics keep
// the compiler from fusing anything, whatever the flags.
__device__ __forceinline__ Tf extrapolate(const Tf& p, int32_t x, int32_t y) {
    float dx = (float)(x - (int32_t)(p.origin & 0xffff));
    float dy = (float)(y - (int32_t)(p.origin >> 16));
    Tf t = p;
    t.origin = (uint32_t)x | ((uint32_t)y << 16);
    t.tx = __fadd_rn(__fadd_rn(__fmul_rn(dx, p.a11), __fmul_rn(dy, p.a12)), p.tx);
    t.ty = __fadd_rn(__fadd_rn(__fmul_rn(dx, p.a21), __fmul_rn(dy, p.a22)), p.ty);
    return t;
}

// One row of `AffineTransform::is_scale_valid(4.0)`.
__device__ __forceinline__ bool scale_ok(float a, float b) {
    float s = __fsqrt_rn(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
    return s > 0.25f && s < 4.0f;
}

// `FixedTransform::new`. Rust's `as i32` truncates, saturates and sends NaN to 0, which
// is what `cvt.rzi.s32.f32` does too.
__device__ __forceinline__ Fixed to_fixed(const Tf& t) {
    Fixed f;
    f.origin = t.origin;
    f.step_x = __float2int_rz(__fmul_rn(t.a11, 65536.0f));
    f.step_y = __float2int_rz(__fmul_rn(t.a21, 65536.0f));
    f.col_x = __float2int_rz(__fmul_rn(t.a12, 65536.0f));
    f.col_y = __float2int_rz(__fmul_rn(t.a22, 65536.0f));
    f.base_x = (int32_t)((uint32_t)__float2int_rz(__fmul_rn(t.tx, 65536.0f)) + 0x8000u);
    f.base_y = (int32_t)((uint32_t)__float2int_rz(__fmul_rn(t.ty, 65536.0f)) + 0x8000u);
    f.pad = 1;
    return f;
}

// Whether `seen` is set and equal to `f`.
__device__ __forceinline__ bool seen_is(const Fixed& seen, const Fixed& f) {
    return seen.pad == 1 && seen.origin == f.origin && seen.step_x == f.step_x &&
           seen.step_y == f.step_y && seen.col_x == f.col_x && seen.col_y == f.col_y &&
           seen.base_x == f.base_x && seen.base_y == f.base_y;
}

// The candidate entry `i` of the pass stands for, as `resolve` gives it, its identity,
// and the cell it competes for. False for the entries `run_band` drops before it looks
// at `Seen`: out of scale, landing outside the photo, or past the grid.
//
// In the first pass the entries are the seeds themselves, identified by their index. In
// every later pass an entry is `parent cell * 4 + direction`, a child of the transform
// that cell handed on, which is its identity too.
__device__ __forceinline__ bool candidate(const State& s, const uint32_t* __restrict__ q,
                                          int32_t seeded, uint32_t i, Tf& t, uint32_t& ident,
                                          int32_t& cell) {
    if (seeded) {
        const Seed seed = s.seeds[i];
        t = Tf{seed.origin, seed.tx, seed.ty, seed.a11, seed.a12, seed.a21, seed.a22, 1};
        ident = i;
    } else {
        uint32_t e = q[i];
        ident = e;
        int32_t parent = (int32_t)(e >> 2);
        uint32_t dir = e & 3;
        int32_t gx = parent % s.grid_w + (dir == 0 ? -1 : dir == 1 ? 1 : 0);
        int32_t gy = parent / s.grid_w + (dir == 2 ? -1 : dir == 3 ? 1 : 0);
        int32_t x = gx * s.cell_size, y = gy * s.cell_size;
        const Tf p = s.parents[parent];
        t = (((uint32_t)x | ((uint32_t)y << 16)) == p.origin) ? p : extrapolate(p, x, y);
    }
    // `run_band` bounds the target by photo1's size, as it always has.
    bool valid = t.tx >= 0.0f && t.ty >= 0.0f && t.tx <= (float)s.im.w1 &&
                 t.ty <= (float)s.im.h1;
    if (!valid || !scale_ok(t.a11, t.a12) || !scale_ok(t.a21, t.a22)) return false;
    int32_t gx = (int32_t)(t.origin & 0xffff) / s.cell_size;
    int32_t gy = (int32_t)(t.origin >> 16) / s.cell_size;
    if (gx >= s.grid_w || gy >= s.grid_h) return false;
    cell = gx + gy * s.grid_w;
    return true;
}

// Pass, step 1: one warp per entry scores it and offers it to its cell. Also opens the
// pass: zeroes the next queue's length and the improved count, which the last kernel of
// the previous pass was the last to read.
extern "C" __global__ void solve_score(State s, const uint32_t* __restrict__ q, int32_t parity,
                                       int32_t seeded, uint32_t salt) {
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread == 0) {
        s.counters[parity ^ 1] = 0;
        s.counters[2] = 0;
    }
    // The tile counts were read by `sort_scan`, if at all; this pass's `solve_reproduce`
    // counts afresh.
    const uint32_t tiles = (uint32_t)(s.tiles_w * ((s.grid_h - 1) / s.tile_cells + 1));
    for (uint32_t t = thread; t < tiles; t += gridDim.x * blockDim.x) s.tile_count[t] = 0;
    q = pass_queue(s, q);
    const uint32_t n = s.counters[parity];
    const uint32_t warps = (gridDim.x * blockDim.x) >> 5;
    const bool lead = (threadIdx.x & 31) == 0;
    u64 scored = 0;
    for (uint32_t i = thread >> 5; i < n; i += warps) {
        Tf t;
        uint32_t ident;
        int32_t cell;
        u64 key = SKIPPED;
        int32_t at = -1;
        uint8_t shift = 0;
        // Every lane computes the same values, so the branches are uniform and the whole
        // warp reaches the scorer together.
        if (candidate(s, q, seeded, i, t, ident, cell)) {
            Fixed f = to_fixed(t);
            if (!seen_is(s.seen_acc[cell], f) && !seen_is(s.seen_rej[cell], f)) {
                Scored r = warp_optimize_translation(s.im, s.disc, f);
                key = ((u64)__float_as_uint(r.score) << 32) | mix32(ident ^ salt);
                at = cell;
                shift = (uint8_t)((r.dx + 1) | ((r.dy + 1) << 2));
                if (lead) {
                    // Five comparisons per candidate that could be compared at all, as
                    // `optimize_translation` counts them.
                    if (r.score != FLT_MAX) scored += 5;
                    if (r.score < s.score[cell]) atomicMin(&s.best_key[cell], key);
                    atomicMax(&s.rej_key[cell], key);
                }
            }
        }
        if (lead) {
            s.entry_key[i] = key;
            s.entry_cell[i] = at;
            s.entry_shift[i] = shift;
        }
    }
    if (lead && scored) atomicAdd(s.comparisons, scored);
}

// Pass, step 2: one thread per entry. The winner of a cell, if any, takes it; the loser
// with the highest key is the one the cell remembers rejecting. The highest key is the
// winner's only when nothing else was scored for the cell, keys being unique.
extern "C" __global__ void solve_commit(State s, const uint32_t* __restrict__ q, int32_t parity,
                                        int32_t seeded) {
    const uint32_t threads = gridDim.x * blockDim.x;
    const uint32_t n = s.counters[parity];
    q = pass_queue(s, q);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += threads) {
        const int32_t cell = s.entry_cell[i];
        if (cell < 0) continue;
        const u64 key = s.entry_key[i];
        const bool won = key == s.best_key[cell];
        if (!won && key != s.rej_key[cell]) continue;
        Tf t;
        uint32_t ident;
        int32_t same_cell;
        candidate(s, q, seeded, i, t, ident, same_cell);
        const Fixed f = to_fixed(t);
        if (won) {
            const uint32_t shift = s.entry_shift[i];
            t.tx = __fadd_rn(t.tx, (float)((int32_t)(shift & 3) - 1));
            t.ty = __fadd_rn(t.ty, (float)((int32_t)(shift >> 2) - 1));
            t.has = 1;
            s.start_score[cell] = s.score[cell];
            s.score[cell] = __uint_as_float((uint32_t)(key >> 32));
            s.cells[cell] = t;
            s.seen_acc[cell] = f;
            s.improved[atomicAdd(&s.counters[2], 1u)] = cell;
        } else {
            s.seen_rej[cell] = f;
        }
    }
}

// Pass, step 3: every cell that changed and clearly improved (`reproduces`) hands its
// transform to its neighbours, the next pass's queue; and the keys of every cell the pass
// touched are reset for the next one.
extern "C" __global__ void solve_reproduce(State s, uint32_t* __restrict__ out_q, int32_t parity) {
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t threads = gridDim.x * blockDim.x;
    const uint32_t m = s.counters[2];
    for (uint32_t j = thread; j < m; j += threads) {
        const int32_t c = s.improved[j];
        const float start = s.start_score[c];
        // `reproduces`: an empty cell always passes on what filled it.
        if (!(start == FLT_MAX || s.score[c] < __fmul_rn(start, REPRODUCE_FACTOR))) continue;
        s.parents[c] = s.cells[c];
        const int32_t gx = c % s.grid_w, gy = c / s.grid_w;
        uint32_t dirs[4];
        uint32_t k = 0;
        if (gx > 0) dirs[k++] = 0;
        if (gx < s.grid_w - 1) dirs[k++] = 1;
        if (gy > 0) dirs[k++] = 2;
        if (gy < s.grid_h - 1) dirs[k++] = 3;
        const uint32_t at = atomicAdd(&s.counters[parity ^ 1], k);
        for (uint32_t d = 0; d < k; ++d) out_q[at + d] = (uint32_t)c * 4 + dirs[d];
        atomicAdd(&s.tile_count[tile_of(s, c)], k);
    }
    if (thread == 0) s.counters[3] = 0;
    const uint32_t n = s.counters[parity];
    for (uint32_t i = thread; i < n; i += threads) {
        const int32_t cell = s.entry_cell[i];
        if (cell >= 0) {
            s.best_key[cell] = SKIPPED;
            s.rej_key[cell] = 0;
        }
    }
}

// Opens a solve: every cell empty, unseen and unclaimed, the seeds queued for the first
// pass and nothing counted. The other buffers are written before they are read.
extern "C" __global__ void solve_init(State s, uint32_t seeds) {
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t threads = gridDim.x * blockDim.x;
    const uint32_t n = (uint32_t)(s.grid_w * s.grid_h);
    const Tf empty = {};
    const Fixed unseen = {};
    for (uint32_t c = thread; c < n; c += threads) {
        s.cells[c] = empty;
        s.score[c] = FLT_MAX;
        s.best_key[c] = SKIPPED;
        s.rej_key[c] = 0;
        s.seen_acc[c] = unseen;
        s.seen_rej[c] = unseen;
    }
    if (thread == 0) {
        s.counters[0] = seeds;
        s.counters[1] = 0;
        s.counters[2] = 0;
        s.counters[3] = 0;
        *s.comparisons = 0;
    }
}

// Orders a pass's queue by the tile of each entry's parent cell, before `solve_score`:
// the device's `order_queue_by_tile`. The warps in flight then score neighbouring cells,
// whose discs overlap, so their reads hit the cache: the scorer takes a quarter less time
// on a long queue. A pass's outcome does not depend on the order of its queue (keys are
// order-free, parents are kept per cell, `Seen` is read as the pass found it), so this
// changes nothing else. `solve_reproduce` counts each tile's entries as it queues them,
// `solve_score` clears the counts, and the host runs the two kernels below only for
// long queues, where they pay.

#define SORT_THREADS 1024

// One block: where each tile's entries start in `sorted`, an exclusive prefix sum of
// `tile_count`; and the pass told to read `sorted`.
extern "C" __global__ void __launch_bounds__(SORT_THREADS) sort_scan(State s) {
    __shared__ uint32_t warp_totals[SORT_THREADS / 32];
    __shared__ uint32_t carry;
    const uint32_t tiles = (uint32_t)(s.tiles_w * ((s.grid_h - 1) / s.tile_cells + 1));
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (uint32_t first = 0; first < tiles; first += SORT_THREADS) {
        const uint32_t t = first + threadIdx.x;
        const uint32_t v = t < tiles ? s.tile_count[t] : 0;
        uint32_t inc = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t up = __shfl_up_sync(FULL_MASK, inc, o);
            if (lane >= o) inc += up;
        }
        if (lane == 31) warp_totals[warp] = inc;
        __syncthreads();
        if (warp == 0) {
            uint32_t w = warp_totals[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t up = __shfl_up_sync(FULL_MASK, w, o);
                if (lane >= o) w += up;
            }
            warp_totals[lane] = w;
        }
        __syncthreads();
        const uint32_t before = carry + (warp > 0 ? warp_totals[warp - 1] : 0) + inc - v;
        if (t < tiles) s.tile_next[t] = before;
        __syncthreads();
        if (threadIdx.x == 0) carry += warp_totals[SORT_THREADS / 32 - 1];
        __syncthreads();
    }
    if (threadIdx.x == 0) s.counters[3] = 1;
}

// Every entry of the pass's queue `q` to its tile's next slot in `sorted`.
extern "C" __global__ void sort_scatter(State s, const uint32_t* __restrict__ q, int32_t parity) {
    const uint32_t n = s.counters[parity];
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t e = q[i];
        s.sorted[atomicAdd(&s.tile_next[tile_of(s, (int32_t)(e >> 2))], 1u)] = e;
    }
}

// Every cell's mapped position as `DensePhotoMap` stores it, row by row: x then y, or
// two NaNs for a cell nothing filled. A cell's index is its origin's, so this is the map
// the host would build from `cells`, without bringing the transforms over.
extern "C" __global__ void solve_export(State s, float* __restrict__ out) {
    const uint32_t n = (uint32_t)(s.grid_w * s.grid_h);
    const float nan = __int_as_float(0x7fc00000);  // Rust's `f32::NAN`
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const Tf t = s.cells[c];
        out[2 * c] = t.has ? t.tx : nan;
        out[2 * c + 1] = t.has ? t.ty : nan;
    }
}
