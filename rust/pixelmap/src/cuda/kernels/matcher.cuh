// The GPU twin of the feature matcher: `DescriptorRows` (circular_feature_grid.rs) and
// `KdTree::nearest` (kdtree.rs).
//
// The descriptor keys come out exactly as the CPU's: the disc sums are integers, and the
// finish is a handful of IEEE f32 operations written with intrinsics so the compiler can
// fuse none of them. Only `total_angle` may differ, by an ulp or two, because the
// device's `atan2f` is not the host's; it feeds nothing but the seeds' rotation.
//
// The search is exact too, and exact search has one answer, whatever order it visits the
// tree in: the nearest point, the lowest id among equals. So the device finds the very
// point the CPU finds.
#pragma once

#include <climits>
#include <cstdint>

#include "solver.cuh"  // `Seed`

typedef unsigned long long u64;

// `Point` of kdtree.rs: the 6-D key and the id of the descriptor it came from, 16 bytes,
// loaded as one vector.
struct __align__(16) KeyPoint {
    int16_t v[6];
    uint32_t id;
};

// Descriptor tiles: one thread per centre, a block of TILE_W x TILE_H centres.
#define TILE_W 32
#define TILE_H 8
// The largest disc radius the tile is sized for; the matcher uses 10.
#define MAX_DESC_RADIUS 12

// `finish_descriptor`, from the disc sums. Writes the key and the angle.
__device__ __forceinline__ void finish_descriptor(const int32_t s[3], const int32_t wx[3],
                                                  const int32_t wy[3], int16_t key[6],
                                                  float& angle) {
    float inv[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) inv[c] = s[c] == 0 ? 0.0f : __fdiv_rn(1.0f, (float)s[c]);
    float cx[3], cy[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        cx[c] = __fmul_rn((float)wx[c], inv[c]);
        cy[c] = __fmul_rn((float)wy[c], inv[c]);
    }
    const int32_t sum_all = s[0] + s[1] + s[2];
    const float ia = sum_all == 0 ? 0.0f : __fdiv_rn(1.0f, (float)sum_all);
    const float tx = __fmul_rn((float)(wx[0] + wx[1] + wx[2]), ia);
    const float ty = __fmul_rn((float)(wy[0] + wy[1] + wy[2]), ia);
    const float tr = __fsqrt_rn(__fadd_rn(__fmul_rn(tx, tx), __fmul_rn(ty, ty)));
    angle = sum_all == 0 ? 0.0f : atan2f(ty, tx);
    float c = 1.0f, sn = 0.0f;
    if (tr != 0.0f) {
        c = __fdiv_rn(tx, tr);
        sn = __fdiv_rn(ty, tr);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float ax = __fadd_rn(__fmul_rn(cx[k], c), __fmul_rn(cy[k], sn));
        float ay = __fsub_rn(__fmul_rn(cy[k], c), __fmul_rn(cx[k], sn));
        // `f32::round(v * 100.0) as i16`: half away from zero, then saturated; NaN is 0.
        float qx = roundf(__fmul_rn(ax, 100.0f)), qy = roundf(__fmul_rn(ay, 100.0f));
        key[2 * k] = (int16_t)max(-32768, min(32767, __float2int_rz(qx)));
        key[2 * k + 1] = (int16_t)max(-32768, min(32767, __float2int_rz(qy)));
    }
}

// The descriptor of every pixel of a `w` x `h` RGBA photo, over discs whose row `dy`
// reaches `half[dy + radius]` pixels either side; the disc wraps around the photo's edges.
// Writes `points[i]` (key and id `i`) and `angles[i]` for pixel `i = y * w + x`.
extern "C" __global__ void describe(const uint32_t* __restrict__ photo, int32_t w, int32_t h,
                                    int32_t radius, const int32_t* __restrict__ half,
                                    KeyPoint* __restrict__ points, float* __restrict__ angles) {
    constexpr int SW = TILE_W + 2 * MAX_DESC_RADIUS, SH = TILE_H + 2 * MAX_DESC_RADIUS;
    __shared__ uint32_t tile[SH][SW];
    __shared__ int32_t half_s[2 * MAX_DESC_RADIUS + 1];
    const int32_t x0 = blockIdx.x * TILE_W, y0 = blockIdx.y * TILE_H;
    const int32_t tw = TILE_W + 2 * radius, th = TILE_H + 2 * radius;
    const int32_t t = threadIdx.y * TILE_W + threadIdx.x;
    // The tile and its apron, read at the wrapped positions.
    for (int32_t i = t; i < tw * th; i += TILE_W * TILE_H) {
        const int32_t ty = i / tw, tx = i % tw;
        int32_t px = (x0 - radius + tx) % w, py = (y0 - radius + ty) % h;
        if (px < 0) px += w;
        if (py < 0) py += h;
        tile[ty][tx] = photo[py * w + px];
    }
    if (t <= 2 * radius) half_s[t] = half[t];
    __syncthreads();

    const int32_t x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    int32_t s[3] = {0, 0, 0}, wx[3] = {0, 0, 0}, wy[3] = {0, 0, 0};
    for (int32_t dy = -radius; dy <= radius; ++dy) {
        const int32_t hw = half_s[dy + radius];
        const uint32_t* row = &tile[threadIdx.y + radius + dy][threadIdx.x + radius];
        for (int32_t dx = -hw; dx <= hw; ++dx) {
            const uint32_t p = row[dx];
            const int32_t v[3] = {(int32_t)(p & 0xff), (int32_t)((p >> 8) & 0xff),
                                  (int32_t)((p >> 16) & 0xff)};
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                s[c] += v[c];
                wx[c] += dx * v[c];
                wy[c] += dy * v[c];
            }
        }
    }
    KeyPoint out;
    float angle;
    finish_descriptor(s, wx, wy, out.v, angle);
    const int32_t i = y * w + x;
    out.id = (uint32_t)i;
    points[i] = out;
    angles[i] = angle;
}

// --- The kd-tree search -----------------------------------------------------------------

#define LEAF_SIZE 24
// Every level of a descent defers at most one far side, and a deferred side is popped
// before anything deferred above it, so the stack never holds more than the tree is
// deep: at most 32 levels for a u32 count of points.
#define MAX_STACK 33

// `project` of kdtree.rs: the key along split direction `axis`.
__device__ __forceinline__ int32_t project(int axis, const int16_t v[6]) {
    switch (axis) {
        case 0: return v[0] + v[2] + v[4];
        case 1: return v[0] - v[2];
        case 2: return v[0] + v[2] - 2 * v[4];
        case 3: return v[1];
        case 4: return v[3];
        default: return v[5];
    }
}

// `WEIGHT` of kdtree.rs.
__device__ __forceinline__ u64 weight(int axis) {
    return axis == 0 ? 2 : axis == 1 ? 3 : axis == 2 ? 1 : 6;
}

__device__ __forceinline__ u64 distance_squared(const int16_t a[6], const int16_t b[6]) {
    u64 sum = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int64_t d = (int64_t)a[k] - (int64_t)b[k];
        sum += (u64)(d * d);
    }
    return sum;
}

__device__ __forceinline__ KeyPoint load_point(const KeyPoint* __restrict__ points, uint32_t i) {
    const int4 raw = __ldg(reinterpret_cast<const int4*>(points) + i);
    KeyPoint p;
    *reinterpret_cast<int4*>(&p) = raw;
    return p;
}

// `consider` of kdtree.rs.
__device__ __forceinline__ void consider(u64& best_d, uint32_t& best_id, const KeyPoint& p,
                                         u64 d) {
    if (d < best_d || (d == best_d && p.id < best_id)) {
        best_d = d;
        best_id = p.id;
    }
}

// A subtree still to search: the points `lo..hi` and how far its box lies from the query,
// as `Search::descend` takes them, with the box's offsets along every axis.
struct Pending {
    uint32_t lo, hi;
    u64 box_distance;
    int32_t offsets[6];
};

// `best * 6`, saturating: the prune's bound in the units of a box distance.
__device__ __forceinline__ u64 bound(u64 best_d) { return best_d > ~0ull / 6 ? ~0ull : best_d * 6; }

// Whether `(d, id)` beats `(best_d, best_id)`: `consider`'s order.
__device__ __forceinline__ bool beats(u64 d, uint32_t id, u64 best_d, uint32_t best_id) {
    return d < best_d || (d == best_d && id < best_id);
}

// `KdTree::nearest` of `query` among `points[0..n]` in tree order, `axes[i]` the split
// axis of the node whose pivot is `points[i]`, by a whole warp: every lane gets the
// nearest point's id. `stack` is the warp's own, in shared memory.
//
// The lanes descend together, so the control flow is the warp's, not each thread's, and
// split every scanned subtree between them: a subtree of up to `leaf` points (at least
// the tree's `LEAF_SIZE`) is scanned rather than descended, 32 points to a load.
__device__ uint32_t warp_nearest(const KeyPoint* __restrict__ points,
                                 const uint8_t* __restrict__ axes, uint32_t n, uint32_t leaf,
                                 const int16_t query[6], Pending* stack) {
    const uint32_t lane = threadIdx.x & 31;
    int32_t projected[6];
#pragma unroll
    for (int a = 0; a < 6; ++a) projected[a] = project(a, query);
    u64 best_d = ~0ull;
    uint32_t best_id = 0xffffffffu;

    int top = 0;
    if (lane == 0) stack[0] = Pending{0, n, 0, {0, 0, 0, 0, 0, 0}};
    top = 1;
    __syncwarp();
    while (top > 0) {
        const Pending e = stack[--top];
        __syncwarp();
        // The prune `descend` applies to a far side once its near side is done, which is
        // just when it comes off the stack. `<=`: an exact tie must be explored.
        if (e.box_distance > bound(best_d)) continue;
        uint32_t lo = e.lo, hi = e.hi;
        while (true) {
            const uint32_t len = hi - lo;
            if (len <= leaf) {
                u64 d = ~0ull;
                uint32_t id = 0xffffffffu;
                for (uint32_t i = lo + lane; i < hi; i += 32) {
                    const KeyPoint p = load_point(points, i);
                    const u64 pd = distance_squared(query, p.v);
                    if (beats(pd, p.id, d, id)) {
                        d = pd;
                        id = p.id;
                    }
                }
                // Reduce only when some lane has something better than the warp's best.
                if (__any_sync(FULL_MASK, beats(d, id, best_d, best_id))) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const u64 od = __shfl_xor_sync(FULL_MASK, d, o);
                        const uint32_t oid = __shfl_xor_sync(FULL_MASK, id, o);
                        if (beats(od, oid, d, id)) {
                            d = od;
                            id = oid;
                        }
                    }
                    if (beats(d, id, best_d, best_id)) {
                        best_d = d;
                        best_id = id;
                    }
                }
                break;
            }
            const uint32_t middle = lo + len / 2;
            const KeyPoint pivot = load_point(points, middle);
            const u64 pd = distance_squared(query, pivot.v);
            if (beats(pd, pivot.id, best_d, best_id)) {
                best_d = pd;
                best_id = pivot.id;
            }
            const int axis = __ldg(&axes[middle]);
            const int32_t delta = projected[axis] - project(axis, pivot.v);
            const int64_t old = e.offsets[axis];
            const u64 w = weight(axis);
            const u64 far_distance = e.box_distance - w * (u64)(old * old) +
                                     w * (u64)((int64_t)delta * (int64_t)delta);
            // Defer the far side, descend the near one now. `best` only ever shrinks, so a
            // far side the prune would drop now it would drop when popped too.
            if (far_distance <= bound(best_d)) {
                if (lane == 0) {
                    Pending far = e;
                    far.box_distance = far_distance;
                    far.offsets[axis] = delta;
                    if (delta <= 0) {
                        far.lo = middle + 1;
                        far.hi = hi;
                    } else {
                        far.lo = lo;
                        far.hi = middle;
                    }
                    stack[top] = far;
                }
                ++top;
                __syncwarp();
            }
            if (delta <= 0) {
                hi = middle;
            } else {
                lo = middle + 1;
            }
        }
    }
    return best_id;
}

// Warps per block of `match_queries`, each with its own search stack in shared memory.
#define QUERY_WARPS 4

// For every `stride`-th pixel of photo 2 (flat index `0, stride, 2 * stride, ...`, as
// `match_photos` visits them), the nearest descriptor of photo 1 in the tree: its id, and
// the angle between the two. One warp per query; see `warp_nearest`.
extern "C" __global__ void __launch_bounds__(32 * QUERY_WARPS)
    match_queries(const KeyPoint* __restrict__ tree, const uint8_t* __restrict__ axes,
                  uint32_t n, uint32_t leaf, const KeyPoint* __restrict__ queries,
                  const float* __restrict__ angles2, const float* __restrict__ angles1,
                  uint32_t count, uint32_t stride, uint32_t* __restrict__ ids,
                  float* __restrict__ angle_delta) {
    __shared__ Pending stacks[QUERY_WARPS][MAX_STACK];
    Pending* stack = stacks[threadIdx.x >> 5];
    const uint32_t warps = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; q < count; q += warps) {
        const uint32_t at = q * stride;
        const KeyPoint query = load_point(queries, at);
        const uint32_t id = warp_nearest(tree, axes, n, leaf, query.v, stack);
        if ((threadIdx.x & 31) == 0) {
            ids[q] = id;
            angle_delta[q] = __fsub_rn(__ldg(&angles1[id]), __ldg(&angles2[at]));
        }
    }
}

// `seeds::from_match`: the seed of a match from `(x1, y1)` to `(x2, y2)`, rotated by
// `angle`, snapped to the node of the `cell` grid at or above-left of `(x1, y1)`.
//
// The sine and cosine are computed in double and rounded once, so they are correctly
// rounded. The host's `f32::sin` and `f32::cos` are not always: about one angle in a
// hundred comes out an ulp apart, and which ones depends on the host's CPU. The rest is
// `extrapolate_mapping`, rounded as the CPU rounds it.
__device__ __forceinline__ Seed seed_from_match(uint32_t x1, uint32_t y1, float x2, float y2,
                                                float angle, uint32_t cell) {
    const float s = (float)sin((double)angle);
    const float c = (float)cos((double)angle);
    const uint32_t sx = x1 / cell * cell, sy = y1 / cell * cell;
    const float dx = (float)((int32_t)sx - (int32_t)x1);
    const float dy = (float)((int32_t)sy - (int32_t)y1);
    Seed seed;
    seed.origin = sx | (sy << 16);
    seed.tx = __fadd_rn(__fadd_rn(__fmul_rn(dx, c), __fmul_rn(dy, -s)), x2);
    seed.ty = __fadd_rn(__fadd_rn(__fmul_rn(dx, s), __fmul_rn(dy, c)), y2);
    seed.a11 = c;
    seed.a12 = -s;
    seed.a21 = s;
    seed.a22 = c;
    return seed;
}

// The init solves' seeds from `match_queries`' results, as `PixelMapProcessor::init`
// makes them from the matches: for query `q`, at pixel `q * stride` of photo 2 and
// matched to pixel `ids[q]` of photo 1, the forward seed from photo 1 to photo 2 and the
// backward one from photo 2 to photo 1, on grids of `cell`.
extern "C" __global__ void match_seeds(const uint32_t* __restrict__ ids,
                                       const float* __restrict__ deltas, uint32_t count,
                                       uint32_t stride, uint32_t w1, uint32_t w2, uint32_t cell,
                                       Seed* __restrict__ forward, Seed* __restrict__ backward) {
    const uint32_t threads = gridDim.x * blockDim.x;
    for (uint32_t q = blockIdx.x * blockDim.x + threadIdx.x; q < count; q += threads) {
        const uint32_t id = ids[q], at = q * stride;
        const uint32_t x1 = id % w1, y1 = id / w1, x2 = at % w2, y2 = at / w2;
        const float delta = deltas[q];
        forward[q] = seed_from_match(x1, y1, (float)x2, (float)y2, -delta, cell);
        backward[q] = seed_from_match(x2, y2, (float)x1, (float)y1, delta, cell);
    }
}

// --- Dropping duplicate keys --------------------------------------------------------------
//
// `dedup_keys` of kdtree.rs keeps the lowest id of every distinct key; the others can
// never be a search's answer. Here a hash table on the keys finds that id, and a prefix
// sum over "is the lowest id of its key" compacts the survivors in id order, so the result
// does not depend on how the threads raced.

// Slots hold `id + 1`, so that a zeroed table is an empty one.
#define EMPTY_SLOT 0u

__device__ __forceinline__ bool same_key(const KeyPoint& a, const KeyPoint& b) {
    const uint32_t* x = reinterpret_cast<const uint32_t*>(&a);
    const uint32_t* y = reinterpret_cast<const uint32_t*>(&b);
    return x[0] == y[0] && x[1] == y[1] && x[2] == y[2];
}

__device__ __forceinline__ uint32_t key_hash(const KeyPoint& p) {
    const uint32_t* x = reinterpret_cast<const uint32_t*>(&p);
    return mix32(x[0] ^ mix32(x[1] ^ mix32(x[2] + 0x9e3779b9u)));
}

// The slot holding `p`'s key, inserting it if no point with that key has been yet. A slot
// only ever holds ids of one key, so `atomicMin` leaves it with that key's lowest id.
__device__ __forceinline__ uint32_t find_slot(const KeyPoint* __restrict__ points,
                                              uint32_t* __restrict__ table, uint32_t mask,
                                              const KeyPoint& p, bool insert) {
    uint32_t slot = key_hash(p) & mask;
    while (true) {
        uint32_t held = table[slot];
        if (held == EMPTY_SLOT) {
            if (!insert) return slot;
            held = atomicCAS(&table[slot], EMPTY_SLOT, p.id + 1);
            if (held == EMPTY_SLOT) return slot;
        }
        if (same_key(load_point(points, held - 1), p)) {
            if (insert) atomicMin(&table[slot], p.id + 1);
            return slot;
        }
        slot = (slot + 1) & mask;
    }
}

// Enters every point's key into `table` (a power of two of slots, `mask + 1`, more than
// `n`, all `EMPTY_SLOT`), with the lowest id that has it. `points[i].id` is `i`.
extern "C" __global__ void dedup_insert(const KeyPoint* __restrict__ points, uint32_t n,
                                        uint32_t* __restrict__ table, uint32_t mask) {
    const uint32_t threads = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += threads)
        find_slot(points, table, mask, load_point(points, i), true);
}

// `keep[i]`: whether point `i` is the lowest id of its key.
extern "C" __global__ void dedup_flag(const KeyPoint* __restrict__ points, uint32_t n,
                                      const uint32_t* __restrict__ table, uint32_t mask,
                                      uint32_t* __restrict__ keep) {
    const uint32_t threads = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += threads) {
        const KeyPoint p = load_point(points, i);
        uint32_t slot = key_hash(p) & mask;
        while (!same_key(load_point(points, table[slot] - 1), p)) slot = (slot + 1) & mask;
        keep[i] = table[slot] == i + 1;
    }
}

// Copies the kept points to `out[at[i]]`, `at` the exclusive prefix sum of `keep`.
extern "C" __global__ void dedup_scatter(const KeyPoint* __restrict__ points, uint32_t n,
                                         const uint32_t* __restrict__ keep,
                                         const uint32_t* __restrict__ at,
                                         KeyPoint* __restrict__ out) {
    const uint32_t threads = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += threads)
        if (keep[i]) out[at[i]] = load_point(points, i);
}

// --- Prefix sums ---------------------------------------------------------------------------

#define SCAN_THREADS 256
#define SCAN_PER_THREAD 4
#define SCAN_BLOCK (SCAN_THREADS * SCAN_PER_THREAD)

// The exclusive prefix sum of each block of `SCAN_BLOCK` values of `in`, into `out`, and
// each block's total into `sums[block]`. The host scans `sums` the same way and adds it
// back with `scan_add`.
extern "C" __global__ void __launch_bounds__(SCAN_THREADS)
    scan_block(const uint32_t* __restrict__ in, uint32_t n, uint32_t* __restrict__ out,
               uint32_t* __restrict__ sums) {
    __shared__ uint32_t warp_totals[SCAN_THREADS / 32];
    const uint32_t base = blockIdx.x * SCAN_BLOCK + threadIdx.x * SCAN_PER_THREAD;
    uint32_t v[SCAN_PER_THREAD];
    uint32_t own = 0;
#pragma unroll
    for (int k = 0; k < SCAN_PER_THREAD; ++k) {
        v[k] = base + k < n ? in[base + k] : 0;
        own += v[k];
    }
    // Inclusive scan of the threads' totals: within each warp, then across the warps.
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t inc = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(FULL_MASK, inc, o);
        if (lane >= o) inc += up;
    }
    if (lane == 31) warp_totals[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t t = lane < SCAN_THREADS / 32 ? warp_totals[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t up = __shfl_up_sync(FULL_MASK, t, o);
            if (lane >= o) t += up;
        }
        if (lane < SCAN_THREADS / 32) warp_totals[lane] = t;
    }
    __syncthreads();
    uint32_t run = inc - own + (warp > 0 ? warp_totals[warp - 1] : 0);
#pragma unroll
    for (int k = 0; k < SCAN_PER_THREAD; ++k) {
        if (base + k < n) out[base + k] = run;
        run += v[k];
    }
    if (threadIdx.x == SCAN_THREADS - 1) sums[blockIdx.x] = run;
}

// Adds each block's offset, `offsets[block]`, to its values of `out`.
extern "C" __global__ void scan_add(uint32_t* __restrict__ out, uint32_t n,
                                    const uint32_t* __restrict__ offsets) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += offsets[i / SCAN_BLOCK];
}

// --- Building the tree -----------------------------------------------------------------------
//
// The tree `KdTree::build` makes, in its layout: within every subtree `lo..lo + len` of
// more than `leaf` points, the point at `lo + len / 2` is the median along the node's
// axis, `axes[lo + len / 2]`, with points no greater before it and no smaller after. The
// search is exact on any such tree, so the device needs neither the CPU's axes nor its
// order among equals, only the layout: the answers are the CPU tree's.
//
// The top levels, subtrees of more than `BOTTOM` points, are built a level at a time,
// all of a level's subtrees together: `build_axis` picks each one's axis, two rounds of
// `build_histogram` and `build_select` find its median by radix selection, and
// `build_count`, `build_scatter` and `build_copy` partition it around the median, stably,
// in chunks of at most `CHUNK` points. `build_bottom` then finishes each subtree of up
// to `BOTTOM` points in a block's shared memory.

// `project` plus this is in `0..1 << 18`: the projections lie within `+-2^17`.
#define BUILD_BIAS (1 << 17)
#define DIGIT_BITS 9
#define BINS (1 << DIGIT_BITS)
#define CHUNK 2048
#define BOTTOM 1024
// Subtrees `build_bottom` may have to split at once: each holds more than `leaf >= 24`
// of `BOTTOM` points.
#define MAX_LIVE 48

// A subtree being split: points `lo..lo + len`, and its chunks, `chunk_first..` on.
struct Segment {
    uint32_t lo, len, chunk_first, chunk_count;
};

// Points `lo..hi` of subtree `segment` of the level.
struct Chunk {
    uint32_t segment, lo, hi, pad;
};

// A subtree's median search: its axis, the rank `k` still sought among the points whose
// high digit is `prefix`, how many points lie below those, and once found, the median
// and how many points equal it.
struct Select {
    uint32_t axis, k, prefix, less, equal, median;
};

__device__ __forceinline__ uint32_t biased(int axis, const int16_t v[6]) {
    return (uint32_t)(project(axis, v) + BUILD_BIAS);
}

// The axis along which `count` points spread widest, given each axis's extent, in the
// units `split_axis` of kdtree.rs judges them: ties go to the lower axis.
__device__ __forceinline__ int widest(const int* lo, const int* hi) {
    int best = 0;
    u64 best_spread = 0;
    for (int a = 0; a < 6; ++a) {
        const u64 spread = (u64)(int64_t)(hi[a] - lo[a]);
        const u64 weighted = spread * spread * weight(a);
        if (a == 0 || weighted > best_spread) {
            best = a;
            best_spread = weighted;
        }
    }
    return best;
}

// Block `s`: subtree `segs[s]`'s axis, judged on 256 of its points as `split_axis` does,
// into `sel[s]` and `axes`, and its histogram cleared.
extern "C" __global__ void __launch_bounds__(256)
    build_axis(const KeyPoint* __restrict__ points, const Segment* __restrict__ segs,
               Select* __restrict__ sel, uint32_t* __restrict__ hist,
               uint8_t* __restrict__ axes) {
    __shared__ int lo[6], hi[6];
    const Segment s = segs[blockIdx.x];
    if (threadIdx.x < 6) {
        lo[threadIdx.x] = INT_MAX;
        hi[threadIdx.x] = INT_MIN;
    }
    for (uint32_t i = threadIdx.x; i < BINS; i += blockDim.x) hist[blockIdx.x * BINS + i] = 0;
    __syncthreads();
    const uint32_t step = max(s.len / 256, 1u);
    const uint32_t i = threadIdx.x * step;
    if (i < s.len) {
        const KeyPoint p = load_point(points, s.lo + i);
#pragma unroll
        for (int a = 0; a < 6; ++a) {
            atomicMin(&lo[a], project(a, p.v));
            atomicMax(&hi[a], project(a, p.v));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int axis = widest(lo, hi);
        sel[blockIdx.x] = Select{(uint32_t)axis, s.len / 2, 0, 0, 0, 0};
        axes[s.lo + s.len / 2] = (uint8_t)axis;
    }
}

// Block `c`: chunk `c`'s points, by their high digit (`round` 0) or, among those whose
// high digit is the median's, by their low one (`round` 1), into its subtree's histogram.
extern "C" __global__ void __launch_bounds__(256)
    build_histogram(const KeyPoint* __restrict__ points, const Chunk* __restrict__ chunks,
                    const Select* __restrict__ sel, uint32_t* __restrict__ hist,
                    uint32_t round) {
    __shared__ uint32_t h[BINS];
    for (uint32_t i = threadIdx.x; i < BINS; i += blockDim.x) h[i] = 0;
    __syncthreads();
    const Chunk c = chunks[blockIdx.x];
    const Select st = sel[c.segment];
    for (uint32_t i = c.lo + threadIdx.x; i < c.hi; i += blockDim.x) {
        const uint32_t v = biased(st.axis, load_point(points, i).v);
        if (round == 0) {
            atomicAdd(&h[v >> DIGIT_BITS], 1u);
        } else if ((v >> DIGIT_BITS) == st.prefix) {
            atomicAdd(&h[v & (BINS - 1)], 1u);
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < BINS; i += blockDim.x)
        if (h[i]) atomicAdd(&hist[c.segment * BINS + i], h[i]);
}

// A warp per subtree: the digit of round `round` its median has, from its histogram,
// which it clears for the next round.
extern "C" __global__ void __launch_bounds__(32)
    build_select(Select* __restrict__ sel, uint32_t* __restrict__ hist, uint32_t round) {
    const uint32_t lane = threadIdx.x;
    uint32_t* h = hist + blockIdx.x * BINS;
    const uint32_t per = BINS / 32;
    uint32_t local[BINS / 32];
    uint32_t sum = 0;
#pragma unroll
    for (uint32_t j = 0; j < per; ++j) {
        local[j] = h[lane * per + j];
        sum += local[j];
    }
    uint32_t inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(FULL_MASK, inc, o);
        if (lane >= o) inc += up;
    }
#pragma unroll
    for (uint32_t j = 0; j < per; ++j) h[lane * per + j] = 0;
    Select st = sel[blockIdx.x];
    uint32_t below = inc - sum;
    if (below <= st.k && st.k < inc) {
        // Exactly one lane's bins hold rank `k`.
        uint32_t digit = lane * per, found = 0;
        for (uint32_t j = 0; j < per; ++j, ++digit) {
            found = local[j];
            if (st.k < below + found) break;
            below += found;
        }
        st.less += below;
        st.k -= below;
        if (round == 0) {
            st.prefix = digit;
        } else {
            st.equal = found;
            st.median = (st.prefix << DIGIT_BITS) | digit;
        }
        sel[blockIdx.x] = st;
    }
}

// Block `c`: how many of chunk `c`'s points lie below its subtree's median, and how many
// equal it, into `counts[2c]` and `counts[2c + 1]`.
extern "C" __global__ void __launch_bounds__(256)
    build_count(const KeyPoint* __restrict__ points, const Chunk* __restrict__ chunks,
                const Select* __restrict__ sel, uint32_t* __restrict__ counts) {
    __shared__ uint32_t warp_less[8], warp_equal[8];
    const Chunk c = chunks[blockIdx.x];
    const Select st = sel[c.segment];
    uint32_t less = 0, equal = 0;
    for (uint32_t i = c.lo + threadIdx.x; i < c.hi; i += blockDim.x) {
        const uint32_t v = biased(st.axis, load_point(points, i).v);
        less += v < st.median;
        equal += v == st.median;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        less += __shfl_xor_sync(FULL_MASK, less, o);
        equal += __shfl_xor_sync(FULL_MASK, equal, o);
    }
    if ((threadIdx.x & 31) == 0) {
        warp_less[threadIdx.x >> 5] = less;
        warp_equal[threadIdx.x >> 5] = equal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        less = equal = 0;
        for (int w = 0; w < 8; ++w) {
            less += warp_less[w];
            equal += warp_equal[w];
        }
        counts[2 * blockIdx.x] = less;
        counts[2 * blockIdx.x + 1] = equal;
    }
}

// Block `c`: chunk `c`'s points into `out`, partitioned around their subtree's median:
// the points below it first, then those equal, then those above, each class in the
// order the chunks and the points within them come. The median lands at `lo + len / 2`.
extern "C" __global__ void __launch_bounds__(256)
    build_scatter(const KeyPoint* __restrict__ points, KeyPoint* __restrict__ out,
                  const Segment* __restrict__ segs, const Chunk* __restrict__ chunks,
                  const Select* __restrict__ sel, const uint32_t* __restrict__ counts) {
    __shared__ uint32_t warp_count[8][3];
    __shared__ uint32_t base[3];
    const Chunk c = chunks[blockIdx.x];
    const Segment s = segs[c.segment];
    const Select st = sel[c.segment];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    // Where this chunk's points of each class start: after the earlier chunks' ones.
    uint32_t before[3] = {0, 0, 0};
    for (uint32_t j = s.chunk_first + threadIdx.x; j < blockIdx.x; j += blockDim.x) {
        const uint32_t l = counts[2 * j], e = counts[2 * j + 1];
        before[0] += l;
        before[1] += e;
        before[2] += chunks[j].hi - chunks[j].lo - l - e;
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) before[k] += __shfl_xor_sync(FULL_MASK, before[k], o);
        if (lane == 0) warp_count[warp][k] = before[k];
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        uint32_t total = 0;
        for (int w = 0; w < 8; ++w) total += warp_count[w][threadIdx.x];
        const uint32_t start[3] = {s.lo, s.lo + st.less, s.lo + st.less + st.equal};
        base[threadIdx.x] = start[threadIdx.x] + total;
    }
    __syncthreads();
    uint32_t at[3] = {base[0], base[1], base[2]};
    const uint32_t lower = (1u << lane) - 1;

    for (uint32_t first = c.lo; first < c.hi; first += blockDim.x) {
        const uint32_t i = first + threadIdx.x;
        int cls = 3;
        KeyPoint p;
        if (i < c.hi) {
            p = load_point(points, i);
            const uint32_t v = biased(st.axis, p.v);
            cls = v < st.median ? 0 : v == st.median ? 1 : 2;
        }
        uint32_t rank = 0;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const uint32_t m = __ballot_sync(FULL_MASK, cls == k);
            if (cls == k) rank = __popc(m & lower);
            if (lane == 0) warp_count[warp][k] = __popc(m);
        }
        __syncthreads();
        uint32_t offset = 0, total[3] = {0, 0, 0};
        for (uint32_t w = 0; w < 8; ++w) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (w < warp && k == cls) offset += warp_count[w][k];
                total[k] += warp_count[w][k];
            }
        }
        if (cls < 3) out[at[cls] + offset + rank] = p;
#pragma unroll
        for (int k = 0; k < 3; ++k) at[k] += total[k];
        __syncthreads();
    }
}

// Block `c`: chunk `c`'s points back from `from`.
extern "C" __global__ void __launch_bounds__(256)
    build_copy(KeyPoint* __restrict__ points, const KeyPoint* __restrict__ from,
               const Chunk* __restrict__ chunks) {
    const Chunk c = chunks[blockIdx.x];
    for (uint32_t i = c.lo + threadIdx.x; i < c.hi; i += blockDim.x) points[i] = from[i];
}

// Block `b`: the whole subtree `segs[b]`, of more than `leaf` and at most `BOTTOM` points,
// in shared memory. A level at a time: every subtree of the level still to split gets its
// axis, then one sort orders them all at once, each by its own axis, by keys that keep
// every subtree, and every point already placed, where it is.
extern "C" __global__ void __launch_bounds__(256)
    build_bottom(KeyPoint* points, uint8_t* __restrict__ axes, const Segment* __restrict__ segs,
                 uint32_t leaf) {
    __shared__ KeyPoint pts[BOTTOM];
    __shared__ uint32_t keys[BOTTOM];
    __shared__ uint16_t idx[BOTTOM];
    __shared__ uint16_t live_lo[MAX_LIVE], live_len[MAX_LIVE];
    __shared__ uint8_t live_axis[MAX_LIVE];
    __shared__ int lo[MAX_LIVE][6], hi[MAX_LIVE][6];
    __shared__ int live_count;
    const uint32_t tid = threadIdx.x;
    const Segment s = segs[blockIdx.x];
    const uint32_t len = s.len;
    constexpr int PER = BOTTOM / 256;

    for (uint32_t p = tid; p < len; p += 256) pts[p] = points[s.lo + p];
    if (tid == 0) {
        live_lo[0] = 0;
        live_len[0] = (uint16_t)len;
        live_count = 1;
    }
    __syncthreads();
    while (live_count > 0) {
        const int live = live_count;
        for (int j = tid; j < live * 6; j += 256) {
            lo[j / 6][j % 6] = INT_MAX;
            hi[j / 6][j % 6] = INT_MIN;
        }
        __syncthreads();
        // Which subtree still to split holds each position, if any.
        int group[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t p = tid + 256 * k;
            group[k] = -1;
            if (p < len) {
                for (int j = 0; j < live; ++j) {
                    if (p - live_lo[j] < live_len[j]) {
                        group[k] = j;
                        break;
                    }
                }
            }
            if (group[k] >= 0) {
#pragma unroll
                for (int a = 0; a < 6; ++a) {
                    atomicMin(&lo[group[k]][a], project(a, pts[p].v));
                    atomicMax(&hi[group[k]][a], project(a, pts[p].v));
                }
            }
        }
        __syncthreads();
        if (tid < live) {
            const int axis = widest(lo[tid], hi[tid]);
            live_axis[tid] = (uint8_t)axis;
            axes[s.lo + live_lo[tid] + live_len[tid] / 2] = (uint8_t)axis;
        }
        __syncthreads();
        // A subtree's points sort by their start and then their value on its axis; any
        // other point, by its own position. Either way the start orders the groups, so
        // every group keeps its positions, and every lone point its own.
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t p = tid + 256 * k;
            uint32_t key = 0xffffffffu;
            if (p < len) {
                key = group[k] < 0 ? p << 18
                                   : ((uint32_t)live_lo[group[k]] << 18) |
                                         biased(live_axis[group[k]], pts[p].v);
            }
            keys[p] = key;
            idx[p] = (uint16_t)p;
        }
        __syncthreads();
        for (uint32_t size = 2; size <= BOTTOM; size <<= 1) {
            for (uint32_t gap = size >> 1; gap > 0; gap >>= 1) {
                for (uint32_t t = tid; t < BOTTOM / 2; t += 256) {
                    const uint32_t i = 2 * t - (t & (gap - 1));
                    const uint32_t j = i + gap;
                    const bool up = (i & size) == 0;
                    if ((keys[i] > keys[j]) == up) {
                        const uint32_t kk = keys[i];
                        keys[i] = keys[j];
                        keys[j] = kk;
                        const uint16_t ii = idx[i];
                        idx[i] = idx[j];
                        idx[j] = ii;
                    }
                }
                __syncthreads();
            }
        }
        KeyPoint moved[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t p = tid + 256 * k;
            if (p < len) moved[k] = pts[idx[p]];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const uint32_t p = tid + 256 * k;
            if (p < len) pts[p] = moved[k];
        }
        if (tid == 0) {
            // The next level: the halves of every subtree split now, those still too big
            // for a leaf. They come out in position order, as `group` needs.
            uint16_t next_lo[MAX_LIVE], next_len[MAX_LIVE];
            int count = 0;
            for (int j = 0; j < live; ++j) {
                const uint32_t l = live_lo[j], n = live_len[j], half = n / 2;
                if (half > leaf) {
                    next_lo[count] = l;
                    next_len[count++] = half;
                }
                if (n - half - 1 > leaf) {
                    next_lo[count] = l + half + 1;
                    next_len[count++] = n - half - 1;
                }
            }
            for (int j = 0; j < count; ++j) {
                live_lo[j] = next_lo[j];
                live_len[j] = next_len[j];
            }
            live_count = count;
        }
        __syncthreads();
    }
    for (uint32_t p = tid; p < len; p += 256) points[s.lo + p] = pts[p];
}
