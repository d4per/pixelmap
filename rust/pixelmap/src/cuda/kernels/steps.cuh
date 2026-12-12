// What happens between two solves, on the device: the round-trip check of
// `DensePhotoMap::remove_outliers`, the smoothing of `average_grid_points`, and the seeds
// of `seeds::from_photomapping`, on maps in `DensePhotoMap`'s layout (x then y per cell,
// row by row, NaN where unmapped). Each mirrors its Rust original operation for
// operation, so the results are the CPU's to the bit: the module is built with
// `--fmad=false`, division is IEEE, and `roundf` rounds halves away from zero as
// `f32::round` does.
#pragma once
#include <stdint.h>

// A map: its cells, grid size and cell size in pixels.
struct Grid {
    const float* data;
    int32_t w, h, cell;
};

// `grid_coordinates`: the cell `(x, y)`, NaN outside the grid.
__device__ __forceinline__ float2 grid_at(const Grid& g, unsigned long long x,
                                          unsigned long long y) {
    if (x >= (unsigned long long)g.w || y >= (unsigned long long)g.h) {
        const float nan = __int_as_float(0x7fc00000);
        return make_float2(nan, nan);
    }
    const unsigned long long i = (y * (unsigned long long)g.w + x) * 2;
    return make_float2(g.data[i], g.data[i + 1]);
}

// Rust's saturating `f32 as usize` for a value known not to be NaN or negative.
__device__ __forceinline__ unsigned long long to_usize(float v) {
    return v >= 18446744073709551616.0f ? ~0ull : (unsigned long long)v;
}

// `interpolated_point`.
__device__ float2 interpolated_point(const Grid& g, float xin, float yin) {
    const float nan = __int_as_float(0x7fc00000);
    if (isnan(xin) || isnan(yin) || xin < 0.0f || yin < 0.0f) return make_float2(nan, nan);
    const unsigned long long xxx = to_usize(xin), yyy = to_usize(yin);
    const float xr = __fsub_rn(xin, (float)xxx);
    const float yr = __fsub_rn(yin, (float)yyy);
    const float2 c[4] = {grid_at(g, xxx, yyy), grid_at(g, xxx + 1, yyy),
                         grid_at(g, xxx + 1, yyy + 1), grid_at(g, xxx, yyy + 1)};
    const float wt[4] = {__fmul_rn(__fsub_rn(1.0f, xr), __fsub_rn(1.0f, yr)),
                         __fmul_rn(xr, __fsub_rn(1.0f, yr)), __fmul_rn(xr, yr),
                         __fmul_rn(__fsub_rn(1.0f, xr), yr)};
    float xt = 0.0f, yt = 0.0f, sum_x = 0.0f, sum_y = 0.0f, contributing = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (wt[k] == 0.0f) continue;
        if (isnan(c[k].x) || isnan(c[k].y)) return make_float2(nan, nan);
        xt = __fadd_rn(xt, __fmul_rn(c[k].x, wt[k]));
        yt = __fadd_rn(yt, __fmul_rn(c[k].y, wt[k]));
        sum_x = __fadd_rn(sum_x, c[k].x);
        sum_y = __fadd_rn(sum_y, c[k].y);
        contributing = __fadd_rn(contributing, 1.0f);
    }
    const float reach = __fmul_rn((float)g.cell, 3.0f);
    const float max_dist_sq = __fmul_rn(reach, reach);
    const float center_x = __fdiv_rn(sum_x, contributing);
    const float center_y = __fdiv_rn(sum_y, contributing);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (wt[k] == 0.0f) continue;
        const float dx = __fsub_rn(center_x, c[k].x), dy = __fsub_rn(center_y, c[k].y);
        if (__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)) > max_dist_sq) {
            return make_float2(nan, nan);
        }
    }
    return make_float2(xt, yt);
}

// `self.remove_outliers(other, max_dist)`, into `out`: a cell whose round trip through
// `other` lands more than `max_dist` cells from where it started is cleared.
extern "C" __global__ void steps_outliers(Grid self, Grid other, float max_dist,
                                          float* __restrict__ out) {
    const float nan = __int_as_float(0x7fc00000);
    const float max_dist_sq = __fmul_rn(max_dist, max_dist);
    const float cell = (float)self.cell;
    const uint32_t n = (uint32_t)(self.w * self.h);
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        float mx = self.data[2 * c], my = self.data[2 * c + 1];
        if (isnan(mx)) {
            mx = nan;
            my = nan;
        } else {
            const float2 back = interpolated_point(other, __fdiv_rn(mx, (float)other.cell),
                                                   __fdiv_rn(my, (float)other.cell));
            const float dx = __fsub_rn((float)(c % (uint32_t)self.w), __fdiv_rn(back.x, cell));
            const float dy = __fsub_rn((float)(c / (uint32_t)self.w), __fdiv_rn(back.y, cell));
            if (isnan(dx) || isnan(dy) ||
                __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)) > max_dist_sq) {
                mx = nan;
                my = nan;
            }
        }
        out[2 * c] = mx;
        out[2 * c + 1] = my;
    }
}

// `average_grid_points`'s test of two opposite neighbours.
__device__ __forceinline__ bool usable(float2 p, float2 q, float max_dist_sq) {
    if (isnan(p.x) || isnan(q.x)) return false;
    const float mid_x = __fdiv_rn(__fadd_rn(p.x, q.x), 2.0f);
    const float mid_y = __fdiv_rn(__fadd_rn(p.y, q.y), 2.0f);
    const float dx = __fsub_rn(mid_x, p.x), dy = __fsub_rn(mid_y, p.y);
    return __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)) <= max_dist_sq;
}

// One `average_grid_points` of `in`, into `out`.
extern "C" __global__ void steps_smooth(Grid in, float* __restrict__ out) {
    const float reach = __fmul_rn((float)in.cell, 4.0f);
    const float max_dist_sq = __fmul_rn(reach, reach);
    const uint32_t n = (uint32_t)(in.w * in.h);
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const uint32_t x = c % (uint32_t)in.w, y = c / (uint32_t)in.w;
        float2 v = make_float2(in.data[2 * c], in.data[2 * c + 1]);
        if (y > 0 && y + 1 < (uint32_t)in.h && x > 0 && x + 1 < (uint32_t)in.w) {
            const float2 a1 = grid_at(in, x - 1, y), a2 = grid_at(in, x + 1, y);
            const float2 b1 = grid_at(in, x, y - 1), b2 = grid_at(in, x, y + 1);
            const bool horizontal = usable(a1, a2, max_dist_sq);
            const bool vertical = usable(b1, b2, max_dist_sq);
            if (horizontal && vertical) {
                v.x = __fdiv_rn(__fadd_rn(__fadd_rn(__fadd_rn(a1.x, a2.x), b1.x), b2.x), 4.0f);
                v.y = __fdiv_rn(__fadd_rn(__fadd_rn(__fadd_rn(a1.y, a2.y), b1.y), b2.y), 4.0f);
            } else if (horizontal) {
                v.x = __fdiv_rn(__fadd_rn(a1.x, a2.x), 2.0f);
                v.y = __fdiv_rn(__fadd_rn(a1.y, a2.y), 2.0f);
            } else if (vertical) {
                v.x = __fdiv_rn(__fadd_rn(b1.x, b2.x), 2.0f);
                v.y = __fdiv_rn(__fadd_rn(b1.y, b2.y), 2.0f);
            }
        }
        out[2 * c] = v.x;
        out[2 * c + 1] = v.y;
    }
}

// 1 for every cell `seeds::from_photomapping` makes a seed of, 0 for the rest.
extern "C" __global__ void steps_seed_flags(Grid in, uint32_t* __restrict__ flags) {
    const uint32_t n = (uint32_t)(in.w * in.h);
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        flags[c] = isnan(in.data[2 * c]) ? 0u : 1u;
    }
}

// The seeds of `seeds::from_photomapping(pm, photo1_width, cell)`, cell `c`'s at
// `offsets[c]`: `in` is `pm`'s grid and `pm_width` the width of `pm.photo1`.
extern "C" __global__ void steps_seeds(Grid in, int32_t pm_width, int32_t photo1_width,
                                       int32_t cell, const uint32_t* __restrict__ offsets,
                                       Seed* __restrict__ seeds) {
    const uint32_t n = (uint32_t)(in.w * in.h);
    const unsigned long long pm_cell = (unsigned long long)in.cell;
    const unsigned long long width = (unsigned long long)photo1_width;
    const float scale_from = (float)pm_width;
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const float x2a = in.data[2 * c], y2a = in.data[2 * c + 1];
        if (isnan(x2a)) continue;
        const unsigned long long x = c % (uint32_t)in.w, y = c / (uint32_t)in.w;
        const unsigned long long x1 =
            to_usize(roundf(__fdiv_rn((float)(x * pm_cell * width), scale_from)));
        const unsigned long long y1 =
            to_usize(roundf(__fdiv_rn((float)(y * pm_cell * width), scale_from)));
        const float tx = __fdiv_rn(__fmul_rn(x2a, (float)photo1_width), scale_from);
        const float ty = __fdiv_rn(__fmul_rn(y2a, (float)photo1_width), scale_from);
        float a11 = 1.0f, a12 = 0.0f, a21 = 0.0f, a22 = 1.0f;
        if (x > 0) {
            const float2 left = grid_at(in, x - 1, y);
            if (!isnan(left.x)) {
                a11 = __fdiv_rn(__fsub_rn(x2a, left.x), (float)in.cell);
                a21 = __fdiv_rn(__fsub_rn(y2a, left.y), (float)in.cell);
            }
        }
        if (y > 0) {
            const float2 up = grid_at(in, x, y - 1);
            if (!isnan(up.x)) {
                a22 = __fdiv_rn(__fsub_rn(y2a, up.y), (float)in.cell);
                a12 = __fdiv_rn(__fsub_rn(x2a, up.x), (float)in.cell);
            }
        }
        // `extrapolate_mapping` to the nearest node of the new grid.
        const uint16_t ox = (uint16_t)x1, oy = (uint16_t)y1;
        const unsigned long long snap_x =
            to_usize(roundf(__fdiv_rn((float)x1, (float)cell))) * (unsigned long long)cell;
        const unsigned long long snap_y =
            to_usize(roundf(__fdiv_rn((float)y1, (float)cell))) * (unsigned long long)cell;
        const uint16_t sx = (uint16_t)snap_x, sy = (uint16_t)snap_y;
        const float dx = (float)((long long)sx - (long long)ox);
        const float dy = (float)((long long)sy - (long long)oy);
        Seed s;
        s.origin = (uint32_t)sx | ((uint32_t)sy << 16);
        s.tx = __fadd_rn(__fadd_rn(__fmul_rn(dx, a11), __fmul_rn(dy, a12)), tx);
        s.ty = __fadd_rn(__fadd_rn(__fmul_rn(dx, a21), __fmul_rn(dy, a22)), ty);
        s.a11 = a11;
        s.a12 = a12;
        s.a21 = a21;
        s.a22 = a22;
        seeds[offsets[c]] = s;
    }
}
