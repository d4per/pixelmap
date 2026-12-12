// The GPU twin of `correspondence_scoring.rs`: one warp scores one candidate transform
// and its four ±1 pixel translations, exactly as `CorrespondenceScoring::
// optimize_translation` does.
//
// "Exactly" is meant bit for bit, and the oracle test in `cuda/scoring.rs` holds it to
// that. It is achievable because everything up to the last step is integer: the Q16.16
// walk, the bounds tests and the colour sums, which a warp may add in any order. The last
// step is one f64 divide, one f64 multiply and one rounding to f32, all IEEE on both
// sides, with the PTX built without fused multiply-adds (tools/build-ptx.sh).
#pragma once

#include <cfloat>
#include <cstdint>

#define FULL_MASK 0xffffffffu

// `FixedTransform`, as `FixedTransform::to_words` lays it out: 8 words, so a warp
// loads one with two 16-byte reads.
struct Fixed {
    uint32_t origin;  // x in the low 16 bits, y in the high 16
    int32_t step_x, step_y;
    int32_t col_x, col_y;
    int32_t base_x, base_y;
    int32_t pad;
};

// The two photos, as RGBA words `0xAABBGGRR`.
struct Images {
    const uint32_t* __restrict__ p1;
    int32_t w1, h1;
    const uint32_t* __restrict__ p2;
    int32_t w2, h2;
};

// The pixels of a full disc, in `CorrespondenceScoring::disc_dx`/`disc_dy` order, each
// packed as `(dy << 16) | (dx & 0xffff)`.
struct Disc {
    const int32_t* __restrict__ offs;
    int32_t len;
};

// `Acc` of correspondence_scoring.rs.
struct Acc {
    int32_t sr, sg, sb, s2;
};

__device__ __forceinline__ void acc_add(Acc& a, uint32_t w1, uint32_t w2) {
    int32_t dr = (int32_t)(w1 & 0xff) - (int32_t)(w2 & 0xff);
    int32_t dg = (int32_t)((w1 >> 8) & 0xff) - (int32_t)((w2 >> 8) & 0xff);
    int32_t db = (int32_t)((w1 >> 16) & 0xff) - (int32_t)((w2 >> 16) & 0xff);
    a.sr += dr;
    a.sg += dg;
    a.sb += db;
    a.s2 += dr * dr + dg * dg + db * db;
}

__device__ __forceinline__ int32_t warp_sum(int32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ Acc warp_sum(Acc a) {
    return Acc{warp_sum(a.sr), warp_sum(a.sg), warp_sum(a.sb), warp_sum(a.s2)};
}

// `Acc::finish`.
__device__ __forceinline__ float acc_finish(const Acc& a, int32_t n, double inv_n2) {
    long long num = (long long)n * (long long)a.s2 - (long long)a.sr * (long long)a.sr -
                    (long long)a.sg * (long long)a.sg - (long long)a.sb * (long long)a.sb;
    return (float)((double)num * inv_n2);
}

// One disc pixel through the transform. Returns false if it falls outside `photo1` or
// outside `photo2`'s one pixel inset; otherwise sets the two pixel indices. `offered`
// counts the pixels inside `photo1`, as `resolve_disc` does.
//
// The position is computed from the centre, `base + dy * col + dx * step`, in unsigned
// arithmetic: that is the integer the CPU's row walk reaches by wrapping adds, and
// unsigned keeps the wrap defined in C++.
__device__ __forceinline__ bool resolve_sample(const Images& im, const Fixed& f, int32_t packed,
                                               int32_t& offered, int32_t& i1, int32_t& i2) {
    int32_t dx = (int32_t)(packed << 16) >> 16;
    int32_t dy = packed >> 16;
    int32_t x1 = (int32_t)(f.origin & 0xffff) + dx;
    int32_t y1 = (int32_t)(f.origin >> 16) + dy;
    if (x1 < 0 || x1 >= im.w1 || y1 < 0 || y1 >= im.h1) return false;
    offered += 1;
    int32_t fx = (int32_t)((uint32_t)f.base_x + (uint32_t)dy * (uint32_t)f.col_x +
                           (uint32_t)dx * (uint32_t)f.step_x);
    int32_t fy = (int32_t)((uint32_t)f.base_y + (uint32_t)dy * (uint32_t)f.col_y +
                           (uint32_t)dx * (uint32_t)f.step_y);
    int32_t px = fx >> 16;
    int32_t py = fy >> 16;
    if (px < 1 || px > im.w2 - 2 || py < 1 || py > im.h2 - 2) return false;
    i1 = y1 * im.w1 + x1;
    i2 = py * im.w2 + px;
    return true;
}

// What `optimize_translation` returns: the best score of the five, and the shift that
// gave it, each of `dx`, `dy` in {-1, 0, 1}.
struct Scored {
    float score;
    int32_t dx, dy;
};

// `CorrespondenceScoring::optimize_translation`, by a whole warp; every lane gets the
// result. Must be called by all 32 lanes together.
__device__ Scored warp_optimize_translation(const Images& im, const Disc& disc, const Fixed& f) {
    const Scored none = {FLT_MAX, 0, 0};
    if (im.w2 < 3 || im.h2 < 3) return none;
    const int lane = threadIdx.x & 31;

    // The x taps, and the counts `is_comparable` needs.
    int32_t offered = 0, len = 0;
    Acc ax[3] = {};
    for (int32_t j = lane; j < disc.len; j += 32) {
        int32_t i1, i2;
        if (!resolve_sample(im, f, __ldg(&disc.offs[j]), offered, i1, i2)) continue;
        len += 1;
        uint32_t w1 = __ldg(&im.p1[i1]);
        acc_add(ax[0], w1, __ldg(&im.p2[i2 - 1]));
        acc_add(ax[1], w1, __ldg(&im.p2[i2]));
        acc_add(ax[2], w1, __ldg(&im.p2[i2 + 1]));
    }
    offered = warp_sum(offered);
    len = warp_sum(len);
    // `MIN_COMPARED`: at least half of what photo1 offered.
    if (!(len > 0 && len * 2 >= offered)) return none;

    double inv_n2 = 1.0 / ((double)len * (double)len);
    float score_x1 = acc_finish(warp_sum(ax[0]), len, inv_n2);
    float score_0 = acc_finish(warp_sum(ax[1]), len, inv_n2);
    float score_x2 = acc_finish(warp_sum(ax[2]), len, inv_n2);

    Scored best = {score_0, 0, 0};
    if (score_x1 < best.score && score_x1 < score_x2) {
        best.score = score_x1;
        best.dx = -1;
    } else if (score_x2 < best.score) {
        best.score = score_x2;
        best.dx = 1;
    }

    // The y taps, around the x winner. The samples are resolved again rather than kept:
    // recomputing them is a handful of integer ops, cheaper than spilling them.
    Acc ay[2] = {};
    int32_t unused = 0;
    for (int32_t j = lane; j < disc.len; j += 32) {
        int32_t i1, i2;
        if (!resolve_sample(im, f, __ldg(&disc.offs[j]), unused, i1, i2)) continue;
        uint32_t w1 = __ldg(&im.p1[i1]);
        int32_t at = i2 + best.dx;
        acc_add(ay[0], w1, __ldg(&im.p2[at - im.w2]));
        acc_add(ay[1], w1, __ldg(&im.p2[at + im.w2]));
    }
    float score_y1 = acc_finish(warp_sum(ay[0]), len, inv_n2);
    float score_y2 = acc_finish(warp_sum(ay[1]), len, inv_n2);
    if (score_y1 < best.score && score_y1 < score_y2) {
        best.score = score_y1;
        best.dy = -1;
    } else if (score_y2 < best.score) {
        best.score = score_y2;
        best.dy = 1;
    }
    return best;
}
