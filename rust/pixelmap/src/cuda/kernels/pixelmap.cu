// pixelmap's CUDA kernels: one translation unit, so they build to one PTX module that
// `Gpu::new` loads once. Edit, then run tools/build-ptx.sh and commit the PTX with the
// change.
#include "scoring.cuh"
#include "solver.cuh"
#include "matcher.cuh"
#include "steps.cuh"

// Scores `count` transforms, one group of `G` lanes each: `optimize_translation` in bulk.
template <int G>
__device__ void score_transforms_by(const Images& im, const Disc& disc,
                                    const Fixed* __restrict__ fixed, int32_t count,
                                    float* __restrict__ score, int32_t* __restrict__ shift) {
    const int32_t groups = (int32_t)((gridDim.x * blockDim.x) / G);
    for (int32_t i = (int32_t)((blockIdx.x * blockDim.x + threadIdx.x) / G); i < count;
         i += groups) {
        Scored s = group_optimize_translation<G>(im, disc, fixed[i]);
        if ((threadIdx.x & (G - 1)) == 0) {
            score[i] = s.score;
            shift[2 * i] = s.dx;
            shift[2 * i + 1] = s.dy;
        }
    }
}

// The solver scores inside its own pass kernel; this one is the scorer's test bench, and
// checks it against the CPU, by groups of `group` lanes: 8, 16 or 32.
extern "C" __global__ void score_transforms(Images im, Disc disc, const Fixed* __restrict__ fixed,
                                            int32_t count, int32_t group,
                                            float* __restrict__ score,
                                            int32_t* __restrict__ shift) {
    if (group == 8) {
        score_transforms_by<8>(im, disc, fixed, count, score, shift);
    } else if (group == 16) {
        score_transforms_by<16>(im, disc, fixed, count, score, shift);
    } else {
        score_transforms_by<32>(im, disc, fixed, count, score, shift);
    }
}
