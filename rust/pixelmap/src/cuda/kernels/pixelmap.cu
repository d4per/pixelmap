// pixelmap's CUDA kernels: one translation unit, so they build to one PTX module that
// `Gpu::new` loads once. Edit, then run tools/build-ptx.sh and commit the PTX with the
// change.
#include "scoring.cuh"
#include "solver.cuh"
#include "matcher.cuh"
#include "steps.cuh"

// Scores `count` transforms, one warp each: `optimize_translation` in bulk. The solver
// scores inside its own pass kernel; this one is the scorer's test bench, and checks it
// against the CPU.
extern "C" __global__ void score_transforms(Images im, Disc disc, const Fixed* __restrict__ fixed,
                                            int32_t count, float* __restrict__ score,
                                            int32_t* __restrict__ shift) {
    const int32_t warps = (int32_t)((gridDim.x * blockDim.x) >> 5);
    for (int32_t i = (int32_t)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); i < count;
         i += warps) {
        Scored s = warp_optimize_translation(im, disc, fixed[i]);
        if ((threadIdx.x & 31) == 0) {
            score[i] = s.score;
            shift[2 * i] = s.dx;
            shift[2 * i + 1] = s.dy;
        }
    }
}
