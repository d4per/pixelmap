//! The device side of `correspondence_scoring.rs`: photos and disc tables in device
//! memory, in the layouts `kernels/scoring.cuh` reads.

use crate::correspondence_scoring::CorrespondenceScoring;
use crate::photo::Photo;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, DriverError};
use std::sync::Arc;

/// A photo in device memory: its RGBA bytes, which the kernels read as `u32` words.
pub(crate) struct DevicePhoto {
    data: CudaSlice<u8>,
    width: i32,
    height: i32,
}

impl DevicePhoto {
    pub(crate) fn upload(stream: &Arc<CudaStream>, photo: &Photo) -> Result<Self, DriverError> {
        Ok(DevicePhoto {
            data: stream.clone_htod(&photo.img_data)?,
            width: photo.width as i32,
            height: photo.height as i32,
        })
    }
}

impl DevicePhoto {
    pub(crate) fn width(&self) -> i32 {
        self.width
    }

    pub(crate) fn height(&self) -> i32 {
        self.height
    }

    /// The pixels as a kernel argument, `0xAABBGGRR` words. The photo must outlive the
    /// launches: the pointer is not tracked.
    pub(crate) fn ptr(&self, stream: &CudaStream) -> u64 {
        self.data.device_ptr(stream).0
    }
}

/// `struct Images` of `scoring.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ImagesArg {
    p1: u64,
    w1: i32,
    h1: i32,
    p2: u64,
    w2: i32,
    h2: i32,
}

// SAFETY: plain old data with the C layout of `struct Images`: two device pointers and
// four ints, in that order, 32 bytes.
unsafe impl DeviceRepr for ImagesArg {}

impl ImagesArg {
    /// The pair as a kernel argument. The photos must outlive every launch it is passed
    /// to: the pointers are not tracked.
    pub(crate) fn new(stream: &CudaStream, photo1: &DevicePhoto, photo2: &DevicePhoto) -> Self {
        let (p1, _) = photo1.data.device_ptr(stream);
        let (p2, _) = photo2.data.device_ptr(stream);
        ImagesArg {
            p1,
            w1: photo1.width,
            h1: photo1.height,
            p2,
            w2: photo2.width,
            h2: photo2.height,
        }
    }
}

/// A disc table in device memory, `CorrespondenceScoring::packed_disc`.
pub(crate) struct DeviceDisc {
    offs: CudaSlice<i32>,
}

impl DeviceDisc {
    pub(crate) fn upload(
        stream: &Arc<CudaStream>,
        scoring: &CorrespondenceScoring,
    ) -> Result<Self, DriverError> {
        Ok(DeviceDisc {
            offs: stream.clone_htod(&scoring.packed_disc())?,
        })
    }

    /// The table as a kernel argument; as with [`ImagesArg::new`], it must outlive the
    /// launches.
    pub(crate) fn arg(&self, stream: &CudaStream) -> DiscArg {
        let (offs, _) = self.offs.device_ptr(stream);
        DiscArg {
            offs,
            len: self.offs.len() as i32,
            _pad: 0,
        }
    }
}

/// `struct Disc` of `scoring.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DiscArg {
    offs: u64,
    len: i32,
    _pad: i32,
}

// SAFETY: plain old data with the C layout of `struct Disc`: a device pointer and an
// int, padded to 16 bytes as C pads it.
unsafe impl DeviceRepr for DiscArg {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine_transform::AffineTransform;
    use crate::correspondence_scoring::tests::{noise_photo, random_transforms, Rng};
    use crate::correspondence_scoring::{FixedTransform, Samples};
    use crate::cuda::Gpu;
    use cudarc::driver::{LaunchConfig, PushKernelArg};

    fn gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                eprintln!("skipped, no usable CUDA device: {e}");
                None
            }
        }
    }

    /// A photo of only four levels per channel, so that candidates tie often and the
    /// tie-breaking comparisons of `optimize_translation` get exercised.
    fn flat_photo(width: usize, height: usize, seed: u64) -> Arc<Photo> {
        let mut rng = Rng(seed);
        let img_data = (0..width * height)
            .flat_map(|_| {
                let v = rng.next_u32();
                [(v & 3) as u8, (v >> 8 & 3) as u8, (v >> 16 & 3) as u8, 255]
            })
            .collect();
        Arc::new(Photo {
            img_data,
            width,
            height,
        })
    }

    /// The group sizes the device scorer comes in; see `group_optimize_translation`.
    const GROUPS: [i32; 3] = [8, 16, 32];

    /// `optimize_translation` of every transform, on the device, by groups of `group`
    /// lanes: the score and the winning shift `(dx, dy)` of each.
    fn gpu_optimize(
        gpu: &Gpu,
        photo1: &Photo,
        photo2: &Photo,
        scoring: &CorrespondenceScoring,
        transforms: &[AffineTransform],
        group: i32,
    ) -> Vec<(f32, i32, i32)> {
        let stream = gpu.context().default_stream();
        let d1 = DevicePhoto::upload(&stream, photo1).unwrap();
        let d2 = DevicePhoto::upload(&stream, photo2).unwrap();
        let disc = DeviceDisc::upload(&stream, scoring).unwrap();
        let words: Vec<i32> = transforms
            .iter()
            .flat_map(|cm| FixedTransform::new(cm).to_words())
            .collect();
        let fixed = stream.clone_htod(&words).unwrap();
        let count = transforms.len() as i32;
        let mut score = stream.alloc_zeros::<f32>(transforms.len()).unwrap();
        let mut shift = stream.alloc_zeros::<i32>(2 * transforms.len()).unwrap();

        let images = ImagesArg::new(&stream, &d1, &d2);
        let disc_arg = disc.arg(&stream);
        let warps_per_block = 8u32;
        let cfg = LaunchConfig {
            grid_dim: ((transforms.len() as u32).div_ceil(warps_per_block), 1, 1),
            block_dim: (32 * warps_per_block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&gpu.kernels().score_transforms);
        launch
            .arg(&images)
            .arg(&disc_arg)
            .arg(&fixed)
            .arg(&count)
            .arg(&group)
            .arg(&mut score)
            .arg(&mut shift);
        // SAFETY: the arguments match `score_transforms` in pixelmap.cu one for one;
        // `fixed` holds `count` transforms of 8 words and `score`/`shift` room for `count`
        // results; the photos and the disc table behind `images`/`disc_arg` are alive
        // until the synchronizing copies below.
        unsafe { launch.launch(cfg) }.unwrap();
        let score = stream.clone_dtoh(&score).unwrap();
        let shift = stream.clone_dtoh(&shift).unwrap();
        (0..transforms.len())
            .map(|i| (score[i], shift[2 * i], shift[2 * i + 1]))
            .collect()
    }

    /// Scores every transform on the device and on the CPU, and requires the same score,
    /// to the bit, and the same winning shift.
    fn assert_gpu_scores_like_cpu(
        gpu: &Gpu,
        photo1: Arc<Photo>,
        photo2: Arc<Photo>,
        radius: isize,
        transforms: &[AffineTransform],
    ) {
        let scoring = CorrespondenceScoring::new(photo1.clone(), photo2.clone(), radius);
        for group in GROUPS {
            let on_gpu = gpu_optimize(gpu, &photo1, &photo2, &scoring, transforms, group);
            assert_group_scores_like_cpu(&scoring, radius, transforms, &on_gpu, group);
        }
    }

    fn assert_group_scores_like_cpu(
        scoring: &CorrespondenceScoring,
        radius: isize,
        transforms: &[AffineTransform],
        on_gpu: &[(f32, i32, i32)],
        group: i32,
    ) {
        let mut samples = Samples::new(radius as usize);
        let mut scored = 0usize;
        for (cm, &(gpu_score, dx, dy)) in transforms.iter().zip(on_gpu) {
            let (cpu_score, cpu_best) =
                scoring.optimize_translation(cm, &FixedTransform::new(cm), &mut samples);
            let gpu_best = AffineTransform {
                translate_x: cm.translate_x + dx as f32,
                translate_y: cm.translate_y + dy as f32,
                ..*cm
            };
            assert_eq!(
                cpu_score.to_bits(),
                gpu_score.to_bits(),
                "radius {radius}, group {group}, {cm:?}: CPU scores {cpu_score}, GPU {gpu_score}"
            );
            assert_eq!(
                (
                    cpu_best.translate_x.to_bits(),
                    cpu_best.translate_y.to_bits()
                ),
                (
                    gpu_best.translate_x.to_bits(),
                    gpu_best.translate_y.to_bits()
                ),
                "radius {radius}, group {group}, {cm:?}: CPU shifts to {cpu_best:?}, GPU to \
                 {gpu_best:?}"
            );
            if cpu_score != f32::MAX {
                scored += 1;
            }
        }
        // Edge-straddling discs that miss photo2 come back unscored; most must not.
        assert!(
            scored * 3 > transforms.len(),
            "only {scored} of {} transforms were scored at radius {radius}",
            transforms.len()
        );
    }

    /// The device scorer is an exact copy of `optimize_translation`: over random
    /// transforms, including discs that straddle either photo's edge, at the smallest,
    /// typical and largest radii, on photos of different sizes, and on a photo flat
    /// enough for candidates to tie.
    #[test]
    fn device_scorer_matches_the_cpu_exactly() {
        let Some(gpu) = gpu() else { return };
        for (radius, w, h) in [(1, 64, 48), (5, 64, 48), (9, 96, 72), (51, 240, 180)] {
            let transforms = random_transforms(w, h, 4000, 0x5eed ^ radius as u64);
            assert_gpu_scores_like_cpu(
                &gpu,
                noise_photo(w, h, 1),
                noise_photo(w + 16, h - 8, 2),
                radius,
                &transforms,
            );
            assert_gpu_scores_like_cpu(
                &gpu,
                flat_photo(w, h, 3),
                flat_photo(w, h, 4),
                radius,
                &transforms,
            );
        }
    }

    /// A photo2 too small for the ±1 shift scores nothing, on the device as on the CPU.
    #[test]
    fn a_photo2_without_room_to_shift_scores_nothing() {
        let Some(gpu) = gpu() else { return };
        let photo1 = noise_photo(32, 32, 5);
        let transforms = random_transforms(32, 32, 200, 7);
        for (w, h) in [(2, 40), (40, 2)] {
            let photo2 = noise_photo(w, h, 6);
            let scoring = CorrespondenceScoring::new(photo1.clone(), photo2.clone(), 5);
            let mut s = Samples::new(5);
            for group in GROUPS {
                let on_gpu = gpu_optimize(&gpu, &photo1, &photo2, &scoring, &transforms, group);
                for (cm, &result) in transforms.iter().zip(&on_gpu) {
                    let (cpu, _) =
                        scoring.optimize_translation(cm, &FixedTransform::new(cm), &mut s);
                    assert_eq!(cpu, f32::MAX);
                    assert_eq!(result, (f32::MAX, 0, 0));
                }
            }
        }
    }
}
