//! The crate's image type: a plain RGBA byte buffer with its dimensions.

use crate::error::Error;

/// The smallest photo the pipeline can work with.
///
/// The feature detector samples a disc of radius 10 around every pixel, and the solver
/// needs a grid with interior cells to relax over; below this there is nothing for either
/// to hold on to.
pub const MIN_DIMENSION: usize = 32;

/// A basic representation of an image with RGBA pixel data.
/// Each pixel occupies 4 bytes: R, G, B, and A (alpha).
///
/// Construct one with [`Photo::from_rgba`] or [`Photo::from_rgb`]. The fields are not
/// public: the scoring and feature-extraction inner loops read the buffer through
/// unchecked indexing derived from `width` and `height`, so `img_data.len() == width *
/// height * 4` is a safety invariant, not merely a convention. Letting a caller assemble
/// a `Photo` field by field would make it possible to cause undefined behaviour from
/// entirely safe code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Photo {
    /// Pixel data stored in a 1D `Vec<u8>`, in RGBA format (4 bytes per pixel).
    pub(crate) img_data: Vec<u8>,
    /// The width (in pixels) of the image.
    pub(crate) width: usize,
    /// The height (in pixels) of the image.
    pub(crate) height: usize,
}

impl Default for Photo {
    /// Creates an empty `Photo` with zero width and height, and no image data.
    fn default() -> Photo {
        Photo {
            img_data: Vec::new(),
            width: 0,
            height: 0,
        }
    }
}

impl Photo {
    /// Builds a photo from a tightly packed RGBA buffer, 4 bytes per pixel.
    ///
    /// # Errors
    /// [`Error::BufferLength`] if `data.len() != width * height * 4`.
    ///
    /// # Examples
    /// ```
    /// # use pixelmap::{Photo, Error};
    /// let photo = Photo::from_rgba(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 255])?;
    /// assert_eq!(photo.width(), 2);
    /// assert_eq!(photo.pixel(1, 0), Some([0, 255, 0, 255]));
    ///
    /// assert!(Photo::from_rgba(2, 1, vec![0; 3]).is_err());
    /// # Ok::<(), Error>(())
    /// ```
    pub fn from_rgba(width: usize, height: usize, data: Vec<u8>) -> Result<Photo, Error> {
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(Error::BufferLength {
                expected: usize::MAX,
                actual: data.len(),
            })?;
        if data.len() != expected {
            return Err(Error::BufferLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(Photo {
            img_data: data,
            width,
            height,
        })
    }

    /// Builds a photo from a tightly packed RGB buffer, 3 bytes per pixel, filling in an
    /// opaque alpha channel.
    ///
    /// # Errors
    /// [`Error::BufferLength`] if `data.len() != width * height * 3`.
    pub fn from_rgb(width: usize, height: usize, data: &[u8]) -> Result<Photo, Error> {
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or(Error::BufferLength {
                expected: usize::MAX,
                actual: data.len(),
            })?;
        if data.len() != expected {
            return Err(Error::BufferLength {
                expected,
                actual: data.len(),
            });
        }
        let mut rgba = Vec::with_capacity(width * height * 4);
        for pixel in data.chunks_exact(3) {
            rgba.extend_from_slice(pixel);
            rgba.push(255);
        }
        Ok(Photo {
            img_data: rgba,
            width,
            height,
        })
    }

    /// The width of the image, in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The height of the image, in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The raw RGBA buffer, 4 bytes per pixel, row-major from the top-left.
    #[inline]
    pub fn as_rgba(&self) -> &[u8] {
        &self.img_data
    }

    /// Consumes the photo and returns its RGBA buffer, without copying.
    pub fn into_rgba(self) -> Vec<u8> {
        self.img_data
    }

    /// The pixel at `(x, y)` as `[r, g, b, a]`, or `None` if the coordinate is outside
    /// the image.
    pub fn pixel(&self, x: usize, y: usize) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y * self.width + x) * 4;
        Some([
            self.img_data[index],
            self.img_data[index + 1],
            self.img_data[index + 2],
            self.img_data[index + 3],
        ])
    }

    /// Checks that this photo is usable as pipeline input.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::EmptyPhoto);
        }
        if self.width < MIN_DIMENSION || self.height < MIN_DIMENSION {
            return Err(Error::PhotoTooSmall {
                dimensions: (self.width, self.height),
                minimum: MIN_DIMENSION,
            });
        }
        Ok(())
    }

    /// Returns the `(R, G, B)` components at the pixel coordinate `(x, y)`, or
    /// `(0, 0, 255)` — an opaque blue — when `(x, y)` is out of bounds.
    ///
    /// Crate-internal: the out-of-bounds blue is a sentinel, which is exactly what the
    /// public API promises not to hand out. Callers outside the crate use
    /// [`Photo::pixel`], which reports the same condition as `None`.
    ///
    /// # Parameters
    /// - `x`: The x-coordinate of the pixel.
    /// - `y`: The y-coordinate of the pixel.
    ///
    /// # Returns
    /// A tuple `(r, g, b)` representing the red, green, and blue channels of the pixel.
    pub(crate) fn get_rgb(&self, x: usize, y: usize) -> (u8, u8, u8) {
        // Rust doesn't allow negative indices, so `x < 0 || y < 0` is redundant, but was in the original code.
        // For clarity, we keep the index checks for completeness.
        if x >= self.width || y >= self.height {
            (0, 0, 255) // Return blue if out of bounds
        } else {
            let index = (y * self.width + x) * 4;
            let r = self.img_data[index];
            let g = self.img_data[index + 1];
            let b = self.img_data[index + 2];
            (r, g, b)
        }
    }

    /// Produces a new `Photo` scaled proportionally to `new_width`.
    ///
    /// This method preserves the aspect ratio by computing a scale factor and rounding
    /// the new height accordingly. The pixel values in the resulting image are computed
    /// by averaging all corresponding pixels from the original image that fall into
    /// the region mapped by the new pixel.
    ///
    /// Upscaling is supported: when several output pixels fall inside one source pixel,
    /// each of them averages that single pixel. (This used to divide by zero — for a
    /// factor of 2 or more the last column's source range came out empty.)
    ///
    /// # Parameters
    /// - `new_width`: The desired new width of the scaled image. Must be greater than 0.
    ///
    /// # Returns
    /// A new `Photo` object with width = `new_width` and a proportionally scaled height.
    ///
    /// # Panics
    /// Panics if `new_width` is zero, since that would lead to a division by zero.
    pub fn scaled_to_width(&self, new_width: usize) -> Photo {
        // Check that the new width is not zero to avoid division by zero
        if new_width == 0 {
            panic!("The new width must be greater than 0");
        }

        // Nothing to sample from, and `self.width - 1` below would underflow.
        if self.width == 0 || self.height == 0 {
            return Photo::default();
        }

        // Compute the new height proportionally to the new width
        let scale_factor = new_width as f32 / self.width as f32;
        let new_height = (self.height as f32 * scale_factor).round() as usize;

        // The inclusive range of source pixels, along one axis, that output pixel `i`
        // averages. Both ends need clamping, not just the far one: when upscaling, `start`
        // can also land past the last pixel, and an inclusive range whose start exceeds
        // its end is empty — leaving the pixel count at zero and dividing by it below.
        // Clamping `end` up to `start` keeps every output pixel backed by at least one
        // source pixel.
        let span = |i: usize, len: usize| -> (usize, usize) {
            let start = ((i as f32) / scale_factor).round() as usize;
            let end = (((i + 1) as f32) / scale_factor).round() as usize;
            let start = start.min(len - 1);
            (start, end.min(len - 1).max(start))
        };
        // Every row uses the same column ranges, so they are worked out once rather than
        // once per output pixel.
        let columns: Vec<(usize, usize)> = (0..new_width).map(|x| span(x, self.width)).collect();

        // Each output pixel is the plain average of its source block, RGBA alike. The block
        // is a rectangle, so its sum is computed in two passes: first, per output row, the
        // column sums of the source rows it covers, a plain add over whole rows; then, per
        // output pixel, the sum of its columns' sums. Integer sums do not depend on their
        // order, so this is the very average a pixel-by-pixel sum gives, at a fraction of
        // the cost. `sums` is scratch, one per thread.
        let row_len = self.width * 4;
        let fill_row = |new_y: usize, out: &mut [u8], sums: &mut Vec<u32>| {
            let (y_start, y_end) = span(new_y, self.height);
            sums.clear();
            sums.resize(row_len, 0);
            for row in self.img_data[y_start * row_len..(y_end + 1) * row_len].chunks_exact(row_len)
            {
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += value as u32;
                }
            }
            let rows = (y_end - y_start + 1) as u32;
            for (pixel, &(x_start, x_end)) in out.chunks_exact_mut(4).zip(&columns) {
                let mut total = [0u32; 4];
                for column in sums[x_start * 4..(x_end + 1) * 4].chunks_exact(4) {
                    for c in 0..4 {
                        total[c] += column[c];
                    }
                }
                // The integer average, by a division in `f64`, which vectorizes where an
                // integer division does not, and gives the same result: the average is at
                // most 255, so a quotient that is not a whole number lies at least
                // `1 / pixel_count >= 2^-32` from one, while the correctly rounded `f64`
                // quotient is off by at most `255 * 2^-53`, and a whole number comes out
                // exact. Truncating it is the integer division.
                let pixel_count = (rows * (x_end - x_start + 1) as u32) as f64;
                for c in 0..4 {
                    pixel[c] = (total[c] as f64 / pixel_count) as u8;
                }
            }
        };

        // Rows are independent, so they can be filled on any thread in any order.
        let mut new_img_data = vec![0u8; new_width * new_height * 4];
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            new_img_data
                .par_chunks_mut(new_width * 4)
                .enumerate()
                .for_each_init(Vec::new, |sums, (y, out)| fill_row(y, out, sums));
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut sums = Vec::new();
            for (y, out) in new_img_data.chunks_mut(new_width * 4).enumerate() {
                fill_row(y, out, &mut sums);
            }
        }

        // Return the scaled image as a new Photo structure
        Photo {
            img_data: new_img_data,
            width: new_width,
            height: new_height,
        }
    }
}

/// Converts from the `image` crate's RGBA buffer. Requires the `image` feature.
#[cfg(feature = "image")]
impl From<image::RgbaImage> for Photo {
    fn from(source: image::RgbaImage) -> Photo {
        let (width, height) = (source.width() as usize, source.height() as usize);
        Photo {
            img_data: source.into_raw(),
            width,
            height,
        }
    }
}

/// Converts from any decoded `image` crate image, via RGBA8. Requires the `image` feature.
#[cfg(feature = "image")]
impl From<image::DynamicImage> for Photo {
    fn from(source: image::DynamicImage) -> Photo {
        Photo::from(source.to_rgba8())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `scaled_to_width` as it was written before its two-pass sum: every output pixel
    /// sums its source block directly.
    fn reference_scaled(photo: &Photo, new_width: usize) -> Photo {
        let scale_factor = new_width as f32 / photo.width as f32;
        let new_height = (photo.height as f32 * scale_factor).round() as usize;
        let span = |i: usize, len: usize| -> (usize, usize) {
            let start = ((i as f32) / scale_factor).round() as usize;
            let end = (((i + 1) as f32) / scale_factor).round() as usize;
            let start = start.min(len - 1);
            (start, end.min(len - 1).max(start))
        };
        let mut img_data = vec![0u8; new_width * new_height * 4];
        for (new_y, out) in img_data.chunks_mut(new_width * 4).enumerate() {
            let (y_start, y_end) = span(new_y, photo.height);
            for (new_x, pixel) in out.chunks_exact_mut(4).enumerate() {
                let (x_start, x_end) = span(new_x, photo.width);
                let mut total = [0u32; 4];
                for y in y_start..=y_end {
                    for x in x_start..=x_end {
                        for c in 0..4 {
                            total[c] += photo.img_data[(y * photo.width + x) * 4 + c] as u32;
                        }
                    }
                }
                let count = ((y_end - y_start + 1) * (x_end - x_start + 1)) as u32;
                for c in 0..4 {
                    pixel[c] = (total[c] / count) as u8;
                }
            }
        }
        Photo {
            img_data,
            width: new_width,
            height: new_height,
        }
    }

    fn noise(width: usize, height: usize, seed: u64) -> Photo {
        let mut state = seed;
        let img_data = (0..width * height * 4)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect();
        Photo {
            img_data,
            width,
            height,
        }
    }

    /// The two-pass sum gives every pixel the average the direct sum gives, to the byte:
    /// downscaling by odd and extreme factors, keeping the size, upscaling, and photos one
    /// pixel wide or high.
    #[test]
    fn scaling_averages_each_block_exactly() {
        for (w, h, widths) in [
            (413usize, 310usize, vec![160, 80, 40, 1, 7, 413, 826, 1000]),
            (97, 61, vec![33, 50, 96, 97, 98, 300]),
            (1, 1, vec![1, 3]),
            (1, 9, vec![1, 2]),
            (9, 1, vec![1, 4, 20]),
        ] {
            let photo = noise(w, h, (w * h) as u64);
            for new_width in widths {
                let fast = photo.scaled_to_width(new_width);
                let slow = reference_scaled(&photo, new_width);
                assert_eq!((fast.width, fast.height), (slow.width, slow.height));
                assert!(
                    fast.img_data == slow.img_data,
                    "{w}x{h} to width {new_width}"
                );
            }
        }
    }
}
