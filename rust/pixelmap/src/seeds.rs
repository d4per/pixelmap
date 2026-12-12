//! The transforms a solve starts from.
//!
//! A solve is seeded either from feature matches (the init solve) or from the previous
//! step's map. Both are plain functions of their inputs, kept apart from the solver so
//! that every engine that runs a solve starts from the very same transforms.

use crate::affine_transform::AffineTransform;
use crate::dense_photo_map::DensePhotoMap;

/// The seed for a feature match from `(x1, y1)` to `(x2, y2)` rotated by `angle`
/// (radians), snapped to the node of the `grid_cell_size` grid at or above-left of
/// `(x1, y1)`.
pub(crate) fn from_match(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    angle: f32,
    grid_cell_size: usize,
) -> AffineTransform {
    let s = f32::sin(angle);
    let c = f32::cos(angle);

    // An affine transform from x1,y1 to x2,y2 with rotation.
    let cm = AffineTransform {
        origin_x: x1 as u16,
        origin_y: y1 as u16,
        translate_x: x2,
        translate_y: y2,
        a11: c,
        a12: -s,
        a21: s,
        a22: c,
    };
    cm.extrapolate_mapping(
        (x1 as usize / grid_cell_size * grid_cell_size) as u16,
        (y1 as usize / grid_cell_size * grid_cell_size) as u16,
    )
}

/// One seed per mapped cell of `pm`, rescaled to a working width of `photo1_width` and
/// snapped to the nearest node of the `grid_cell_size` grid. The matrix is estimated from
/// the cell's left and upper neighbours where they are mapped, and is the identity
/// otherwise.
pub(crate) fn from_photomapping(
    pm: &DensePhotoMap,
    photo1_width: usize,
    grid_cell_size: usize,
) -> Vec<AffineTransform> {
    let pm_grid_cell_size = pm.grid_cell_size();
    // Each row's seeds depend on the map alone; rows are concatenated in order.
    let rows = crate::rows::map_rows(pm.grid_height, |y| {
        let mut seeds = Vec::new();
        for x in 0..pm.grid_width {
            let (x2a, y2a) = pm.grid_coordinates(x, y);
            if x2a.is_nan() {
                continue;
            }
            // The origin in the scaled photo1.
            let x1 = f32::round(
                ((x * pm_grid_cell_size * photo1_width) as f32) / pm.photo1.width as f32,
            ) as usize;
            let y1 = f32::round(
                ((y * pm_grid_cell_size * photo1_width) as f32) / pm.photo1.width as f32,
            ) as usize;

            // The mapped position in scaled photo2.
            let x2 = x2a * photo1_width as f32 / pm.photo1.width as f32;
            let y2 = y2a * photo1_width as f32 / pm.photo1.width as f32;

            let mut cm = AffineTransform {
                origin_x: x1 as u16,
                origin_y: y1 as u16,
                translate_x: x2,
                translate_y: y2,
                a11: 1.0,
                a12: 0.0,
                a21: 0.0,
                a22: 1.0,
            };

            // Approximate local scaling from neighbors (left/up).
            if x > 0 {
                let (left_x, left_y) = pm.grid_coordinates(x - 1, y);
                if !left_x.is_nan() {
                    cm.a11 = (x2a - left_x) / pm_grid_cell_size as f32;
                    cm.a21 = (y2a - left_y) / pm_grid_cell_size as f32;
                }
            }
            if y > 0 {
                let (up_x, up_y) = pm.grid_coordinates(x, y - 1);
                if !up_x.is_nan() {
                    cm.a22 = (y2a - up_y) / pm_grid_cell_size as f32;
                    cm.a12 = (x2a - up_x) / pm_grid_cell_size as f32;
                }
            }

            // Snap the transform to the nearest grid coordinates.
            let snap_to_grid_x =
                f32::round(x1 as f32 / grid_cell_size as f32) as usize * grid_cell_size;
            let snap_to_grid_y =
                f32::round(y1 as f32 / grid_cell_size as f32) as usize * grid_cell_size;
            seeds.push(cm.extrapolate_mapping(snap_to_grid_x as u16, snap_to_grid_y as u16));
        }
        seeds
    });
    rows.concat()
}
