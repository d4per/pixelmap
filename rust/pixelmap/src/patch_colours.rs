//! The colour difference across each matched patch: an experimental by-product of a solve.
//!
//! A cell's score is the variance of the per-channel colour differences over its disc,
//! so the *mean* difference, the part of it the score ignores, is worked out on the way
//! and thrown away. [`PatchColours`] keeps it: once a solve has settled, every mapped cell
//! of the final grid has its disc resolved one more time, through the very transform it
//! settled on and with the scorer's own sampling, and the means are kept.
//!
//! Asked for with [`crate::Builder::record_patch_colours`] and read from
//! [`crate::Correspondence::patch_colours`]. Recording costs one extra disc per cell of
//! the last step, nothing inside the solver. Only the CPU solver records them.
//!
//! **Experimental.** Not yet part of the crate's stable contract.

/// The colours of one patch: the disc around a grid cell in `photo1` and the affine
/// image of that disc in `photo2`, compared pixel by pixel as the scorer compares them.
///
/// Colours are in levels, 0 to 255 per channel, in RGB order.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PatchColour {
    /// The mean colour of the patch in `photo1`.
    pub mean1: [f32; 3],
    /// The mean difference, `photo2 - photo1`, per channel: how much redder, greener and
    /// bluer the patch is in `photo2`. Its mean colour there is `mean1 + delta`.
    pub delta: [f32; 3],
    /// The cell's score: the sum over the three channels of the variance of the
    /// difference, what is left of it once `delta` is taken out. Exactly the value the
    /// solver ranked the transform by.
    pub score: f32,
    /// How many pixel pairs were compared.
    pub samples: u32,
}

impl PatchColour {
    /// The mean colour of the patch in `photo2`.
    pub fn mean2(&self) -> [f32; 3] {
        [
            self.mean1[0] + self.delta[0],
            self.mean1[1] + self.delta[1],
            self.mean1[2] + self.delta[2],
        ]
    }

    /// The root mean square of the per-channel difference left after `delta`, in levels:
    /// `sqrt(score / 3)`.
    pub fn residual(&self) -> f32 {
        (self.score / 3.0).max(0.0).sqrt()
    }
}

/// The [`PatchColour`] of every cell of a solver grid, laid out as the grid of the
/// [`crate::DensePhotoMap`] it belongs to: cell `(x, y)` is the disc centred on working
/// pixel `(x * cell_size, y * cell_size)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchColours {
    grid_width: usize,
    grid_height: usize,
    cell_size: usize,
    radius: usize,
    cells: Vec<Option<PatchColour>>,
}

impl PatchColours {
    pub(crate) fn new(
        grid_width: usize,
        grid_height: usize,
        cell_size: usize,
        radius: usize,
        cells: Vec<Option<PatchColour>>,
    ) -> Self {
        assert_eq!(cells.len(), grid_width * grid_height);
        PatchColours {
            grid_width,
            grid_height,
            cell_size,
            radius,
            cells,
        }
    }

    /// `(columns, rows)` of the grid.
    pub fn grid_dimensions(&self) -> (usize, usize) {
        (self.grid_width, self.grid_height)
    }

    /// Working pixels between neighbouring cells.
    pub fn grid_cell_size(&self) -> usize {
        self.cell_size
    }

    /// The radius of the discs, in working pixels.
    pub fn neighborhood_radius(&self) -> usize {
        self.radius
    }

    /// The patch of cell `(x, y)`, or `None` where the cell is unmapped or out of range.
    pub fn get(&self, x: usize, y: usize) -> Option<PatchColour> {
        if x >= self.grid_width || y >= self.grid_height {
            return None;
        }
        self.cells[x + y * self.grid_width]
    }

    /// Every cell, row by row.
    pub fn cells(&self) -> &[Option<PatchColour>] {
        &self.cells
    }

    /// Forgets the cells `keep` says no to.
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(usize, usize) -> bool) {
        for y in 0..self.grid_height {
            for x in 0..self.grid_width {
                if !keep(x, y) {
                    self.cells[x + y * self.grid_width] = None;
                }
            }
        }
    }
}
