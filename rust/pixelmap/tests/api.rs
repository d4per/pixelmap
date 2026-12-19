//! Integration tests exercising the crate the way a downstream user would: only through
//! its public API, with no access to internals.

use std::ops::ControlFlow;
use std::sync::Arc;

use pixelmap::{
    correspond, Correspondence, DecodeError, DensePhotoMap, Error, FillMode, Photo,
    PixelMapProcessor, Quality, DEFAULT_SEED,
};

/// Deterministic xorshift, so a failure is reproducible.
struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

/// A texture with enough local structure for the feature matcher to lock onto: a smooth
/// interference pattern so neighbouring pixels differ, plus noise so distant regions do
/// not look alike.
fn texture(width: usize, height: usize) -> Vec<[u8; 4]> {
    let mut rng = Rng(0x1234_5678);
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let wave = 127.0
                + 100.0 * ((x as f32) / 9.0).sin() * ((y as f32) / 11.0).cos()
                + (rng.next_u32() % 70) as f32
                - 35.0;
            let v = wave.clamp(0.0, 255.0) as u8;
            pixels.push([
                v,
                (v as f32 * 0.7 + 40.0).clamp(0.0, 255.0) as u8,
                255 - v,
                255,
            ]);
        }
    }
    pixels
}

/// Two windows onto the same texture, offset by `(dx, dy)`.
///
/// `b` samples the base image `(dx, dy)` further along than `a` does, so whatever `a`
/// shows at `(x, y)` sits at `(x - dx, y - dy)` in `b`: the forward mapping is a
/// translation of `(-dx, -dy)`.
fn shifted_pair(width: usize, height: usize, dx: usize, dy: usize) -> (Photo, Photo) {
    let (bw, bh) = (width + dx, height + dy);
    let base = texture(bw, bh);

    let window = |ox: usize, oy: usize| {
        let mut data = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&base[(y + oy) * bw + (x + ox)]);
            }
        }
        Photo::from_rgba(width, height, data).expect("buffer matches the dimensions")
    };

    (window(0, 0), window(dx, dy))
}

fn run(photo1: Photo, photo2: Photo, seed: u64) -> Correspondence {
    Correspondence::builder()
        .quality(Quality::Low)
        .seed(seed)
        .run(photo1, photo2)
        .expect("synthetic photos are valid input")
}

/// A caller stepping the processor by hand looks at the mapping after every step, and
/// each look must not use up the earlier widths the final mapping fills holes from.
#[test]
fn finishing_can_be_repeated_without_losing_the_fill_history() {
    // Strong pixel noise over a patch of `b`: the fine step loses it in the round-trip
    // check, while at the coarse width the downscale averages the noise out.
    let (a, b) = shifted_pair(240, 180, 7, 4);
    let mut rng = Rng(99);
    let mut noisy = b.into_rgba();
    for y in 50..120 {
        for x in 60..140 {
            for c in 0..3 {
                noisy[(y * 240 + x) * 4 + c] = rng.next_u32() as u8;
            }
        }
    }
    let (a, b) = (
        Arc::new(a),
        Arc::new(Photo::from_rgba(240, 180, noisy).unwrap()),
    );

    let run = |mode, peek: bool| {
        let mut processor = PixelMapProcessor::new(a.clone(), b.clone(), 120);
        processor.set_fill_mode(mode);
        processor.init();
        processor.iterate(120, 5, 5, 2, 2.0);
        if peek {
            processor.finish(1.0);
        }
        processor.iterate(240, 5, 5, 2, 1.0);
        processor
    };

    let unfilled = run(FillMode::Off, false)
        .finish(1.0)
        .0
        .calculate_used_area();
    let mut processor = run(FillMode::Plain, false);
    let first = processor.finish(1.0);
    let second = processor.finish(1.0);
    let peeked = run(FillMode::Plain, true).finish(1.0);
    assert!(
        first.0.calculate_used_area() > unfilled + 0.05,
        "the fill must have something to do for this test to mean anything"
    );
    assert!(
        first.0.serialize() == second.0.serialize() && first.1.serialize() == second.1.serialize(),
        "a second finish gave a different mapping"
    );
    assert!(
        first.0.serialize() == peeked.0.serialize() && first.1.serialize() == peeked.1.serialize(),
        "a finish between two iterates changed the final mapping"
    );
}

/// The headline claim: given a known warp, the pipeline recovers it.
#[test]
fn recovers_a_known_translation() {
    let (dx, dy) = (6usize, 3usize);
    let (photo1, photo2) = shifted_pair(420, 300, dx, dy);
    let mapping = run(photo1, photo2, DEFAULT_SEED);

    // `lookup` answers in source coordinates, so the expected shift is the one we built
    // the pair with — no working-resolution conversion for the caller to get right.
    let (expected_dx, expected_dy) = (-(dx as f64), -(dy as f64));

    let (mut sum_dx, mut sum_dy, mut mapped) = (0.0f64, 0.0f64, 0usize);
    let (w, h) = (420usize, 300usize);
    for y in (0..h).step_by(3) {
        for x in (0..w).step_by(3) {
            let Some((mx, my)) = mapping.lookup(x as f32, y as f32) else {
                continue;
            };
            sum_dx += (mx - x as f32) as f64;
            sum_dy += (my - y as f32) as f64;
            mapped += 1;
        }
    }

    let sampled = (0..h).step_by(3).len() * (0..w).step_by(3).len();
    let coverage = mapped as f32 / sampled as f32;
    assert!(
        coverage > 0.8,
        "only {:.1}% of the image was mapped",
        coverage * 100.0
    );

    let (mean_dx, mean_dy) = (sum_dx / mapped as f64, sum_dy / mapped as f64);
    assert!(
        (mean_dx - expected_dx).abs() < 0.5,
        "recovered dx {mean_dx:.2}, expected {expected_dx:.2}"
    );
    assert!(
        (mean_dy - expected_dy).abs() < 0.5,
        "recovered dy {mean_dy:.2}, expected {expected_dy:.2}"
    );
}

/// The bug this guards against: the mapping came out with unmapped *bands*, whole grid
/// columns or rows, running through areas the solver had no trouble with. They came from
/// `remove_outliers` reading each cell through the four-corner interpolation, so a cell
/// died whenever its right or lower neighbour was missing — one column at a time, seeded
/// by a last column that could never be filled at all.
///
/// A pure translation over dense texture has a correct answer everywhere except the strip
/// that shifted out of frame, so any full-height column or full-width row of holes in the
/// interior is this bug and not the photos.
#[test]
fn a_pure_translation_leaves_no_unmapped_bands() {
    let (dx, dy) = (6usize, 3usize);
    let (w, h) = (420usize, 300usize);
    let (photo1, photo2) = shifted_pair(w, h, dx, dy);
    let mapping = run(photo1, photo2, DEFAULT_SEED);

    let map = mapping.forward();
    let (gw, gh) = map.grid_dimensions();
    let mapped = |x: usize, y: usize| !map.grid_coordinates(x, y).0.is_nan();

    // The pair is built by sliding a window right and down, so the left and top strips of
    // `photo1` have no counterpart at all. The outermost row and column of the far edges
    // go too, for a subtler reason that is not this bug: verifying a cell there means
    // interpolating in the *other* map at a point the shift pushed past its last node.
    let margin = 3;
    let (xs, ys) = (margin..gw - 1, margin..gh - 1);

    let worst_column = xs
        .clone()
        .map(|x| (ys.clone().filter(|&y| !mapped(x, y)).count(), x))
        .max()
        .expect("the grid has interior columns");
    let worst_row = ys
        .clone()
        .map(|y| (xs.clone().filter(|&x| !mapped(x, y)).count(), y))
        .max()
        .expect("the grid has interior rows");

    let (rows, cols) = (ys.len(), xs.len());
    assert!(
        worst_column.0 * 2 < rows,
        "grid column {} is {}/{rows} unmapped: an unmapped band",
        worst_column.1,
        worst_column.0
    );
    assert!(
        worst_row.0 * 2 < cols,
        "grid row {} is {}/{cols} unmapped: an unmapped band",
        worst_row.1,
        worst_row.0
    );

    let holes = xs
        .clone()
        .map(|x| ys.clone().filter(|&y| !mapped(x, y)).count())
        .sum::<usize>();
    let coverage = 1.0 - holes as f32 / (rows * cols) as f32;
    assert!(
        coverage > 0.95,
        "only {:.1}% of the interior was mapped",
        coverage * 100.0
    );
}

/// The mechanism behind the bands, pinned without going near a photo: a cleanup pass
/// must remove the cells that fail the round trip and *only* those.
///
/// It used to read each cell through the four-corner interpolation, which is `NaN` if any
/// corner is, so a hole spread one cell left and one cell up every pass — and the last
/// column and row, having no corner beyond them at all, went every time. Over a schedule
/// of ten passes that is how a single bad cell became a band.
#[test]
fn removing_outliers_does_not_spread_a_hole() {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    let (gw, gh) = (9usize, 7usize);

    // Two identity mappings, so every cell's round trip is exact and nothing is an
    // outlier — except that one cell of the forward map was never filled in.
    let identity = |hole: Option<(usize, usize)>| {
        let mut map = DensePhotoMap::new(photo.clone(), photo.clone(), gw, gh);
        let cell = map.grid_cell_size();
        for y in 0..gh {
            for x in 0..gw {
                if Some((x, y)) == hole {
                    continue;
                }
                map.set_grid_coordinates(x, y, (x * cell) as f32, (y * cell) as f32);
            }
        }
        map
    };

    let hole = (4usize, 3usize);
    let mut forward = identity(Some(hole));
    forward.remove_outliers(&identity(None), 2.0);

    let survivors: Vec<(usize, usize)> = (0..gh)
        .flat_map(|y| (0..gw).map(move |x| (x, y)))
        .filter(|&(x, y)| forward.grid_coordinates(x, y).0.is_nan())
        .collect();
    assert_eq!(
        survivors,
        vec![hole],
        "the pass removed cells other than the one that was already empty"
    );
}

/// A query that lands exactly on a grid node is that node's value: the other three
/// corners of the cell have zero bilinear weight, so whether they are set is none of the
/// query's business. Requiring them anyway is what turned isolated holes into bands.
#[test]
fn an_exact_grid_node_does_not_need_its_neighbours() {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    let mut map = DensePhotoMap::new(photo.clone(), photo, 9, 7);
    let cell = map.grid_cell_size();
    map.set_grid_coordinates(4, 3, 12.0, 34.0);

    // Every neighbour of (4, 3) is still NaN.
    assert_eq!(
        map.lookup((4 * cell) as f32, (3 * cell) as f32),
        Some((12.0, 34.0))
    );

    // Halfway between two set nodes both of them are needed, and both are consulted.
    map.set_grid_coordinates(5, 3, 20.0, 34.0);
    let (mx, my) = map
        .lookup((4 * cell) as f32 + cell as f32 / 2.0, (3 * cell) as f32)
        .expect("both ends of the span are set");
    assert!((mx - 16.0).abs() < 0.01, "interpolated x was {mx}");
    assert!((my - 34.0).abs() < 0.01, "interpolated y was {my}");

    // But a node that is not set is still unmapped, however many neighbours are.
    assert_eq!(map.lookup((6 * cell) as f32, (3 * cell) as f32), None);
}

/// Smoothing fills a gap from whichever pair of opposite neighbours is actually there.
/// It used to test both axes against one centre averaged over all four neighbours, so a
/// single missing neighbour made every test fail and nothing was ever filled in.
#[test]
fn smoothing_fills_a_gap_from_the_neighbours_it_has() {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    let mut map = DensePhotoMap::new(photo.clone(), photo, 9, 7);
    // Left and right of (4, 3) are set; above and below are not.
    map.set_grid_coordinates(3, 3, 10.0, 20.0);
    map.set_grid_coordinates(5, 3, 14.0, 24.0);
    assert!(map.grid_coordinates(4, 3).0.is_nan());

    let smoothed = map.smooth_grid_points_n_times(1);
    let (x, y) = smoothed.grid_coordinates(4, 3);
    assert!((x - 12.0).abs() < 0.01, "filled x was {x}, expected 12");
    assert!((y - 22.0).abs() < 0.01, "filled y was {y}, expected 22");
}

/// A region the algorithm could not map must not paint over one it could.
///
/// Unmapped regions hold still while the rest of the image flows past them, so drawing
/// them at the only position they have — where they sit in `photo1` — means overwriting
/// whatever mapped pixel had legitimately moved onto that spot. The scatter is
/// last-write-wins in scan order, so in a morph that is the normal case, not an edge one:
/// the unmapped regions punched holes straight through the warped image.
#[test]
fn an_unmapped_region_does_not_paint_over_a_mapped_one() {
    // The red channel carries the column, so a pixel of the output says which column of
    // `photo1` it came from.
    let (w, h) = (64usize, 48usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for _ in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[x as u8, 0, 0, 255]);
        }
    }
    let photo = Arc::new(Photo::from_rgba(w, h, rgba).unwrap());

    // Grid columns 0..=2 shift right by 16 pixels; from column 3 on there is no mapping.
    let mut map = DensePhotoMap::new(photo.clone(), photo.clone(), 9, 7);
    let cell = map.grid_cell_size();
    assert_eq!(cell, 8);
    for y in 0..7 {
        for x in 0..=2 {
            map.set_grid_coordinates(x, y, (x * cell + 16) as f32, (y * cell) as f32);
        }
    }

    // At the far end of the morph, source column 10 lands on column 26 — which is inside
    // the unmapped region's own footprint, and reached later in scan order.
    let warped = map.interpolate_photo(1.0, 1);
    let row = 20;
    assert_eq!(
        warped.pixel(26, row).map(|p| p[0]),
        Some(10),
        "column 26 should hold source column 10, not whatever the unmapped region wrote"
    );

    // And a column nothing reaches is left at the background.
    assert_eq!(
        warped.pixel(4, row),
        Some([0, 0, 0, 255]),
        "nothing maps onto column 4, so it should be background"
    );
}

/// `f32::round(NaN) as usize` is 0, so an unmapped sample that reaches the write lands on
/// the top left pixel — every unmapped pixel of the photo piled onto one corner. Skipping
/// them has to happen before the arithmetic, and this is what says so.
#[test]
fn an_unmapped_pixel_is_not_scattered_to_the_origin() {
    let (w, h) = (64usize, 48usize);
    let photo = Arc::new(Photo::from_rgba(w, h, vec![200; w * h * 4]).unwrap());

    // Only the bottom right corner of the grid is mapped, and it maps to itself, so
    // nothing legitimately lands anywhere near the origin.
    let mut map = DensePhotoMap::new(photo.clone(), photo.clone(), 9, 7);
    let cell = map.grid_cell_size();
    for y in 5..7 {
        for x in 7..9 {
            map.set_grid_coordinates(x, y, (x * cell) as f32, (y * cell) as f32);
        }
    }

    let warped = map.interpolate_photo(0.5, 1);
    assert_eq!(
        warped.pixel(0, 0),
        Some([0, 0, 0, 255]),
        "the unmapped pixels were scattered onto the origin"
    );
}

/// Reproducibility is a contract, not an accident: same input, same seed, same mapping.
#[test]
fn the_same_seed_reproduces_the_same_mapping() {
    let (a1, b1) = shifted_pair(200, 150, 5, 2);
    let (a2, b2) = shifted_pair(200, 150, 5, 2);

    let first = run(a1, b1, 4242).forward().serialize();
    let second = run(a2, b2, 4242).forward().serialize();

    assert_eq!(
        first, second,
        "identical inputs and seed produced different mappings"
    );
}

/// ...and that the seed is actually load-bearing, so the test above is not passing for
/// the trivial reason that the solver ignores it.
#[test]
fn different_seeds_explore_differently() {
    let (a1, b1) = shifted_pair(200, 150, 5, 2);
    let (a2, b2) = shifted_pair(200, 150, 5, 2);

    assert_ne!(
        run(a1, b1, 1).forward().serialize(),
        run(a2, b2, 999_999).forward().serialize(),
        "the seed had no effect on the result"
    );
}

/// The whole point of `Arc` over `Rc`: a caller can move the work onto another thread.
#[test]
fn a_mapping_can_be_computed_on_a_worker_thread() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    assert_send_sync::<Photo>();
    assert_send_sync::<DensePhotoMap>();
    assert_send_sync::<Correspondence>();
    assert_send_sync::<Error>();
    assert_send::<pixelmap::PixelMapProcessor>();

    let (photo1, photo2) = shifted_pair(200, 150, 4, 2);
    let handle = std::thread::spawn(move || run(photo1, photo2, DEFAULT_SEED).coverage());
    let coverage = handle.join().expect("worker thread panicked");
    assert!(coverage > 0.5, "coverage was only {coverage:.2}");
}

/// Two pairs mapped concurrently must not interfere. This is what the old process-global
/// seed counter made impossible to guarantee.
#[test]
fn concurrent_runs_do_not_influence_each_other() {
    let alone = {
        let (a, b) = shifted_pair(200, 150, 5, 2);
        run(a, b, 77).forward().serialize()
    };

    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(move || {
                let (a, b) = shifted_pair(200, 150, 5, 2);
                run(a, b, 77).forward().serialize()
            })
        })
        .collect();

    for handle in handles {
        let concurrent = handle.join().expect("worker thread panicked");
        assert_eq!(concurrent, alone, "a concurrent run changed the result");
    }
}

/// Runs `builder` on `a`→`b`, `b`→`a` and `a`→`b` again, the photos shared, once without
/// a photo cache and once with one cache for all three, so that the later runs take every
/// working copy from it; returns both sets of forward maps.
fn with_and_without_a_photo_cache(
    builder: pixelmap::Builder,
    a: Photo,
    b: Photo,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let (a, b) = (Arc::new(a), Arc::new(b));
    let cache = pixelmap::PhotoCache::new(usize::MAX);
    let runs = |builder: &pixelmap::Builder| {
        [(&a, &b), (&b, &a), (&a, &b)]
            .map(|(p, q)| {
                let mapping = builder.clone().run(p.clone(), q.clone()).unwrap();
                mapping.forward().serialize()
            })
            .to_vec()
    };
    (runs(&builder), runs(&builder.clone().photo_cache(&cache)))
}

/// A shared photo cache saves work but changes nothing.
#[test]
fn a_photo_cache_does_not_change_the_mapping() {
    let (a, b) = shifted_pair(200, 150, 5, 2);
    let builder = Correspondence::builder().quality(Quality::Medium).seed(9);
    let (without, with) = with_and_without_a_photo_cache(builder, a, b);
    assert_eq!(without, with);
}

/// A round trip through the serialization format must preserve every mapped coordinate.
#[test]
fn serialization_round_trips() {
    let (photo1, photo2) = shifted_pair(200, 150, 5, 2);
    let (p1, p2) = (Arc::new(photo1), Arc::new(photo2));
    let map = Correspondence::builder()
        .seed(DEFAULT_SEED)
        .run(p1.clone(), p2.clone())
        .expect("synthetic photos are valid input")
        .into_parts()
        .0;

    let restored = DensePhotoMap::deserialize(&map.serialize(), p1, p2)
        .expect("a freshly serialized mapping round trips");

    assert_eq!(restored.grid_dimensions(), map.grid_dimensions());
    assert_eq!(restored.grid_cell_size(), map.grid_cell_size());
    let (grid_width, grid_height) = map.grid_dimensions();
    for y in 0..grid_height {
        for x in 0..grid_width {
            let (ax, ay) = map.grid_coordinates(x, y);
            let (bx, by) = restored.grid_coordinates(x, y);
            assert_eq!(ax.is_nan(), bx.is_nan(), "validity differs at ({x}, {y})");
            if !ax.is_nan() {
                assert_eq!((ax, ay), (bx, by), "coordinates differ at ({x}, {y})");
            }
        }
    }
}

/// A small hand-built mapping, cheap enough to serialize in every decoder test below.
fn tiny_map() -> DensePhotoMap {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    let mut map = DensePhotoMap::new(photo.clone(), photo, 5, 4);
    map.set_grid_coordinates(1, 1, 12.0, 34.0);
    map
}

fn photos() -> (Arc<Photo>, Arc<Photo>) {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    (photo.clone(), photo)
}

fn decode(bytes: &[u8]) -> Result<DensePhotoMap, Error> {
    let (p1, p2) = photos();
    DensePhotoMap::deserialize(bytes, p1, p2)
}

/// The error from decoding `bytes`, which every test here expects there to be.
fn decode_err(bytes: &[u8]) -> Error {
    decode(bytes).expect_err("expected a decode error")
}

/// The serialized bytes must be self-describing: anything that is not a mapping written
/// by this crate has to be rejected before it is read as a grid dimension.
#[test]
fn decoding_rejects_data_that_is_not_a_mapping() {
    assert_eq!(decode_err(b""), Error::Decode(DecodeError::NotAMapping));
    assert_eq!(decode_err(b"PX"), Error::Decode(DecodeError::NotAMapping));
    assert_eq!(
        decode_err(b"not a mapping at all, but long enough to hold a header"),
        Error::Decode(DecodeError::NotAMapping)
    );

    // The old headerless format, which began directly with the grid width.
    let mut headerless = Vec::new();
    headerless.extend_from_slice(&5u64.to_le_bytes());
    headerless.extend_from_slice(&4u64.to_le_bytes());
    headerless.extend_from_slice(&16u64.to_le_bytes());
    assert_eq!(
        decode_err(&headerless),
        Error::Decode(DecodeError::NotAMapping)
    );
}

/// A future version of the format must be refused by name, not misread as this one.
#[test]
fn decoding_rejects_an_unsupported_version() {
    let mut bytes = tiny_map().serialize();
    bytes[4..6].copy_from_slice(&99u16.to_le_bytes());

    assert_eq!(
        decode_err(&bytes),
        Error::Decode(DecodeError::UnsupportedVersion {
            found: 99,
            supported: 1,
        })
    );
}

/// Every truncation of a valid encoding must come back as an error. This is the property
/// `DecodeError`'s documentation promises: no input, however malformed, can panic.
#[test]
fn decoding_never_panics_on_a_truncated_mapping() {
    let bytes = tiny_map().serialize();

    for len in 0..bytes.len() {
        let err = decode(&bytes[..len]).expect_err("a truncated mapping is not decodable");
        assert!(
            matches!(
                err,
                Error::Decode(DecodeError::NotAMapping | DecodeError::Truncated { .. })
            ),
            "truncating to {len} bytes gave {err}"
        );
    }

    // Whole and untruncated, it still decodes.
    assert!(decode(&bytes).is_ok());
}

/// Trailing bytes mean the payload does not match the header that describes it, which is
/// a corrupt stream rather than a mapping with something appended.
#[test]
fn decoding_rejects_a_payload_that_does_not_match_the_header() {
    let mut bytes = tiny_map().serialize();
    bytes.push(0);

    assert!(matches!(
        decode_err(&bytes),
        Error::Decode(DecodeError::InvalidHeader { .. })
    ));
}

/// A header can be complete and still describe a grid that cannot exist. Those dimensions
/// are used for indexing, so they are validated before anything is allocated from them.
#[test]
fn decoding_rejects_impossible_grid_dimensions() {
    let with_dimensions = |width: u64, height: u64| {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"PXMP");
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&width.to_le_bytes());
        bytes.extend_from_slice(&height.to_le_bytes());
        bytes.extend_from_slice(&16u64.to_le_bytes());
        bytes
    };

    for (width, height) in [(0, 4), (1, 4), (5, 0)] {
        assert!(
            matches!(
                decode_err(&with_dimensions(width, height)),
                Error::Decode(DecodeError::InvalidHeader { .. })
            ),
            "a {width}x{height} grid was accepted"
        );
    }

    // A grid whose cell count overflows must be rejected on the header alone, without
    // trying to allocate for it.
    assert!(matches!(
        decode_err(&with_dimensions(u64::MAX, u64::MAX)),
        Error::Decode(DecodeError::InvalidHeader { .. })
    ));
}

/// Reading past the right edge of the grid must report "no mapping", not the first cell
/// of the next row. Interpolation samples the corner at `x + 1`, so a flat-index-only
/// bounds check wrapped the whole right-hand column onto the opposite side of the image.
#[test]
fn the_right_edge_does_not_wrap_onto_the_next_row() {
    let photo = Arc::new(Photo::from_rgba(64, 48, vec![0; 64 * 48 * 4]).unwrap());
    let mut map = DensePhotoMap::new(photo.clone(), photo, 9, 7);

    // A distinctive value in the first cell of row 1 — the cell a wrapped read lands on.
    map.set_grid_coordinates(0, 1, 1234.0, 5678.0);

    let (grid_width, _) = map.grid_dimensions();
    let (x, y) = map.grid_coordinates(grid_width, 0);
    assert!(
        x.is_nan() && y.is_nan(),
        "reading past the right edge returned ({x}, {y})"
    );

    // Out-of-range writes are dropped rather than corrupting a wrapped cell.
    map.set_grid_coordinates(grid_width, 0, -1.0, -1.0);
    assert_eq!(map.grid_coordinates(0, 1), (1234.0, 5678.0));
}

/// Bad input is reported, not panicked on. These are the paths a caller is most likely to
/// hit first, so they have to fail in a way that can be handled.
#[test]
fn invalid_input_is_reported_as_an_error() {
    let (good, _) = shifted_pair(64, 64, 2, 2);

    // A buffer that does not match the dimensions it claims.
    assert_eq!(
        Photo::from_rgba(4, 4, vec![0; 10]),
        Err(Error::BufferLength {
            expected: 64,
            actual: 10
        })
    );

    // Photos of different sizes have no common grid to map over.
    let (other, _) = shifted_pair(80, 64, 2, 2);
    assert_eq!(
        correspond(good.clone(), other).unwrap_err(),
        Error::SizeMismatch {
            first: (64, 64),
            second: (80, 64)
        }
    );

    // Too small for the feature detector's sampling disc.
    let tiny = Photo::from_rgba(8, 8, vec![0; 8 * 8 * 4]).unwrap();
    assert_eq!(
        correspond(tiny.clone(), tiny).unwrap_err(),
        Error::PhotoTooSmall {
            dimensions: (8, 8),
            minimum: pixelmap::MIN_DIMENSION
        }
    );

    // A photo with no pixels at all.
    let empty = Photo::from_rgba(0, 0, Vec::new()).unwrap();
    assert_eq!(
        correspond(empty.clone(), empty).unwrap_err(),
        Error::EmptyPhoto
    );

    // Errors are worth printing.
    assert!(!Error::EmptyPhoto.to_string().is_empty());
}

/// `from_rgb` fills in an opaque alpha channel rather than making the caller do it.
#[test]
fn rgb_input_gains_an_opaque_alpha_channel() {
    let photo = Photo::from_rgb(2, 1, &[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(photo.as_rgba(), &[1, 2, 3, 255, 4, 5, 6, 255]);
    assert_eq!(photo.pixel(1, 0), Some([4, 5, 6, 255]));
    assert_eq!(
        photo.pixel(2, 0),
        None,
        "out-of-bounds reads are None, not a sentinel"
    );
    assert!(Photo::from_rgb(2, 1, &[1, 2, 3]).is_err());
}

/// Upscaling used to divide by zero at a factor of two or more, which the `Low` schedule
/// reaches for any photo under 200 px wide.
#[test]
fn small_photos_do_not_panic_when_the_schedule_upscales_them() {
    let (photo1, photo2) = shifted_pair(64, 48, 3, 2);
    let mapping = correspond(photo1, photo2).expect("small photos are still valid input");
    assert!(
        mapping.working_scale() > 1.0,
        "this case should be an upscale"
    );
}

/// `Medium` and `High` match features at 800 and 1600 px and then run their first steps
/// at 400 px. Carried down to the coarser grid, the last column and row of the finer one
/// round up to a node at the photo's far edge, one cell past the grid. The solver has
/// always skipped those, but it also had a `debug_assert!` saying it could not happen, so
/// any build with debug assertions panicked on a photo 800 px wide or more.
#[test]
fn a_step_coarser_than_the_map_it_starts_from_does_not_panic() {
    let (photo1, photo2) = shifted_pair(800, 600, 6, 4);
    let mapping = Correspondence::builder()
        .quality(Quality::Medium)
        .run(photo1, photo2)
        .expect("synthetic photos are valid input");
    assert!(
        mapping.coverage() > 0.5,
        "coverage was only {:.2}",
        mapping.coverage()
    );
}

/// A callback that asks to stop abandons the run, and says so with `None` rather than an
/// error: nothing about the input was wrong.
#[test]
fn a_run_stops_when_the_callback_breaks() {
    let (photo1, photo2) = shifted_pair(64, 48, 3, 2);
    let mut seen = 0;
    let mapping = Correspondence::builder()
        .run_with_control(photo1, photo2, |_| {
            seen += 1;
            ControlFlow::Break(())
        })
        .expect("stopping is not a failure of the input");

    assert!(mapping.is_none(), "a stopped run has no mapping to give");
    assert_eq!(seen, 1, "the run should stop at the first opportunity");
}

/// Stopping partway through the schedule works too, not only before the first step.
#[test]
fn a_run_can_be_stopped_partway_through_the_schedule() {
    let (photo1, photo2) = shifted_pair(64, 48, 3, 2);
    let mut seen = 0;
    let mapping = Correspondence::builder()
        .run_with_control(photo1, photo2, |p| {
            seen += 1;
            if p.step >= 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .expect("stopping is not a failure of the input");

    assert!(mapping.is_none());
    assert_eq!(seen, 3);
}

/// `run_with_progress` delegates to `run_with_control` with a callback that never breaks,
/// and relies on that to unwrap the result. Guard both halves of that: the run finishes,
/// and it still gives the same mapping as the plain form.
#[test]
fn a_callback_that_never_breaks_finishes_the_run() {
    let (photo1, photo2) = shifted_pair(64, 48, 3, 2);
    let controlled = Correspondence::builder()
        .seed(DEFAULT_SEED)
        .run_with_control(
            photo1.clone(),
            photo2.clone(),
            |_| ControlFlow::Continue(()),
        )
        .expect("synthetic photos are valid input")
        .expect("a callback that never breaks cannot stop the run");
    let plain = run(photo1, photo2, DEFAULT_SEED);

    assert_eq!(
        controlled.forward().grid_dimensions(),
        plain.forward().grid_dimensions()
    );
    assert_eq!(controlled.coverage(), plain.coverage());
    assert_eq!(controlled.lookup(20.0, 15.0), plain.lookup(20.0, 15.0));
}

/// The progress callback fires once per schedule step, and reaches 1.0.
#[test]
fn progress_is_reported_for_every_step() {
    let (photo1, photo2) = shifted_pair(64, 48, 3, 2);
    let mut seen = Vec::new();
    Correspondence::builder()
        .run_with_progress(photo1, photo2, |p| {
            seen.push((p.step, p.total, p.fraction()))
        })
        .unwrap();

    assert_eq!(
        seen.len(),
        seen[0].1,
        "expected one callback per reported step"
    );
    assert_eq!(seen.first().unwrap().0, 1);
    assert_eq!(
        seen.last().unwrap().2,
        1.0,
        "the last callback should report completion"
    );
    assert!(
        seen.windows(2).all(|w| w[0].0 < w[1].0),
        "steps must increase"
    );
}

/// Filling final holes from earlier widths can only add cells, and keeps the known
/// translation.
#[test]
fn hole_filling_keeps_the_translation() {
    use pixelmap::{FillMode, IterationParams};
    let step = |photo_width, clean_max_dist| IterationParams {
        photo_width,
        grid_cell_size: 5,
        neighborhood_radius: 5,
        smooth_iterations: 2,
        clean_max_dist,
    };
    let schedule = vec![
        step(200, 3.0),
        step(200, 2.0),
        step(400, 1.0),
        step(400, 2.0),
    ];
    let mapping = |fill| {
        let (a, b) = shifted_pair(400, 240, 8, 4);
        Correspondence::builder()
            .quality(Quality::Medium)
            .schedule(schedule.clone())
            .fill_mode(fill)
            .run(a, b)
            .expect("synthetic photos are valid input")
    };
    let off = mapping(FillMode::Off);
    let filled = mapping(FillMode::Plain);
    assert!(filled.coverage() >= off.coverage());
    let (x, y) = filled.lookup(200.0, 120.0).expect("the centre is mapped");
    assert!(
        (x - 192.0).abs() < 1.5 && (y - 116.0).abs() < 1.5,
        "({x}, {y})"
    );
}

/// Above `Low`, no step works wider than the photos, and `Ultra` adds its 3200 px steps
/// only for photos wider than `High`'s 1600 px.
#[test]
fn schedules_fit_the_photo_width() {
    let widths = |q: Quality, w: usize| -> Vec<usize> {
        q.steps_for(w).iter().map(|s| s.photo_width).collect()
    };
    for q in Quality::ALL {
        assert_eq!(
            widths(q, 10_000),
            widths_of(q.steps()),
            "{q} on a wide photo"
        );
    }
    assert_eq!(
        widths(Quality::Low, 300),
        vec![400; 4],
        "Low is left as it was"
    );
    assert!(widths(Quality::Medium, 600).iter().all(|&w| w <= 600));
    assert_eq!(widths(Quality::High, 1000).last(), Some(&1000));
    for w in [700, 1600] {
        assert_eq!(Quality::Ultra.steps_for(w), Quality::High.steps_for(w));
    }
    let ultra = widths(Quality::Ultra, 2400);
    assert_eq!(ultra.len(), Quality::High.steps().len() + 2);
    assert_eq!(&ultra[ultra.len() - 3..], &[1600, 2400, 2400]);
    assert_eq!(widths(Quality::Ultra, 5000).last(), Some(&3200));
}

fn widths_of(steps: &[pixelmap::IterationParams]) -> Vec<usize> {
    steps.iter().map(|s| s.photo_width).collect()
}

#[test]
fn ultra_parses_and_the_higher_presets_fill_by_default() {
    use pixelmap::FillMode;
    assert_eq!("ultra".parse::<Quality>(), Ok(Quality::Ultra));
    assert_eq!(Quality::Ultra.to_string(), "ultra");
    assert_eq!(Quality::Low.fill_mode(), FillMode::Off);
    for q in [Quality::Medium, Quality::High, Quality::Ultra] {
        assert_eq!(q.fill_mode(), FillMode::Plain, "{q}");
    }
}

/// The preset's fill mode applies unless the caller overrides it.
#[test]
fn the_fill_mode_defaults_to_the_presets() {
    use pixelmap::FillMode;
    let run = |fill: Option<FillMode>| {
        let (a, b) = shifted_pair(320, 200, 6, 3);
        let builder = Correspondence::builder().quality(Quality::Medium);
        let builder = match fill {
            Some(f) => builder.fill_mode(f),
            None => builder,
        };
        let m = builder.run(a, b).expect("synthetic photos are valid input");
        let (gw, gh) = m.forward().dimensions();
        let mut bits = Vec::new();
        for y in 0..gh {
            for x in 0..gw {
                let (u, v) = m.forward().grid_coordinates(x, y);
                bits.extend([u.to_bits(), v.to_bits()]);
            }
        }
        bits
    };
    let default = run(None);
    assert_eq!(default, run(Some(FillMode::Plain)));
}

/// The forward map and the comparison count of a `Low` run over a shifted pair, built by
/// `configure`, for comparing runs that should or should not agree.
fn low_run(configure: impl Fn(pixelmap::Builder) -> pixelmap::Builder) -> (Vec<u8>, usize) {
    let (a, b) = shifted_pair(240, 160, 6, 3);
    let mapping = configure(Correspondence::builder().quality(Quality::Low))
        .run(a, b)
        .expect("synthetic photos are valid input");
    (mapping.forward().serialize(), mapping.comparisons())
}

/// Setting the radii to the presets' own 5 changes nothing, bit for bit.
#[test]
fn a_neighborhood_radius_of_5_is_the_default() {
    let default = low_run(|b| b);
    assert_eq!(default, low_run(|b| b.neighborhood_radius(5)));
    assert_eq!(default, low_run(|b| b.init_neighborhood_radius(5)));
}

/// Both radii reach the solver, and a larger disc still recovers the translation.
#[test]
fn the_neighborhood_radii_change_the_mapping() {
    let default = low_run(|b| b);
    let init_only = low_run(|b| b.init_neighborhood_radius(9));
    let every_solve = low_run(|b| b.neighborhood_radius(9));
    assert_ne!(default, init_only, "the init radius had no effect");
    assert_ne!(default, every_solve, "the step radius had no effect");
    assert_ne!(init_only, every_solve, "the steps ignored the radius");
    // `neighborhood_radius` covers the init solve too, unless it is set apart.
    assert_eq!(
        every_solve,
        low_run(|b| b.neighborhood_radius(9).init_neighborhood_radius(9))
    );
    assert_ne!(
        every_solve,
        low_run(|b| b.neighborhood_radius(9).init_neighborhood_radius(5))
    );

    let (a, b) = shifted_pair(240, 160, 6, 3);
    let mapping = Correspondence::builder()
        .quality(Quality::Low)
        .neighborhood_radius(9)
        .run(a, b)
        .expect("synthetic photos are valid input");
    let (x, y) = mapping.lookup(120.0, 80.0).expect("the centre is mapped");
    assert!(
        (x - 114.0).abs() < 1.5 && (y - 77.0).abs() < 1.5,
        "expected (114, 77), got ({x}, {y})"
    );
}

/// `neighborhood_radius` replaces the radius of an explicit schedule's steps.
#[test]
fn the_neighborhood_radius_overrides_an_explicit_schedule() {
    use pixelmap::IterationParams;
    let schedule = |neighborhood_radius| {
        [3.0, 2.0, 1.0].map(|clean_max_dist| IterationParams {
            photo_width: 240,
            grid_cell_size: 5,
            neighborhood_radius,
            smooth_iterations: 2,
            clean_max_dist,
        })
    };
    assert_eq!(
        low_run(|b| b.schedule(schedule(7)).init_neighborhood_radius(7)),
        low_run(|b| b.schedule(schedule(5)).neighborhood_radius(7)),
    );
}

#[test]
#[should_panic(expected = "neighborhood radius must be in")]
fn a_zero_neighborhood_radius_is_rejected() {
    let _ = Correspondence::builder().neighborhood_radius(0);
}

#[test]
#[should_panic(expected = "neighborhood radius must be in")]
fn an_init_radius_beyond_the_maximum_is_rejected() {
    let _ =
        Correspondence::builder().init_neighborhood_radius(pixelmap::MAX_NEIGHBORHOOD_RADIUS + 1);
}

/// A schedule step past the limit would overflow the score sums, so it panics rather
/// than quietly mapping garbage.
#[test]
#[should_panic(expected = "neighborhood radius must be at most")]
fn a_schedule_radius_beyond_the_maximum_is_rejected() {
    let step = pixelmap::IterationParams {
        photo_width: 240,
        grid_cell_size: 5,
        neighborhood_radius: pixelmap::MAX_NEIGHBORHOOD_RADIUS + 1,
        smooth_iterations: 2,
        clean_max_dist: 2.0,
    };
    low_run(|b| b.schedule(vec![step]));
}

/// The largest radius allowed runs.
#[test]
fn the_maximum_neighborhood_radius_runs() {
    low_run(|b| b.neighborhood_radius(pixelmap::MAX_NEIGHBORHOOD_RADIUS));
}

/// The CUDA engine, through the public API. Each test passes trivially, with a note,
/// where there is no device.
#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use pixelmap::Gpu;

    fn device() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(e) => {
                eprintln!("skipped, no usable CUDA device: {e}");
                None
            }
        }
    }

    fn run_on(gpu: &Gpu, photo1: Photo, photo2: Photo, seed: u64) -> Correspondence {
        Correspondence::builder()
            .quality(Quality::Low)
            .seed(seed)
            .gpu(gpu.clone())
            .run(photo1, photo2)
            .expect("synthetic photos are valid input")
    }

    /// A shared photo cache changes nothing on the device either, where it also keeps
    /// the copies uploaded.
    #[test]
    fn a_photo_cache_does_not_change_the_gpus_mapping() {
        let Some(gpu) = device() else { return };
        let (a, b) = shifted_pair(200, 150, 5, 2);
        let builder = Correspondence::builder()
            .quality(Quality::Medium)
            .seed(9)
            .gpu(gpu);
        let (without, with) = with_and_without_a_photo_cache(builder, a, b);
        assert_eq!(without, with);
    }

    /// The headline claim holds on the device: a known translation comes back.
    #[test]
    fn the_gpu_recovers_a_known_translation() {
        let Some(gpu) = device() else { return };
        let (photo1, photo2) = shifted_pair(420, 300, 6, 3);
        let mapping = run_on(&gpu, photo1, photo2, DEFAULT_SEED);
        let (mut sum_dx, mut sum_dy, mut mapped, mut sampled) = (0.0f64, 0.0f64, 0usize, 0usize);
        for y in (0..300).step_by(3) {
            for x in (0..420).step_by(3) {
                sampled += 1;
                if let Some((mx, my)) = mapping.lookup(x as f32, y as f32) {
                    sum_dx += (mx - x as f32) as f64;
                    sum_dy += (my - y as f32) as f64;
                    mapped += 1;
                }
            }
        }
        assert!(
            mapped * 10 > sampled * 8,
            "only {mapped} of {sampled} mapped"
        );
        let (dx, dy) = (sum_dx / mapped as f64, sum_dy / mapped as f64);
        assert!(
            (dx + 6.0).abs() < 0.5 && (dy + 3.0).abs() < 0.5,
            "recovered ({dx:.2}, {dy:.2})"
        );
        assert!(mapping.comparisons() > 0);
    }

    /// Reproducibility holds on the device too, although its threads finish in a
    /// different order every run.
    #[test]
    fn the_gpu_reproduces_its_mapping() {
        let Some(gpu) = device() else { return };
        let (a1, b1) = shifted_pair(200, 150, 5, 2);
        let (a2, b2) = shifted_pair(200, 150, 5, 2);
        assert_eq!(
            run_on(&gpu, a1, b1, 4242).forward().serialize(),
            run_on(&gpu, a2, b2, 4242).forward().serialize(),
            "identical inputs and seed produced different mappings"
        );
    }
}

/// Photo 2 is photo 1 moved and recoloured by a known offset per channel, so every patch
/// should report that offset; and recording the colours changes nothing about the map.
#[test]
fn patch_colours_recover_a_known_colour_shift() {
    let (w, h) = (420usize, 300usize);
    let (photo1, photo2) = shifted_pair(w, h, 6, 3);
    let offset = [12i32, -7, 3];
    let mut data = photo2.as_rgba().to_vec();
    for px in data.chunks_exact_mut(4) {
        for c in 0..3 {
            px[c] = (px[c] as i32 + offset[c]).clamp(0, 255) as u8;
        }
    }
    let photo2 = Photo::from_rgba(w, h, data).unwrap();

    let plain = run(photo1.clone(), photo2.clone(), DEFAULT_SEED);
    assert!(
        plain.patch_colours().is_none(),
        "recorded without being asked to"
    );
    let recorded = Correspondence::builder()
        .quality(Quality::Low)
        .record_patch_colours(true)
        .run(photo1, photo2)
        .unwrap();
    assert_eq!(
        plain.forward().serialize(),
        recorded.forward().serialize(),
        "recording the colours changed the mapping"
    );

    let colours = recorded
        .patch_colours()
        .expect("asked for the patch colours");
    assert_eq!(
        colours.grid_dimensions(),
        recorded.forward().grid_dimensions()
    );
    let (gw, gh) = colours.grid_dimensions();
    let mut deltas: [Vec<f32>; 3] = Default::default();
    for y in 0..gh {
        for x in 0..gw {
            let mapped = !recorded.forward().grid_coordinates(x, y).0.is_nan();
            match colours.get(x, y) {
                Some(p) => {
                    assert!(mapped, "cell ({x}, {y}) has colours but no mapping");
                    for c in 0..3 {
                        deltas[c].push(p.delta[c]);
                    }
                }
                None => assert!(!mapped, "mapped cell ({x}, {y}) has no colours"),
            }
        }
    }
    assert!(
        deltas[0].len() > gw * gh / 2,
        "only {} patches",
        deltas[0].len()
    );
    for c in 0..3 {
        let d = &mut deltas[c];
        d.sort_by(|a, b| a.total_cmp(b));
        let median = d[d.len() / 2];
        // Clipping at 0 and 255 pulls a few patches short of the offset.
        assert!(
            (median - offset[c] as f32).abs() < 0.5,
            "channel {c}: median delta {median:.2}, expected {}",
            offset[c]
        );
    }
}
