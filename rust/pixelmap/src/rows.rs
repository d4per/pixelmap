//! Loops over the rows of a grid, or the items of a slice, that run on rayon's pool under
//! the `parallel` feature and one after the other without it (the configuration a
//! `wasm32-unknown-unknown` build uses).
//!
//! Every item is computed exactly as the serial loop computed it, and results come back
//! in order, so the parallel loops change only when the work happens, never its outcome.

/// Calls `f(row, values)` for every `row_len`-long row of `data`, in any order.
pub(crate) fn for_each_row<T: Send>(
    data: &mut [T],
    row_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    if row_len == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(row_len)
            .enumerate()
            .for_each(|(y, row)| f(y, row));
    }
    #[cfg(not(feature = "parallel"))]
    for (y, row) in data.chunks_mut(row_len).enumerate() {
        f(y, row);
    }
}

/// `f(row)` for every row `0..rows`, in row order.
pub(crate) fn map_rows<R: Send>(rows: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..rows).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..rows).map(f).collect()
    }
}

/// `f(item)` for every item of `items`, in order, the pairs it returns split into two
/// vectors.
pub(crate) fn map_unzip<T: Sync, A: Send, B: Send>(
    items: &[T],
    f: impl Fn(&T) -> (A, B) + Sync + Send,
) -> (Vec<A>, Vec<B>) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        items.par_iter().map(f).unzip()
    }
    #[cfg(not(feature = "parallel"))]
    {
        items.iter().map(f).unzip()
    }
}
