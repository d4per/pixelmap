//! [`PhotoCache`]: working-resolution copies of photos, kept across runs.

use crate::photo::Photo;
use std::sync::{Arc, Mutex, Weak};

/// The scaled copies of photos that runs work on, kept so that later runs on the same
/// photos reuse them rather than scale them again.
///
/// Every run scales both of its photos down to each width its schedule works at, from
/// full resolution. Mapping the same photo against several others, as a reconstruction
/// from many photos does, repeats that work for every pair; at [`Quality::High`] it is
/// about a fifth of a pair's time on a GPU. Pass one cache to all of those runs with
/// [`Builder::photo_cache`]: a photo is then scaled to each width once. On a GPU the
/// copies also stay on the device, uploaded once, for as long as the cache holds them.
///
/// A photo is recognised by its allocation, the `Arc<Photo>` the runs are given, not by
/// its contents: pass the same `Arc` (or clones of it) to every run. The cache does not
/// keep the originals alive.
///
/// The copies are held until the cache is dropped, or until they exceed its budget, in
/// which case the least recently used go first. Cloning a cache gives another handle to
/// the same copies. Results do not depend on the cache: a run gives the same mapping
/// with or without one.
///
/// [`Quality::High`]: crate::Quality::High
/// [`Builder::photo_cache`]: crate::Builder::photo_cache
#[derive(Clone)]
pub struct PhotoCache {
    inner: Arc<Mutex<Entries>>,
}

struct Entries {
    /// Copies by (original, width), least recently used first.
    entries: Vec<Entry>,
    max_bytes: usize,
}

struct Entry {
    source: Weak<Photo>,
    width: usize,
    scaled: Arc<Photo>,
}

impl PhotoCache {
    /// A cache that holds at most `max_bytes` of scaled copies. A copy takes four bytes a
    /// pixel: one photo at the widths of [`Quality::High`](crate::Quality::High), 400 to
    /// 1600 px, takes about 18 MB at 4:3, and [`Quality::Ultra`](crate::Quality::Ultra)
    /// adds a 3200 px copy, about 55 MB more.
    pub fn new(max_bytes: usize) -> Self {
        PhotoCache {
            inner: Arc::new(Mutex::new(Entries {
                entries: Vec::new(),
                max_bytes,
            })),
        }
    }

    /// `source` scaled to `width`: the copy made before, or a new one, kept.
    pub(crate) fn scaled(&self, source: &Arc<Photo>, width: usize) -> Arc<Photo> {
        let found = {
            let mut cache = self.lock();
            cache.entries.retain(|e| e.source.strong_count() > 0);
            let at = cache.entries.iter().position(|e| {
                e.width == width && std::ptr::eq(e.source.as_ptr(), Arc::as_ptr(source))
            });
            at.map(|at| {
                let entry = cache.entries.remove(at);
                let scaled = entry.scaled.clone();
                cache.entries.push(entry);
                scaled
            })
        };
        if let Some(scaled) = found {
            return scaled;
        }
        // Scaled outside the lock, so that runs on other threads are not held up. Two of
        // them scaling the same copy at once both keep theirs; only the first is cached.
        let scaled = Arc::new(source.scaled_to_width(width));
        let mut cache = self.lock();
        let known = cache
            .entries
            .iter()
            .any(|e| e.width == width && std::ptr::eq(e.source.as_ptr(), Arc::as_ptr(source)));
        if !known {
            cache.entries.push(Entry {
                source: Arc::downgrade(source),
                width,
                scaled: scaled.clone(),
            });
            let mut held: usize = cache.entries.iter().map(|e| bytes(&e.scaled)).sum();
            while held > cache.max_bytes && !cache.entries.is_empty() {
                held -= bytes(&cache.entries.remove(0).scaled);
            }
        }
        scaled
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Entries> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How many copies the cache holds.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().entries.len()
    }
}

impl std::fmt::Debug for PhotoCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cache = self.lock();
        f.debug_struct("PhotoCache")
            .field("copies", &cache.entries.len())
            .field(
                "bytes",
                &cache
                    .entries
                    .iter()
                    .map(|e| bytes(&e.scaled))
                    .sum::<usize>(),
            )
            .field("max_bytes", &cache.max_bytes)
            .finish()
    }
}

fn bytes(photo: &Photo) -> usize {
    photo.img_data.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(width: usize, height: usize, seed: u8) -> Arc<Photo> {
        let data = (0..width * height * 4)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        Arc::new(Photo::from_rgba(width, height, data).unwrap())
    }

    #[test]
    fn a_copy_is_made_once_and_equals_a_fresh_one() {
        let cache = PhotoCache::new(usize::MAX);
        let (a, b) = (photo(64, 48, 1), photo(64, 48, 2));
        let first = cache.scaled(&a, 32);
        assert!(Arc::ptr_eq(&first, &cache.scaled(&a, 32)));
        assert!(Arc::ptr_eq(&first, &cache.scaled(&a.clone(), 32)));
        assert_eq!(first.img_data, a.scaled_to_width(32).img_data);
        // Another width, or another photo, is another copy.
        assert!(!Arc::ptr_eq(&first, &cache.scaled(&a, 16)));
        assert_eq!(
            cache.scaled(&b, 32).img_data,
            b.scaled_to_width(32).img_data
        );
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn the_least_recently_used_copies_go_past_the_budget() {
        // Each 32 px copy of a 64×48 photo takes 32×24×4 bytes.
        let copy = 32 * 24 * 4;
        let cache = PhotoCache::new(2 * copy);
        let (a, b, c) = (photo(64, 48, 1), photo(64, 48, 2), photo(64, 48, 3));
        let a32 = cache.scaled(&a, 32);
        cache.scaled(&b, 32);
        cache.scaled(&a, 32); // a is now the most recently used
        cache.scaled(&c, 32); // so b goes
        assert_eq!(cache.len(), 2);
        assert!(Arc::ptr_eq(&a32, &cache.scaled(&a, 32)));
        assert_eq!(cache.len(), 2);
        cache.scaled(&b, 32); // made again; c goes
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn copies_of_a_dropped_photo_are_let_go() {
        let cache = PhotoCache::new(usize::MAX);
        let (a, b) = (photo(64, 48, 1), photo(64, 48, 2));
        cache.scaled(&a, 32);
        drop(a);
        cache.scaled(&b, 32);
        assert_eq!(cache.len(), 1);
    }
}
