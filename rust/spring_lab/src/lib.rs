//! A damped particle system with springs that refines pixelmap's map; see [`relax`].
//!
//! The `spring_lab` binary measures it on the benchmark datasets; `spring_gui` lets you
//! play with it.

pub mod colour;
pub mod field;
pub mod pipeline;
pub mod relax;
pub mod suspect;

#[cfg(test)]
mod tests;
