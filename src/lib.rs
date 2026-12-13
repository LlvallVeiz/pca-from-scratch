//! Principal Component Analysis from first principles, std-only Rust.
//!
//! Pipeline: center the data, build the sample covariance matrix,
//! eigendecompose it with cyclic Jacobi rotations (implemented from
//! scratch in [`jacobi`]), then project / reconstruct / whiten with the
//! resulting orthonormal components.

pub mod data;
pub mod jacobi;
pub mod matrix;
pub mod pca;
pub mod rng;

pub use pca::Pca;
