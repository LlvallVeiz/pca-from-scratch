//! Deterministic synthetic data with known latent structure.
//!
//! Three classes in 6 features, generated from two latent factors:
//!   x = center_class + f1 * loading1 + f2 * loading2 + noise
//! so the true signal lives near a 2-D plane and PCA should find that
//! PC1+PC2 carry most of the variance. Class centers differ mainly along
//! loading1, which is why the PC1/PC2 scatter separates the classes.

use crate::matrix::Matrix;
use crate::rng::Rng;

pub struct Dataset {
    pub x: Matrix,
    pub labels: Vec<usize>,
    pub feature_names: Vec<&'static str>,
}

pub fn correlated_clusters(seed: u64, per_class: usize) -> Dataset {
    let loading1 = [1.6, 1.4, 1.2, 0.9, 0.6, 0.3];
    let loading2 = [0.2, -0.5, 0.8, 1.1, -0.7, 0.4];
    let centers = [-2.2, 0.0, 2.2]; // offset along loading1, per class
    let mut rng = Rng::new(seed);
    let mut x = Vec::new();
    let mut labels = Vec::new();
    for (class, &offset) in centers.iter().enumerate() {
        for _ in 0..per_class {
            let f1 = offset + 0.55 * rng.gaussian();
            let f2 = 0.9 * rng.gaussian();
            let row: Vec<f64> = (0..6)
                .map(|j| f1 * loading1[j] + f2 * loading2[j] + 0.35 * rng.gaussian())
                .collect();
            x.push(row);
            labels.push(class);
        }
    }
    Dataset {
        x,
        labels,
        feature_names: vec!["f0", "f1", "f2", "f3", "f4", "f5"],
    }
}

/// The hand-checkable 2-D example used in the README and tests:
/// points (1,2), (3,4), (5,6) — perfectly correlated, covariance
/// [[4,4],[4,4]], eigenvalues 8 and 0, PC1 = (1,1)/sqrt(2).
pub fn hand_example() -> Matrix {
    vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]
}
