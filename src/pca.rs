//! The PCA model: fit on a data matrix, then transform / reconstruct / whiten.

use crate::jacobi::symmetric_eigen;
use crate::matrix::{center, column_means, covariance, dot, Matrix};

pub struct Pca {
    pub mean: Vec<f64>,
    /// Eigenvalues of the covariance matrix, descending (= variance per PC).
    pub eigenvalues: Vec<f64>,
    /// `components[i]` is the i-th principal axis (unit vector, sign fixed so
    /// its largest-magnitude entry is positive — deterministic output).
    pub components: Matrix,
    pub explained_variance_ratio: Vec<f64>,
    pub jacobi_sweeps: usize,
}

impl Pca {
    pub fn fit(x: &Matrix) -> Self {
        assert!(x.len() >= 2, "PCA needs at least 2 samples");
        let mean = column_means(x);
        let centered = center(x, &mean);
        let cov = covariance(&centered);
        let eigen = symmetric_eigen(&cov);

        let mut order: Vec<usize> = (0..eigen.values.len()).collect();
        order.sort_by(|&i, &j| eigen.values[j].partial_cmp(&eigen.values[i]).unwrap());

        // Covariance is PSD; clamp tiny negative eigenvalues from rounding.
        let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.values[i].max(0.0)).collect();
        let components: Matrix = order
            .iter()
            .map(|&i| {
                let mut v = eigen.vectors[i].clone();
                let pivot = v
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if v[pivot] < 0.0 {
                    for e in &mut v {
                        *e = -*e;
                    }
                }
                v
            })
            .collect();

        let total: f64 = eigenvalues.iter().sum();
        let explained_variance_ratio = if total > 0.0 {
            eigenvalues.iter().map(|e| e / total).collect()
        } else {
            vec![0.0; eigenvalues.len()]
        };

        Self {
            mean,
            eigenvalues,
            components,
            explained_variance_ratio,
            jacobi_sweeps: eigen.sweeps,
        }
    }

    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    pub fn cumulative_ratio(&self) -> Vec<f64> {
        let mut acc = 0.0;
        self.explained_variance_ratio
            .iter()
            .map(|r| {
                acc += r;
                acc
            })
            .collect()
    }

    /// Smallest k whose cumulative explained variance reaches `threshold`.
    pub fn components_for(&self, threshold: f64) -> usize {
        for (i, c) in self.cumulative_ratio().iter().enumerate() {
            if *c >= threshold {
                return i + 1;
            }
        }
        self.n_features()
    }

    /// Project rows onto the first `k` principal axes.
    pub fn transform(&self, x: &Matrix, k: usize) -> Matrix {
        let centered = center(x, &self.mean);
        centered
            .iter()
            .map(|row| self.components[..k].iter().map(|c| dot(row, c)).collect())
            .collect()
    }

    /// Map scores on the first `k` axes back to feature space (mean re-added).
    pub fn inverse_transform(&self, scores: &Matrix, k: usize) -> Matrix {
        scores
            .iter()
            .map(|score| {
                let mut row = self.mean.clone();
                for (j, comp) in self.components[..k].iter().enumerate() {
                    for f in 0..row.len() {
                        row[f] += score[j] * comp[f];
                    }
                }
                row
            })
            .collect()
    }

    /// Mean squared reconstruction error per entry when keeping `k` PCs.
    /// Theory: equals (sum of discarded eigenvalues) / d.
    pub fn reconstruction_mse(&self, x: &Matrix, k: usize) -> f64 {
        let rebuilt = self.inverse_transform(&self.transform(x, k), k);
        let mut sse = 0.0;
        for (orig, rec) in x.iter().zip(&rebuilt) {
            for (a, b) in orig.iter().zip(rec) {
                sse += (a - b) * (a - b);
            }
        }
        sse / (x.len() * self.n_features()) as f64
    }

    /// Whitened scores: project on all axes and scale each PC to unit
    /// variance, so the transformed covariance is the identity.
    pub fn whiten(&self, x: &Matrix) -> Matrix {
        let scores = self.transform(x, self.n_features());
        scores
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(&self.eigenvalues)
                    .map(|(s, lam)| if *lam > 1e-12 { s / lam.sqrt() } else { 0.0 })
                    .collect()
            })
            .collect()
    }
}
