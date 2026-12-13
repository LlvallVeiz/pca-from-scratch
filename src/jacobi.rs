//! Eigendecomposition of a real symmetric matrix by cyclic Jacobi rotations.
//!
//! Each sweep visits every off-diagonal pair (p, q) and applies the Givens
//! rotation J that zeroes a[p][q]:  A <- J^T A J,  V <- V J.  The Frobenius
//! norm of the off-diagonal part shrinks quadratically near convergence, so
//! a handful of sweeps drives it below 1e-12 for the small matrices PCA on
//! tabular data produces.  On exit diag(A) holds the eigenvalues and the
//! columns of V the matching orthonormal eigenvectors.

use crate::matrix::{identity, Matrix};

pub struct Eigen {
    /// Eigenvalues, in the order produced (not sorted).
    pub values: Vec<f64>,
    /// `vectors[i]` is the unit eigenvector for `values[i]` (as a row).
    pub vectors: Matrix,
    pub sweeps: usize,
    /// Final off-diagonal Frobenius norm.
    pub off_diagonal_norm: f64,
}

#[allow(clippy::needless_range_loop)]
fn off_norm(a: &Matrix) -> f64 {
    let n = a.len();
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i != j {
                s += a[i][j] * a[i][j];
            }
        }
    }
    s.sqrt()
}

#[allow(clippy::needless_range_loop)] // index arithmetic IS the algorithm here
pub fn symmetric_eigen(input: &Matrix) -> Eigen {
    let n = input.len();
    assert!(n > 0 && input.iter().all(|r| r.len() == n), "matrix must be square");
    let mut a = input.clone();
    let mut v = identity(n);
    let tol = 1e-13;
    let max_sweeps = 100;
    let mut sweeps = 0;

    while sweeps < max_sweeps && off_norm(&a) > tol {
        sweeps += 1;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                // Rotation angle: t solves t^2 + 2*t*tau - 1 = 0 with
                // tau = (a_qq - a_pp) / (2 a_pq); take the smaller root
                // for numerical stability (Golub & Van Loan, Alg. 8.4.1).
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // A <- J^T A J, applied as column then row updates.
                for k in 0..n {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                // V <- V J accumulates the eigenvectors.
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    // Columns of V are eigenvectors; expose them as rows.
    let vectors: Matrix = (0..n).map(|i| (0..n).map(|k| v[k][i]).collect()).collect();
    Eigen {
        values,
        vectors,
        sweeps,
        off_diagonal_norm: off_norm(&a),
    }
}
