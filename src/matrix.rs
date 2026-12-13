//! Minimal dense-matrix helpers on `Vec<Vec<f64>>` (row-major).
//! Only what PCA needs — no attempt at a general linear-algebra library.

pub type Matrix = Vec<Vec<f64>>;

pub fn zeros(rows: usize, cols: usize) -> Matrix {
    vec![vec![0.0; cols]; rows]
}

pub fn identity(n: usize) -> Matrix {
    let mut m = zeros(n, n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

#[allow(clippy::needless_range_loop)]
pub fn transpose(a: &Matrix) -> Matrix {
    let rows = a.len();
    let cols = a.first().map_or(0, |r| r.len());
    let mut out = zeros(cols, rows);
    for i in 0..rows {
        for j in 0..cols {
            out[j][i] = a[i][j];
        }
    }
    out
}

pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    let rows = a.len();
    let inner = b.len();
    let cols = b.first().map_or(0, |r| r.len());
    let mut out = zeros(rows, cols);
    for i in 0..rows {
        for k in 0..inner {
            let aik = a[i][k];
            if aik != 0.0 {
                for j in 0..cols {
                    out[i][j] += aik * b[k][j];
                }
            }
        }
    }
    out
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Column means of a data matrix (one mean per feature).
pub fn column_means(x: &Matrix) -> Vec<f64> {
    let n = x.len();
    let d = x.first().map_or(0, |r| r.len());
    let mut means = vec![0.0; d];
    for row in x {
        for j in 0..d {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m /= n as f64;
    }
    means
}

/// Subtract the per-feature mean from every row.
pub fn center(x: &Matrix, means: &[f64]) -> Matrix {
    x.iter()
        .map(|row| row.iter().zip(means).map(|(v, m)| v - m).collect())
        .collect()
}

/// Sample covariance `Xc^T Xc / (n - 1)` of already-centered data.
#[allow(clippy::needless_range_loop)]
pub fn covariance(centered: &Matrix) -> Matrix {
    let n = centered.len();
    assert!(n >= 2, "covariance needs at least 2 samples");
    let d = centered[0].len();
    let mut cov = zeros(d, d);
    for row in centered {
        for i in 0..d {
            for j in i..d {
                cov[i][j] += row[i] * row[j];
            }
        }
    }
    let denom = (n - 1) as f64;
    for i in 0..d {
        for j in i..d {
            cov[i][j] /= denom;
            cov[j][i] = cov[i][j];
        }
    }
    cov
}
