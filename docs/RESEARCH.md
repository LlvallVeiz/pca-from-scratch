# Research notes — PCA from scratch

## What PCA is

Principal Component Analysis finds the orthonormal directions along which a
dataset varies most. Projecting onto the top-k directions gives the best
rank-k approximation of the (centered) data in the least-squares sense —
equivalently, it minimizes reconstruction error among all linear projections
to k dimensions. The eigenvalues of the covariance matrix are the variances
along those directions, which is why "explained variance ratio" is just
λᵢ / Σλ.

## Sources

- **Pearson, K. (1901).** "On Lines and Planes of Closest Fit to Systems of
  Points in Space." *Philosophical Magazine*, 2(11), 559–572. The geometric
  origin of PCA: the line/plane minimizing squared perpendicular distances.
  DOI: <https://doi.org/10.1080/14786440109462720>
- **Hotelling, H. (1933).** "Analysis of a Complex of Statistical Variables
  into Principal Components." *Journal of Educational Psychology*, 24(6),
  417–441. The statistical formulation via the covariance matrix and its
  eigenvalues — the route implemented here.
  DOI: <https://doi.org/10.1037/h0071325>
- **Jolliffe, I. T., & Cadima, J. (2016).** "Principal Component Analysis: A
  Review and Recent Developments." *Phil. Trans. R. Soc. A*, 374, 20150202.
  Modern review: properties, variants, and common misuses (e.g. PCA is
  scale-sensitive — standardize features first when units differ).
  <https://royalsocietypublishing.org/doi/10.1098/rsta.2015.0202>
- **Golub, G. H., & Van Loan, C. F. (2013).** *Matrix Computations*, 4th ed.,
  Johns Hopkins University Press, §8.4 — the cyclic Jacobi method for the
  symmetric eigenproblem, including the stable rotation-angle formula
  (t from τ = (a_qq − a_pp) / 2a_pq) used in `src/jacobi.rs`.
  <https://jhupbooks.press.jhu.edu/title/matrix-computations>

## Design decisions in this repo

- **Covariance + Jacobi instead of SVD.** Production libraries (NumPy,
  scikit-learn) usually run SVD on the centered data matrix, which is more
  accurate when features are badly scaled because forming XᵀX squares the
  condition number. Here the covariance route is deliberate: it exposes the
  eigenproblem explicitly and the Jacobi solver is short enough to verify
  against hand-computed spectra. For the well-scaled synthetic data in this
  repo the two routes agree to float precision.
- **Sample covariance (n − 1).** Bessel's correction, matching NumPy's
  `np.cov` default and scikit-learn's `explained_variance_`.
- **Sign convention.** Eigenvectors are defined up to sign; each component
  is flipped so its largest-magnitude loading is positive, making output
  deterministic across runs and platforms.
- **Whitening guard.** PCs with λ ≤ 1e-12 map to 0 instead of dividing by
  ~0, so rank-deficient data whitens without NaNs.
- **Reconstruction identity (tested).** MSE per entry at k PCs equals
  (Σ discarded λ) / d × (n−1)/n — the (n−1)/n factor is the gap between
  sample covariance and per-entry MSE. The test suite asserts this identity
  for every k, which cross-checks centering, projection, and inverse
  projection against the spectrum in one stroke.

## Limitations

- Dense `Vec<Vec<f64>>` storage and O(d³) Jacobi sweeps: fine for tabular
  data with tens of features, not for images or genomics (use randomized
  SVD there).
- PCA is linear and variance-driven: a low-variance direction can still be
  the discriminative one, and outliers pull the axes. See Jolliffe & Cadima
  (2016) for robust/sparse variants.
