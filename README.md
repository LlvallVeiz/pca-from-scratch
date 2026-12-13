# pca-from-scratch

![PCA preview: PC1/PC2 scatter of 300 samples in 3 classes, plus scree plot](assets/preview.png)

*Real output of the demo below (seed 42): 300 samples × 6 correlated
features projected onto PC1/PC2. PC1 alone carries 90.82% of the variance,
PC1+PC2 together 98.39%, and 95% of the variance needs just 2 of the 6
components — the scree plot on the right shows why.*

Principal Component Analysis implemented from first principles in **std-only
Rust** — no linear-algebra crate, no ML library. Centering, the sample
covariance matrix, a symmetric eigendecomposition via **cyclic Jacobi
rotations written from scratch**, explained-variance ratios, projection,
reconstruction with exact error accounting, and whitening. Built to show
dimensionality reduction as transparent, testable numerics rather than a
black-box `fit_transform` call.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Why it matters

High-dimensional data is expensive to store, slow to model, and hard to
plot. PCA compresses it onto the few directions that actually vary — the
workhorse behind data visualization, denoising, feature extraction, and
preprocessing for downstream models. Implementing it from scratch (including
the eigensolver most people never see) demonstrates the numerical linear
algebra underneath: covariance structure, orthogonal transformations, and
variance-optimal low-rank approximation.

**Skills:** Rust (std-only, zero dependencies) · numerical linear algebra ·
Jacobi eigendecomposition · PCA / dimensionality reduction · covariance &
explained variance · whitening · deterministic synthetic data generation ·
unit testing against hand-computed spectra · data visualization from real
program output

## Results (verified run, seed 42)

Dataset: 300 samples, 6 features, 3 classes, generated from 2 latent factors
plus noise (`src/data.rs`, own seeded PRNG — fully reproducible). Jacobi
converged in 5 sweeps.

| PC | eigenvalue | explained | cumulative |
|----|-----------:|----------:|-----------:|
| PC1 | 27.0186 | 0.9082 | 0.9082 |
| PC2 | 2.2504 | 0.0756 | 0.9839 |
| PC3 | 0.1342 | 0.0045 | 0.9884 |
| PC4 | 0.1234 | 0.0041 | 0.9926 |
| PC5 | 0.1208 | 0.0041 | 0.9966 |
| PC6 | 0.1007 | 0.0034 | 1.0000 |

- Components needed: **90% → 1, 95% → 2, 99% → 4**
- Reconstruction MSE per entry: k=0 → 4.941488, **k=2 → 0.079583**,
  k=6 → 0 (exact). Keeping 2 of 6 dimensions cuts reconstruction error
  by ~98.4% — matching the explained-variance figure, as theory requires.
- PC1 loadings `[0.5943, 0.4981, 0.4617, 0.3609, 0.2021, 0.1199]` recover
  the generator's first loading pattern up to scale.

## Theory in 60 seconds

```
center:        Xc = X - mean(X)              (per feature)
covariance:    C  = Xcᵀ Xc / (n - 1)         (symmetric, PSD)
eigendecomp:   C  = V Λ Vᵀ                   (Jacobi rotations, from scratch)
scores:        Z  = Xc V_k                   (project on top-k axes)
reconstruct:   X̂  = Z V_kᵀ + mean(X)
explained:     λᵢ / Σλ                        (variance share of PC i)
whitening:     Zᵢ / sqrt(λᵢ)                  (unit variance, identity cov)
```

The top-k projection is the best rank-k approximation of the centered data
in least squares (Pearson 1901; Hotelling 1933) — no other linear map to k
dimensions reconstructs with lower error.

## Hand-checkable example

Points (1,2), (3,4), (5,6): mean (3,4), covariance [[4,4],[4,4]],
eigenvalues 8 and 0, PC1 = (0.7071, 0.7071), PC1 scores
(−2.8284, 0, 2.8284), k=1 reconstruction exact. Run it:

```bash
cargo run --release -- hand
```

## Quick start

```bash
cargo test --release          # 10 tests, hand-computed spectra included
cargo run --release -- demo   # spectrum, scree numbers, writes CSV + JSON
cargo run --release -- hand   # the 2-D example above
python3 tools/make_preview.py # redraw assets/preview.png from demo output
```

The demo writes `examples/projections.csv` (label + PC scores for all 300
samples) and `examples/summary.json` (eigenvalues, ratios, loadings); the
preview plot is drawn from exactly those files. Full captured output:
[`examples/demo-output.txt`](examples/demo-output.txt).

## Project layout

```
src/matrix.rs   dense-matrix helpers, centering, sample covariance
src/jacobi.rs   symmetric eigendecomposition via cyclic Jacobi rotations
src/pca.rs      fit / transform / inverse_transform / whiten / components_for
src/data.rs     seeded latent-factor dataset + hand example
src/rng.rs      xorshift64* PRNG + Box-Muller Gaussians
src/main.rs     CLI: demo (CSV/JSON out) and hand
tests/          Jacobi spectra, orthonormality, reconstruction identity,
                whitening identity covariance, variance-ratio sums
docs/RESEARCH.md  Pearson 1901, Hotelling 1933, Jolliffe & Cadima 2016, design notes
tools/make_preview.py  preview plot from real demo CSV/JSON
```

## Verification

- Eigenvalues of [[2,1],[1,2]] come out 3 and 1; eigenvector (1,1)/√2.
- Components orthonormal to <1e-10; `A v = λ v` checked entry-wise.
- Explained-variance ratios sum to 1 within 1e-12.
- Reconstruction MSE matches the discarded-eigenvalue identity for every k.
- Whitened data has identity covariance to <1e-8.
- `cargo clippy --release --all-targets` clean.

## License

MIT
