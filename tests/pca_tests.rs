use pca_from_scratch::data::{correlated_clusters, hand_example};
use pca_from_scratch::matrix::{center, column_means, covariance, dot};
use pca_from_scratch::Pca;

#[test]
fn covariance_of_hand_example_is_4_4_4_4() {
    let x = hand_example();
    let cov = covariance(&center(&x, &column_means(&x)));
    for row in &cov {
        for v in row {
            assert!((v - 4.0).abs() < 1e-12, "got {v}");
        }
    }
}

#[test]
fn hand_example_pca_matches_by_hand_arithmetic() {
    let x = hand_example();
    let pca = Pca::fit(&x);
    assert!((pca.eigenvalues[0] - 8.0).abs() < 1e-10);
    assert!(pca.eigenvalues[1].abs() < 1e-10);
    let s = std::f64::consts::FRAC_1_SQRT_2;
    assert!((pca.components[0][0] - s).abs() < 1e-10);
    assert!((pca.components[0][1] - s).abs() < 1e-10);
    assert!((pca.explained_variance_ratio[0] - 1.0).abs() < 1e-10);
    let scores = pca.transform(&x, 1);
    assert!((scores[0][0] + 2.0 * std::f64::consts::SQRT_2).abs() < 1e-10);
    assert!(scores[1][0].abs() < 1e-10);
    assert!((scores[2][0] - 2.0 * std::f64::consts::SQRT_2).abs() < 1e-10);
    // Data is exactly 1-D, so k=1 reconstruction is exact.
    assert!(pca.reconstruction_mse(&x, 1) < 1e-20);
    assert_eq!(pca.components_for(0.95), 1);
}

#[test]
fn variance_ratios_sum_to_one_and_components_orthonormal() {
    let data = correlated_clusters(42, 100);
    let pca = Pca::fit(&data.x);
    let total: f64 = pca.explained_variance_ratio.iter().sum();
    assert!((total - 1.0).abs() < 1e-12);
    for i in 0..6 {
        assert!((dot(&pca.components[i], &pca.components[i]) - 1.0).abs() < 1e-10);
        for j in (i + 1)..6 {
            assert!(dot(&pca.components[i], &pca.components[j]).abs() < 1e-10);
        }
    }
    // Eigenvalues sorted descending, all non-negative.
    for w in pca.eigenvalues.windows(2) {
        assert!(w[0] >= w[1] && w[1] >= 0.0);
    }
}

#[test]
fn full_reconstruction_is_exact_and_mse_matches_discarded_eigenvalues() {
    let data = correlated_clusters(7, 60);
    let pca = Pca::fit(&data.x);
    assert!(pca.reconstruction_mse(&data.x, 6) < 1e-20);
    // MSE per entry at k = (sum of discarded eigenvalues) / d, with the
    // sample-covariance (n-1) vs MSE (n) factor accounted for.
    let n = data.x.len() as f64;
    for k in 0..6 {
        let discarded: f64 = pca.eigenvalues[k..].iter().sum();
        let expected = discarded / 6.0 * (n - 1.0) / n;
        let got = pca.reconstruction_mse(&data.x, k);
        assert!((got - expected).abs() < 1e-9, "k={k}: got {got}, want {expected}");
    }
}

#[allow(clippy::needless_range_loop)]
#[test]
fn whitened_data_has_identity_covariance() {
    let data = correlated_clusters(42, 100);
    let pca = Pca::fit(&data.x);
    let white = pca.whiten(&data.x);
    let cov = covariance(&center(&white, &column_means(&white)));
    for i in 0..6 {
        for j in 0..6 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((cov[i][j] - want).abs() < 1e-8, "cov[{i}][{j}] = {}", cov[i][j]);
        }
    }
}

#[test]
fn two_latent_factors_dominate_the_spectrum() {
    // Data was built from 2 latent factors + small noise: PC1+PC2 must
    // carry the overwhelming majority of variance, and 95% needs few PCs.
    let data = correlated_clusters(42, 100);
    let pca = Pca::fit(&data.x);
    assert!(pca.cumulative_ratio()[1] > 0.90, "PC1+PC2 = {}", pca.cumulative_ratio()[1]);
    assert!(pca.components_for(0.95) <= 4);
    assert!(pca.components_for(0.50) == 1);
}

#[test]
fn transform_of_mean_is_zero() {
    let data = correlated_clusters(1, 30);
    let pca = Pca::fit(&data.x);
    let scores = pca.transform(&vec![pca.mean.clone()], 6);
    for v in &scores[0] {
        assert!(v.abs() < 1e-12);
    }
}
