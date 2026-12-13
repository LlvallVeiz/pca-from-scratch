use pca_from_scratch::jacobi::symmetric_eigen;
use pca_from_scratch::matrix::{dot, matmul, norm, transpose};

fn sorted_desc(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| b.partial_cmp(a).unwrap());
    v
}

#[test]
fn eigenvalues_of_2_1_1_2_are_3_and_1() {
    let e = symmetric_eigen(&vec![vec![2.0, 1.0], vec![1.0, 2.0]]);
    let vals = sorted_desc(e.values.clone());
    assert!((vals[0] - 3.0).abs() < 1e-10, "got {}", vals[0]);
    assert!((vals[1] - 1.0).abs() < 1e-10, "got {}", vals[1]);
    // Eigenvector for 3 is (1,1)/sqrt(2) up to sign.
    let idx = e.values.iter().position(|v| (v - 3.0).abs() < 1e-9).unwrap();
    let v = &e.vectors[idx];
    assert!((v[0].abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-10);
    assert!((v[0] - v[1]).abs() < 1e-10, "components must be equal: {v:?}");
}

#[test]
fn diagonal_matrix_eigenvalues_are_diagonal() {
    let e = symmetric_eigen(&vec![
        vec![5.0, 0.0, 0.0],
        vec![0.0, -2.0, 0.0],
        vec![0.0, 0.0, 7.0],
    ]);
    assert_eq!(sorted_desc(e.values), vec![7.0, 5.0, -2.0]);
    assert_eq!(e.sweeps, 0, "already diagonal: no rotation needed");
}

#[allow(clippy::needless_range_loop)]
#[test]
fn eigenvectors_are_orthonormal_and_satisfy_a_v_equals_lambda_v() {
    let a = vec![
        vec![4.0, 1.0, 2.0],
        vec![1.0, 3.0, 0.5],
        vec![2.0, 0.5, 5.0],
    ];
    let e = symmetric_eigen(&a);
    assert!(e.off_diagonal_norm < 1e-10);
    for i in 0..3 {
        assert!((norm(&e.vectors[i]) - 1.0).abs() < 1e-10);
        for j in (i + 1)..3 {
            assert!(dot(&e.vectors[i], &e.vectors[j]).abs() < 1e-10);
        }
        // A v = lambda v, checked entry by entry.
        let av = matmul(&a, &transpose(&vec![e.vectors[i].clone()]));
        for k in 0..3 {
            assert!((av[k][0] - e.values[i] * e.vectors[i][k]).abs() < 1e-9);
        }
    }
    // Trace is invariant: sum of eigenvalues = 4 + 3 + 5 = 12.
    let trace: f64 = e.values.iter().sum();
    assert!((trace - 12.0).abs() < 1e-9);
}
