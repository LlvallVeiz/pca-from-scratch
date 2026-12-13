//! CLI demo: `cargo run --release -- demo [csv_path] [json_path]`
//!            `cargo run --release -- hand`

use pca_from_scratch::data::{correlated_clusters, hand_example};
use pca_from_scratch::Pca;
use std::fmt::Write as _;

fn fmt_vec(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.4}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn hand() {
    let x = hand_example();
    let pca = Pca::fit(&x);
    println!("Hand example: points (1,2), (3,4), (5,6)");
    println!("mean            = [{}]", fmt_vec(&pca.mean));
    println!("covariance      = [[4, 4], [4, 4]]  (by hand)");
    println!("eigenvalues     = [{}]  (expect 8, 0)", fmt_vec(&pca.eigenvalues));
    println!("PC1             = [{}]  (expect 0.7071, 0.7071)", fmt_vec(&pca.components[0]));
    println!("PC2             = [{}]", fmt_vec(&pca.components[1]));
    println!(
        "explained ratio = [{}]",
        fmt_vec(&pca.explained_variance_ratio)
    );
    let scores = pca.transform(&x, 1);
    println!(
        "PC1 scores      = [{}]  (expect -2.8284, 0, 2.8284)",
        fmt_vec(&scores.iter().map(|r| r[0]).collect::<Vec<_>>())
    );
    println!("recon MSE k=1   = {:.3e}  (expect ~0: data is 1-D)", pca.reconstruction_mse(&x, 1));
}

fn demo(csv_path: &str, json_path: &str) {
    let data = correlated_clusters(42, 100);
    let pca = Pca::fit(&data.x);
    let d = pca.n_features();
    println!("Dataset: {} samples x {} features, 3 classes (seed 42)", data.x.len(), d);
    println!("Jacobi sweeps to converge: {}", pca.jacobi_sweeps);
    println!("\n PC   eigenvalue   explained   cumulative");
    for (i, (lam, ratio)) in pca
        .eigenvalues
        .iter()
        .zip(&pca.explained_variance_ratio)
        .enumerate()
    {
        println!(
            "PC{:<3} {:>10.4}   {:>8.4}   {:>10.4}",
            i + 1,
            lam,
            ratio,
            pca.cumulative_ratio()[i]
        );
    }
    println!("\nPC1 loadings = [{}]", fmt_vec(&pca.components[0]));
    println!("PC2 loadings = [{}]", fmt_vec(&pca.components[1]));
    println!("components for 90% variance: {}", pca.components_for(0.90));
    println!("components for 95% variance: {}", pca.components_for(0.95));
    println!("components for 99% variance: {}", pca.components_for(0.99));
    for k in 0..=d {
        println!("reconstruction MSE k={k}: {:.6}", pca.reconstruction_mse(&data.x, k));
    }

    // CSV of PC scores + label — the preview plot is drawn from this file.
    let scores = pca.transform(&data.x, d);
    let mut csv = String::from("label,pc1,pc2,pc3,pc4,pc5,pc6\n");
    for (label, row) in data.labels.iter().zip(&scores) {
        let _ = write!(csv, "{label}");
        for v in row {
            let _ = write!(csv, ",{v:.6}");
        }
        csv.push('\n');
    }
    std::fs::write(csv_path, csv).expect("write csv");
    println!("\nwrote {csv_path}");

    let json = format!(
        "{{\n  \"n_samples\": {},\n  \"n_features\": {},\n  \"eigenvalues\": [{}],\n  \"explained_variance_ratio\": [{}],\n  \"cumulative_ratio\": [{}],\n  \"components_for_95pct\": {},\n  \"pc1_loadings\": [{}],\n  \"pc2_loadings\": [{}],\n  \"reconstruction_mse_k2\": {:.6}\n}}\n",
        data.x.len(),
        d,
        pca.eigenvalues.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", "),
        pca.explained_variance_ratio.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", "),
        pca.cumulative_ratio().iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", "),
        pca.components_for(0.95),
        pca.components[0].iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", "),
        pca.components[1].iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", "),
        pca.reconstruction_mse(&data.x, 2),
    );
    std::fs::write(json_path, json).expect("write json");
    println!("wrote {json_path}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("hand") => hand(),
        Some("demo") | None => demo(
            args.get(2).map_or("examples/projections.csv", |s| s.as_str()),
            args.get(3).map_or("examples/summary.json", |s| s.as_str()),
        ),
        Some(other) => {
            eprintln!("unknown command '{other}'; use: demo [csv] [json] | hand");
            std::process::exit(2);
        }
    }
}
