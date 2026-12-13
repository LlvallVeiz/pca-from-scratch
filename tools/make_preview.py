#!/usr/bin/env python3
"""Draw assets/preview.png from the Rust demo's real output.

Reads examples/projections.csv (PC scores + label) and examples/summary.json
(eigenvalues / explained ratios) written by `cargo run --release -- demo`.
Nothing here recomputes PCA; it only plots what the Rust binary produced.
"""
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "examples" / "projections.csv")))
summary = json.load(open(ROOT / "examples" / "summary.json"))
ratios = summary["explained_variance_ratio"]
cumulative = summary["cumulative_ratio"]

fig, (ax_scatter, ax_scree) = plt.subplots(1, 2, figsize=(11, 4.6),
                                            gridspec_kw={"width_ratios": [1.35, 1]})
colors = ["#2563eb", "#f59e0b", "#16a34a"]
for label in range(3):
    pts = [(float(r["pc1"]), float(r["pc2"])) for r in rows if int(r["label"]) == label]
    ax_scatter.scatter([p[0] for p in pts], [p[1] for p in pts],
                       s=14, alpha=0.75, color=colors[label], label=f"class {label}")
ax_scatter.axhline(0, color="#9ca3af", lw=0.8)
ax_scatter.axvline(0, color="#9ca3af", lw=0.8)
ax_scatter.set_xlabel(f"PC1 ({ratios[0] * 100:.2f}% of variance)")
ax_scatter.set_ylabel(f"PC2 ({ratios[1] * 100:.2f}% of variance)")
ax_scatter.set_title("300 samples x 6 features projected to PC1/PC2\n"
                     f"(together {cumulative[1] * 100:.2f}% of variance)")
ax_scatter.legend(frameon=False, fontsize=9)
ax_scatter.grid(alpha=0.25)

pcs = range(1, len(ratios) + 1)
ax_scree.bar(pcs, [r * 100 for r in ratios], color="#2563eb", alpha=0.85,
             label="explained per PC")
ax_scree.plot(pcs, [c * 100 for c in cumulative], color="#dc2626",
              marker="o", lw=2, label="cumulative")
ax_scree.axhline(95, color="#6b7280", ls="--", lw=1)
ax_scree.annotate(f"95% reached at PC{summary['components_for_95pct']}",
                  xy=(summary["components_for_95pct"], 95),
                  xytext=(2.6, 78), fontsize=9,
                  arrowprops={"arrowstyle": "->", "color": "#374151"})
ax_scree.set_xlabel("principal component")
ax_scree.set_ylabel("variance explained (%)")
ax_scree.set_title("Scree plot: two latent factors dominate")
ax_scree.set_xticks(list(pcs))
ax_scree.set_ylim(0, 105)
ax_scree.legend(frameon=False, fontsize=9)
ax_scree.grid(axis="y", alpha=0.25)

fig.tight_layout()
out = ROOT / "assets" / "preview.png"
fig.savefig(out, dpi=160)
print(f"wrote {out} from {len(rows)} projected rows; "
      f"PC1={ratios[0]*100:.2f}% PC1+PC2={cumulative[1]*100:.2f}%")
