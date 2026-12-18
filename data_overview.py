"""
data_overview.py - dataset insights for the report: size of each dataset and how the share of
the class to detect changes from batch to batch (one simple sign of change over time).

Author: Bailey Khor
Code: generated with Claude from my design (see PROMPTS.md).

Outputs: results/data_overview.csv, results/class_share_per_batch.csv, figures/data_overview.png
Run: python data_overview.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drift_guard import NO_LABEL
from run_experiments import load_by_column, load_elliptic, load_fixed_batches

DATASETS = [
    ("Elliptic (Bitcoin)", lambda: load_elliptic("elliptic_bitcoin_dataset"), "time step"),
    ("Electricity (NSW, Australia)", lambda: load_fixed_batches("data/electricity.csv", "class", 2000, 6), "batch of 2,000 rows"),
    ("Bank Account Fraud", lambda: load_by_column("data/Base.csv", "fraud_bool", "month", 2), "month"),
    ("Synthetic gradual stream", lambda: load_by_column("data/gradual_drift_demo.csv", "label", "time_step", 12), "step"),
]


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    summary, shares = [], []
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))

    for ax, (name, load, unit) in zip(axes.ravel(), DATASETS):
        if "Bank" in name and not os.path.exists("data/Base.csv"):
            ax.set_visible(False)
            continue
        X, y, batches, names, n_first, _ = load()
        labelled = y != NO_LABEL
        share = []
        for rows in batches:
            rows = rows[y[rows] != NO_LABEL]
            share.append(float(np.mean(y[rows] == 1)) if len(rows) else np.nan)
            shares.append({"dataset": name, "batch": names[len(share) - 1], "share_class_1": share[-1],
                           "labelled_rows": len(rows)})
        summary.append({"dataset": name, "rows": len(y), "features": X.shape[1], "batches": len(batches),
                        "first_model_batches": n_first, "labelled_share": float(labelled.mean()),
                        "class_1_share": float(np.mean(y[labelled] == 1))})

        # Bars: share of the class to detect in each batch; shaded = batches that train the first model.
        positions = np.arange(len(batches))
        ax.bar(positions, share, color="#2F5F98", width=0.8)
        ax.axvspan(-0.5, n_first - 0.5, color="#8A94A6", alpha=0.18, label="first model's training batches")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel(unit)
        ax.set_ylabel("share of class to detect")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("Share of the class to detect in each batch", fontsize=12)
    fig.tight_layout()
    fig.savefig("figures/data_overview.png", dpi=160)
    pd.DataFrame(summary).to_csv("results/data_overview.csv", index=False)
    pd.DataFrame(shares).to_csv("results/class_share_per_batch.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
