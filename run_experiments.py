"""
run_experiments.py - reproduces every result reported in the final report.

Author: Bailey Khor
Design: Bailey Khor (datasets, strategies, statistical limits, pass mark).
Code: Claude help design and polish the code.

What it does
------------
For each dataset it replays the data as a stream of batches. A first model is trained on the
first batches; every later batch is predicted, scored with the true labels, and then handed to
a retraining strategy that decides whether to retrain. Strategies compared:

    never            - keep the first model forever (lower reference)
    f1_drop          - retrain when F1 falls 0.1 below the mean of the last 3 batches
    dg_labels        - DriftGuard, trees checked with labels only (tree F1)
    dg_agreement     - DriftGuard, trees checked without labels (tree agreement)
    dg_auto          - DriftGuard, labels when the Wilson check passes, else agreement
    fixed_schedule   - retrain on evenly spaced batches, same number of retrains as dg_auto
    every            - retrain after every batch (expensive upper reference)

Ablations: DriftGuard with the plain 0.5 pass mark (chance_floor=False), and the Wilson
interval width set to 0.2 / 0.3 / 0.4.

Outputs (all written so the results can be checked without re-running):
    results/<dataset>_summary.csv     mean F1 and number of retrains per strategy
    results/<dataset>_per_batch.csv   F1 of every strategy on every batch
    results/<dataset>_driftguard_log.csv   DriftGuard's decision and reason on every batch
    results/ablations.csv             pass-mark and interval-width ablations
    figures/<dataset>_f1_per_batch.png and figures/<dataset>_cost.png

Usage:
    python run_experiments.py                  # Electricity, gradual stream, Elliptic
    python run_experiments.py --with-baf       # also Bank Account Fraud (1M rows, slow)
    python run_experiments.py --only aci_iot   # ACI-IoT-2023 (combined CSV from combine_csv.py)
"""

import argparse
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drift_guard import DriftGuard, NO_LABEL

RESULTS_DIR = "results"
FIGURES_DIR = "figures"

STRATEGY_NAMES = {
    "never": "Never retrain",
    "f1_drop": "Retrain when F1 drops",
    "dg_labels": "DriftGuard - tree F1 (labels)",
    "dg_agreement": "DriftGuard - tree agreement (no labels)",
    "dg_auto": "DriftGuard - auto",
    "fixed_schedule": "Fixed schedule (same retrains as auto)",
    "every": "Retrain every batch",
}

STRATEGY_COLOURS = {
    "never": "#8A94A6",
    "f1_drop": "#2F5F98",
    "dg_labels": "#D9822B",
    "dg_agreement": "#3E8E7E",
    "dg_auto": "#C2410C",
    "fixed_schedule": "#6B4FA3",
    "every": "#14213D",
}


# ---------------------------------------------------------------------------
# Loading each dataset as (X, y, batches, batch_names, n_first, model_settings)
#   X        : feature matrix (float32)
#   y        : labels, 1 = class to detect, 0 = other, NO_LABEL (-1) = unknown
#   batches  : list of row-index arrays, one per batch, in time order
#   n_first  : how many of the first batches train the first model
# ---------------------------------------------------------------------------

def trees_needed(n_features):
    """At least 50 trees; with many features, enough trees that every feature has a 99%
    chance of being considered at the top split of some tree (capped at 300)."""
    looked_at = 50 if n_features >= 100 else max(1, int(math.sqrt(n_features)))
    if looked_at >= n_features:
        return 50
    needed = math.ceil(math.log(0.01) / math.log(1 - looked_at / n_features))
    return int(min(300, max(50, needed)))


def features_per_split(n_features):
    """Features each split may look at: all-of-50 for wide tables, square root otherwise."""
    return 50 if n_features >= 100 else "sqrt"


def load_elliptic(folder):
    """Elliptic Bitcoin data: 49 time steps; the first model trains on steps 1-34."""
    features = pd.read_csv(os.path.join(folder, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(os.path.join(folder, "elliptic_txs_classes.csv"))
    data = features.merge(classes, left_on=0, right_on="txId")

    X = data.iloc[:, 2:167].to_numpy(np.float32)
    class_text = data["class"].astype(str)
    y = np.where(class_text == "unknown", NO_LABEL, (class_text == "1").astype(int)).astype(np.int64)
    time_step = data[1].to_numpy()

    steps = sorted(np.unique(time_step))
    batches = [np.flatnonzero(time_step == step) for step in steps]
    names = [str(step) for step in steps]
    settings = {"n_estimators": trees_needed(X.shape[1]), "max_features": features_per_split(X.shape[1])}
    return X, y, batches, names, 34, settings


def load_fixed_batches(path, label_col, batch_size, n_first, drop=()):
    """A table in time order cut into equal batches (Electricity)."""
    table = pd.read_csv(path)
    y = table[label_col].to_numpy().astype(np.int64)
    X = table.drop(columns=[label_col, *drop]).to_numpy(np.float32)
    n_batches = math.ceil(len(table) / batch_size)
    batches = [np.arange(b * batch_size, min((b + 1) * batch_size, len(table))) for b in range(n_batches)]
    names = [str(b + 1) for b in range(n_batches)]
    settings = {"n_estimators": trees_needed(X.shape[1]), "max_features": features_per_split(X.shape[1])}
    return X, y, batches, names, n_first, settings


def load_aci_iot(path, n_first=9):
    """ACI-IoT-2023 (combined CSV from combine_csv.py), cut into one-hour batches.

    Columns removed before training:
      - "Attack Name": it names the attack, so it gives away the label (label leakage);
      - "Flow ID", "Src IP", "Dst IP": identifiers that let a model memorise which machine is
        the attacker instead of learning what the traffic looks like;
      - "Timestamp": used only to order the rows and cut them into hours.
    Label: 1 = any attack, 0 = benign."""
    table = pd.read_csv(path, low_memory=False)
    month_first = pd.to_datetime(table["Timestamp"], errors="coerce", format="mixed", dayfirst=False)
    day_first = pd.to_datetime(table["Timestamp"], errors="coerce", format="mixed", dayfirst=True)
    moments = day_first if (day_first.max() - day_first.min()) < (month_first.max() - month_first.min()) else month_first
    order = np.argsort(moments.to_numpy(), kind="stable")
    table = table.iloc[order].reset_index(drop=True)
    moments = moments.iloc[order].reset_index(drop=True)

    y = table["Label"].to_numpy().astype(np.int64)
    features = table.drop(columns=["Label", "Attack Name", "Flow ID", "Src IP", "Dst IP", "Timestamp"])
    features = features.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0.0)
    X = features.to_numpy(np.float32)

    hours = moments.dt.floor("h")
    steps = sorted(hours.dropna().unique())
    batches = [np.flatnonzero((hours == step).to_numpy()) for step in steps]
    names = [pd.Timestamp(step).strftime("%m-%d %H:00") for step in steps]
    settings = {"n_estimators": trees_needed(X.shape[1]), "max_features": features_per_split(X.shape[1])}
    return X, y, batches, names, n_first, settings


def load_by_column(path, label_col, time_col, n_first, extra_settings=None):
    """A table with a column saying which period each row belongs to (gradual stream, BAF).
    Text columns are turned into numbers (category codes); missing numbers become the median."""
    table = pd.read_csv(path)
    y = table[label_col].to_numpy().astype(np.int64)
    period = table[time_col].to_numpy()

    feature_table = table.drop(columns=[label_col, time_col])
    columns = []
    for name in feature_table.columns:
        values = feature_table[name]
        if pd.api.types.is_numeric_dtype(values):
            columns.append(values.fillna(values.median()).to_numpy(np.float32))
        else:
            columns.append(pd.factorize(values.astype(str))[0].astype(np.float32))
    X = np.column_stack(columns)

    steps = sorted(np.unique(period))
    batches = [np.flatnonzero(period == step) for step in steps]
    names = [str(step) for step in steps]
    settings = {"n_estimators": trees_needed(X.shape[1]), "max_features": features_per_split(X.shape[1])}
    settings.update(extra_settings or {})
    return X, y, batches, names, n_first, settings


# ---------------------------------------------------------------------------
# Replaying one strategy over the stream
# ---------------------------------------------------------------------------

def batch_f1(model, X, y, rows):
    """F1 of the class to detect on one batch, using all its true labels.
    Batches with no labelled positive case are left out (NaN): F1 is undefined there."""
    rows = rows[y[rows] != NO_LABEL]
    if len(rows) == 0 or (y[rows] == 1).sum() == 0:
        return np.nan
    return model.score(y[rows], model.predict(X[rows]))


def run_strategy(strategy, X, y, batches, n_first, settings, schedule=None):
    """Replay the stream with one strategy. Returns per-batch F1, number of retrains and,
    for DriftGuard strategies, the log of decisions."""
    first_rows = np.concatenate(batches[:n_first])
    first_rows = first_rows[y[first_rows] != NO_LABEL]

    model_settings = dict(settings)
    if strategy == "dg_labels":
        model_settings["check"] = "labels"
    elif strategy == "dg_agreement":
        model_settings["check"] = "agreement"
    else:
        model_settings["check"] = "auto"
    model = DriftGuard(**model_settings).fit(X[first_rows], y[first_rows])

    replay = list(range(n_first, len(batches)))
    scores, log = [], []
    recent_f1 = []
    n_retrains = 0

    for position, b in enumerate(replay):
        rows = batches[b]
        # 1. Predict the new batch with the current model and score it with the true labels.
        scores.append(batch_f1(model, X, y, rows))

        # The last batch is only scored: there is nothing after it to benefit from a retrain.
        if position == len(replay) - 1:
            break

        # 2. The labels of the batch arrive; the strategy decides whether to retrain.
        labels = y[rows]
        if strategy.startswith("dg_"):
            report = model.update(X[rows], labels)
            n_retrains += int(report.retrained)
            log.append({"batch": b, "check": report.check, "share_working": report.survival,
                        "limit": report.limit, "ewma": report.trend, "ewma_limit": report.trend_limit,
                        "retrained": report.retrained, "reason": report.reason})
            continue

        labelled = labels != NO_LABEL
        model.X_hist = np.vstack([model.X_hist, X[rows][labelled]])
        model.y_hist = np.concatenate([model.y_hist, labels[labelled]])

        if strategy == "every":
            retrain = True
        elif strategy == "fixed_schedule":
            retrain = position in schedule
        elif strategy == "f1_drop":
            f1 = model.score(labels[labelled], model.predict(X[rows][labelled]))
            retrain = len(recent_f1) > 0 and f1 < np.mean(recent_f1[-3:]) - 0.1
            recent_f1.append(f1)
        else:
            retrain = False

        if retrain:
            model._retrain()
            n_retrains += 1

    return np.array(scores), n_retrains, log


def even_schedule(n_retrains, n_decisions):
    """Positions of n_retrains retrains spread evenly over n_decisions batches."""
    if n_retrains <= 0:
        return set()
    return {int(round(i * n_decisions / n_retrains)) for i in range(n_retrains)}


# ---------------------------------------------------------------------------
# Running all strategies on one dataset and saving the results
# ---------------------------------------------------------------------------

def run_dataset(key, loaded, strategies, ablations=True):
    X, y, batches, names, n_first, settings = loaded
    replay_names = names[n_first:]
    print(f"\n=== {key}: {len(y):,} rows, {X.shape[1]} features, {len(batches)} batches "
          f"({len(replay_names)} replayed), share of class 1 = {np.mean(y[y != NO_LABEL]):.3f}")

    per_batch = pd.DataFrame({"batch": replay_names})
    summary = []
    for strategy in strategies:
        schedule = None
        if strategy == "fixed_schedule":
            n_auto = int(summary_lookup(summary, "dg_auto")["retrains"])
            schedule = even_schedule(n_auto, len(replay_names) - 1)
        start = time.time()
        scores, n_retrains, log = run_strategy(strategy, X, y, batches, n_first, settings, schedule)
        seconds = time.time() - start
        per_batch[strategy] = scores
        summary.append({"strategy": strategy, "name": STRATEGY_NAMES[strategy],
                        "mean_f1": float(np.nanmean(scores)), "retrains": n_retrains,
                        "seconds": round(seconds, 1)})
        print(f"  {STRATEGY_NAMES[strategy]:42s} F1 {np.nanmean(scores):.3f}  retrains {n_retrains:3d}"
              f"  ({seconds:.0f}s)", flush=True)
        if strategy == "dg_auto":
            pd.DataFrame(log).to_csv(f"{RESULTS_DIR}/{key}_driftguard_log.csv", index=False)

    summary = pd.DataFrame(summary)
    summary.to_csv(f"{RESULTS_DIR}/{key}_summary.csv", index=False)
    per_batch.to_csv(f"{RESULTS_DIR}/{key}_per_batch.csv", index=False)
    plot_dataset(key, per_batch, summary)

    rows = []
    if ablations:
        # Ablation 1: the pass mark. Default = max(0.5, 2p/(1+p)); plain = 0.5 for every tree.
        plain = dict(settings, chance_floor=False)
        scores, n_retrains, _ = run_strategy("dg_auto", X, y, batches, n_first, plain)
        rows.append({"dataset": key, "ablation": "pass mark = 0.5 (no chance floor)",
                     "mean_f1": float(np.nanmean(scores)), "retrains": n_retrains})
        print(f"  ablation  pass mark 0.5: F1 {np.nanmean(scores):.3f}  retrains {n_retrains}", flush=True)

    if ablations and key == "gradual":
        # Ablation 2: switch the EWMA chart off (infinite width) to see when the share of working
        # trees alone would have reacted to the gradual drift.
        scores, n_retrains, log = run_strategy("dg_auto", X, y, batches, n_first,
                                               dict(settings, ewma_width=1e9))
        first = [names[entry["batch"]] for entry in log if entry["retrained"]][:1]
        rows.append({"dataset": key, "ablation": f"no EWMA chart (first alarm at step {first[0] if first else '-'})",
                     "mean_f1": float(np.nanmean(scores)), "retrains": n_retrains})
    return summary, rows


def summary_lookup(summary, strategy):
    for row in summary:
        if row["strategy"] == strategy:
            return row
    raise KeyError(strategy)


def plot_dataset(key, per_batch, summary):
    """Two figures: F1 on every batch, and accuracy against cost (number of retrains)."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for strategy in summary["strategy"]:
        width = 2.6 if strategy.startswith("dg_auto") else 1.4
        style = ":" if strategy == "never" else "-"
        ax.plot(per_batch["batch"], per_batch[strategy], style, lw=width, marker="o", ms=3,
                color=STRATEGY_COLOURS[strategy], label=STRATEGY_NAMES[strategy])
    ax.set_ylabel("F1 of the class to detect")
    ax.set_xlabel("Batch")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{key}: F1 on each new batch")
    ax.grid(alpha=0.3)
    if len(per_batch) > 20:
        for label in ax.get_xticklabels():
            label.set_visible(False)
        for label in ax.get_xticklabels()[::max(1, len(per_batch) // 10)]:
            label.set_visible(True)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/{key}_f1_per_batch.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for _, row in summary.iterrows():
        ax.scatter(row["retrains"], row["mean_f1"], s=90, color=STRATEGY_COLOURS[row["strategy"]],
                   label=row["name"], edgecolor="white", zorder=3)
    ax.set_xlabel("Retrains (cost)")
    ax.set_ylabel("Mean F1")
    ax.set_title(f"{key}: accuracy vs cost (top-left is best)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/{key}_cost.png", dpi=160)
    plt.close(fig)


def interval_width_ablation(key, loaded):
    """Wilson interval width 0.2 / 0.3 / 0.4 for DriftGuard auto."""
    X, y, batches, names, n_first, settings = loaded
    rows = []
    for width in (0.2, 0.3, 0.4):
        scores, n_retrains, _ = run_strategy("dg_auto", X, y, batches, n_first,
                                             dict(settings, max_interval_width=width))
        rows.append({"dataset": key, "ablation": f"Wilson interval width {width}",
                     "mean_f1": float(np.nanmean(scores)), "retrains": n_retrains})
        print(f"  ablation  width {width}: F1 {np.nanmean(scores):.3f}  retrains {n_retrains}", flush=True)
    return rows


def tree_count_ablation(key, loaded):
    """Number of trees 30 / 50 / 100 for DriftGuard auto (why at least 50 trees)."""
    X, y, batches, names, n_first, settings = loaded
    rows = []
    for n_trees in (30, 50, 100):
        scores, n_retrains, _ = run_strategy("dg_auto", X, y, batches, n_first,
                                             dict(settings, n_estimators=n_trees))
        rows.append({"dataset": key, "ablation": f"trees {n_trees}",
                     "mean_f1": float(np.nanmean(scores)), "retrains": n_retrains})
        print(f"  ablation  {n_trees} trees: F1 {np.nanmean(scores):.3f}  retrains {n_retrains}", flush=True)
    return rows


def first_model_heatmap(key, loaded):
    """F1 of every tree of the FIRST model on every later batch (figure for the report)."""
    X, y, batches, names, n_first, settings = loaded
    first_rows = np.concatenate(batches[:n_first])
    first_rows = first_rows[y[first_rows] != NO_LABEL]
    model = DriftGuard(**settings).fit(X[first_rows], y[first_rows])
    columns = []
    for b in range(n_first, len(batches)):
        rows = batches[b][y[batches[b]] != NO_LABEL]
        if (y[rows] == 1).sum() < 3:
            columns.append(np.full(model.n_estimators, np.nan))
        else:
            columns.append(model.tree_scores(X[rows], y[rows]))
    grid = np.column_stack(columns)
    grid = grid[np.argsort(-np.nanmean(grid[:, :3], axis=1))]
    pd.DataFrame(grid, columns=names[n_first:]).to_csv(f"{RESULTS_DIR}/{key}_first_model_tree_f1.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    image = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(names) - n_first))
    ax.set_xticklabels(names[n_first:], fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Time step")
    ax.set_ylabel(f"{model.n_estimators} trees (learned patterns)")
    ax.set_title(f"{key}: F1 of each tree of the first model")
    fig.colorbar(image, ax=ax, label="Tree F1")
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/{key}_first_model_heatmap.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--elliptic", default="elliptic_bitcoin_dataset")
    parser.add_argument("--baf", default="data/Base.csv")
    parser.add_argument("--with-baf", action="store_true")
    parser.add_argument("--aci", default="data/aci_iot_combined.csv", help="combined ACI-IoT-2023 CSV")
    parser.add_argument("--trees", action="store_true", help="only run the number-of-trees ablation")
    parser.add_argument("--only", default=None, help="run one dataset: electricity, gradual, elliptic, baf")
    args = parser.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_strategies = ["never", "f1_drop", "dg_labels", "dg_agreement", "dg_auto", "fixed_schedule", "every"]
    ablation_rows = []

    jobs = []
    if args.only in (None, "electricity"):
        jobs.append(("electricity", lambda: load_fixed_batches("data/electricity.csv", "class", 2000, 6)))
    if args.only in (None, "gradual"):
        jobs.append(("gradual", lambda: load_by_column("data/gradual_drift_demo.csv", "label", "time_step", 12)))
    if args.only in (None, "elliptic"):
        jobs.append(("elliptic", lambda: load_elliptic(args.elliptic)))
    if args.only == "aci_iot":
        jobs.append(("aci_iot", lambda: load_aci_iot(args.aci)))
    if args.with_baf or args.only == "baf":
        # Fraud is about 1% here, so each tree is compared with its own earlier (out-of-bag) F1
        # and the alarm threshold is tuned on out-of-bag predictions.
        jobs.append(("baf", lambda: load_by_column(args.baf, "fraud_bool", "month", 2,
                                                   {"pattern_rule": "relative", "tune_threshold": True})))

    if args.trees:
        # Separate, slower check: 30 / 50 / 100 trees on Electricity and Elliptic.
        rows = []
        for key, load in jobs:
            if key in ("electricity", "elliptic"):
                rows += tree_count_ablation(key, load())
        path = f"{RESULTS_DIR}/ablation_trees.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return

    for key, load in jobs:
        loaded = load()
        _, rows = run_dataset(key, loaded, all_strategies, ablations=(key != "baf"))
        ablation_rows += rows
        if key in ("electricity", "elliptic"):
            ablation_rows += interval_width_ablation(key, loaded)
        if key == "elliptic":
            first_model_heatmap(key, loaded)

    if ablation_rows:
        path = f"{RESULTS_DIR}/ablations.csv"
        old = pd.read_csv(path) if os.path.exists(path) and args.only else pd.DataFrame()
        new = pd.DataFrame(ablation_rows)
        if len(old):
            old = old[~old["dataset"].isin(new["dataset"])]
        pd.concat([old, new]).to_csv(path, index=False)


if __name__ == "__main__":
    main()
